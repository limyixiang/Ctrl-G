"""Exercise collection, policy rejection, tensors/LVD alignment, and evaluation IO.

The LLM and physical parser are substituted; actual token tensors and policy code run.
"""

import csv
from dataclasses import asdict
import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch

try:
    import torch
except (ImportError, OSError):
    torch = None

from ctrlg_plaid import generate, distill
from ctrlg_plaid.evaluate import evaluate
from ctrlg_plaid.native import PROMPT, parse_native
from test_core import Tokenizer, crystal


class FakeTokenizer(Tokenizer):
    pad_token_id = 129
    def decode(self, ids, **kwargs):
        if kwargs.get("skip_special_tokens"):
            ids = [i for i in ids if i not in self.all_special_ids]
        return super().decode(ids, **kwargs)
    def __call__(self, text, **kwargs):
        ids = torch.tensor([self.encode(text)])
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}


class FakeModel:
    device = "cpu"
    config = types.SimpleNamespace(hidden_size=2)
    def __init__(self, texts=()):
        self.texts, self.index = list(texts), 0
    def generate(self, input_ids, **kwargs):
        values = []
        for prefix in input_ids:
            text = self.texts[self.index]
            self.index += 1
            values.append(torch.tensor(prefix.tolist() + [ord(c) for c in text] + [128]))
        return torch.nn.utils.rnn.pad_sequence(values, batch_first=True, padding_value=129)
    def get_base_model(self):
        def decoder(input_ids, **kwargs):
            positions = torch.arange(input_ids.shape[1]).float()[None, :, None].repeat(1, 1, 2)
            return types.SimpleNamespace(last_hidden_state=positions)
        return types.SimpleNamespace(model=decoder)


class FakeStructure:
    @classmethod
    def from_str(cls, text, **kwargs):
        return types.SimpleNamespace(composition=types.SimpleNamespace(
            get_el_amt_dict=lambda: dict(parse_native(text).counts)))


def args_for(out, skills, arm="native", n=2, attempts=10):
    return types.SimpleNamespace(out=str(out), skills=str(skills), arm=arm,
        num_samples=n, batch_size=2, max_new_tokens=500, temperature=1.3,
        top_p=0.9, hmm_alpha=1.0, hmm=None, max_attempts=attempts, reference_csv=None,
        plaid_root="unused", base_model="fake", adapter="fake", base_revision=None,
        adapter_revision=None, attention=None, no_quantize=True, seed=42)


@unittest.skipIf(torch is None, "working PyTorch is required")
class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.skills = self.root / "SKILLS.md"
        self.skills.write_text("```plaid-skill\nquota: 1\n```", encoding="utf-8")
        self.teacher = {"vocab_size": 131, "eos_token_id": 128}

    def run_generation(self, texts, args, collect=False):
        def parse(text):
            parse_native(text)
            return text
        with patch.object(generate, "load_model", return_value=(FakeModel(texts), FakeTokenizer())), \
             patch.object(generate, "native_parser", return_value=(parse, "parser-hash")), \
             patch.object(generate, "teacher_identity", return_value=self.teacher), \
             patch.object(generate, "source_commit", return_value="commit"), \
             patch.dict("sys.modules", {"pymatgen": types.ModuleType("pymatgen"),
                                        "pymatgen.core": types.SimpleNamespace(Structure=FakeStructure)}):
            return generate.run(args, collect=collect)

    def test_native_keeps_duplicates_and_header_inconsistency(self):
        args = args_for(self.root / "native", self.skills)
        result = self.run_generation([crystal(), crystal(formula="FeO")], args)
        self.assertEqual((result["accepted"], result["attempts"]), (2, 2))
        self.assertEqual(result["policy_violations"]["header_body_composition_mismatch"], 1)
        self.assertEqual(result["batches_with_active_dfa"], 0)

    def test_mask_checks_same_batch_collisions_and_replenishes(self):
        args = args_for(self.root / "mask", self.skills, arm="mask")
        result = self.run_generation([crystal(), crystal(), crystal(group="P-1")], args)
        self.assertEqual((result["accepted"], result["attempts"]), (2, 3))
        self.assertEqual(result["failures"]["sketch_quota"], 1)
        self.assertEqual(result["batches_with_active_dfa"], 1)
        records = [json.loads(line) for line in (Path(args.out) / "attempts.jsonl").read_text().splitlines()]
        self.assertEqual([r["accepted"] for r in records], [True, False, True])
        self.assertEqual(records[0]["prompt_token_ids"], FakeTokenizer().encode(PROMPT))

    def test_collection_keeps_raw_invalid_targets(self):
        args = args_for(self.root / "collect", self.skills)
        result = self.run_generation([crystal(), "invalid"], args, collect=True)
        self.assertEqual(result["status"], "complete")
        self.assertEqual((result["accepted"], result["attempts"]), (1, 2))
        records = [json.loads(line) for line in (Path(args.out) / "attempts.jsonl").read_text().splitlines()]
        self.assertEqual(records[1]["text"], "invalid")
        self.assertEqual(records[1]["token_ids"][-1], 128)

    def test_hmm_reuses_backward_cache_across_unchanged_archive_batches(self):
        from ctrlg import HMM
        self.skills.write_text("```plaid-skill\nquota: 2\n```", encoding="utf-8")
        root = self.root / "hmm"
        root.mkdir()
        (root / "training_data_metadata.json").write_text(json.dumps({"teacher": self.teacher, "prompt": PROMPT}))
        args = args_for(self.root / "guided", self.skills, arm="hmm", n=6)
        args.hmm = str(root / "checkpoint-0")
        values = [crystal(), crystal()] + [crystal(group=f"P{i}") for i in range(2, 6)]
        with patch("ctrlg.HMM.from_pretrained", return_value=HMM(2, 131, 128)):
            result = self.run_generation(values, args)
        self.assertEqual(result["hmm_cache_builds"], 1)
        self.assertEqual(result["batches_with_active_dfa"], 2)

    def test_exhaustion_preserves_incomplete_run_and_refuses_overwrite(self):
        args = args_for(self.root / "exhausted", self.skills, arm="mask", attempts=2)
        with self.assertRaisesRegex(RuntimeError, "budget exhausted"):
            self.run_generation([crystal(), crystal()], args)
        manifest = json.loads((Path(args.out) / "manifest.json").read_text())
        self.assertEqual(manifest["status"], "attempt_budget_exhausted")
        with self.assertRaises(FileExistsError):
            self.run_generation([], args)

    def test_build_preserves_censored_targets_and_causal_lvd_alignment(self):
        source_dir = self.root / "raw"
        source_dir.mkdir()
        records = []
        for index in range(4):
            records.append({"attempt": index, "native": asdict(parse_native(crystal())),
                            "prompt_token_ids": [10, 11], "token_ids": [1, 2, 128], "terminated": True})
        records.append({"attempt": 4, "native": None, "prompt_token_ids": [10, 11],
                        "token_ids": [3, 4], "terminated": False})
        source = source_dir / "attempts.jsonl"
        source.write_text("\n".join(json.dumps(r) for r in records), encoding="utf-8")
        (source_dir / "manifest.json").write_text(json.dumps({"mode": "collect", "arm": "native",
            "status": "complete", "attempts": 5, "teacher": self.teacher, "prompt": PROMPT,
            "temperature": 1.3, "top_p": 0.9, "max_new_tokens": 500}))
        args = args_for(self.root / "data", self.skills)
        args.samples, args.train_chunks, args.lvd_samples = str(source), 2, 5
        args.embedding_budget_gib = 1
        with patch.object(distill, "load_model", return_value=(FakeModel(), FakeTokenizer())), \
             patch.object(distill, "teacher_identity", return_value=self.teacher):
            metadata = distill.build(args)
        self.assertEqual(metadata["train_rows"], 5)
        self.assertEqual(metadata["dev_rows"], 0)
        self.assertEqual(metadata["schema"], "plaid_output_hmm_v2")
        self.assertEqual(metadata["training_policy"], "all_collected_attempts")
        self.assertFalse(metadata["validation"])
        self.assertEqual(list(Path(args.out).glob("plaid.dev*")), [])
        embeddings = torch.load(Path(args.out) / "plaid.lvd.embeddings", weights_only=True)
        torch.testing.assert_close(embeddings[:, 0], torch.ones_like(embeddings[:, 0]))
        spans = json.loads((Path(args.out) / "plaid.train.spans.json").read_text())
        self.assertEqual(sorted(s["attempt"] for s in spans), list(range(5)))
        censored = [s for s in spans if s["attempt"] == 4][0]
        self.assertEqual((censored["length"], censored["terminated"]), (2, False))
        tensors = [torch.load(p, weights_only=True) for p in sorted(Path(args.out).glob("plaid.train.[0-9]*"))]
        all_rows = torch.cat(tensors)
        self.assertEqual(len(all_rows), 5)
        self.assertEqual(sum(row.tolist() == [1, 2, 128] for row in all_rows), 4)
        self.assertTrue(any(row.tolist() == [3, 4, -2] for row in all_rows))
        lvd = torch.load(Path(args.out) / "plaid.lvd", weights_only=True)
        self.assertEqual(len(lvd), 5)
        self.assertTrue(any(row.tolist() == [3, 4, -2] for row in lvd))
        # Training spans still describe exact observed output lengths with no context.
        import importlib.util
        trainer_path = Path(__file__).resolve().parents[2] / "distillation/train_hmm.py"
        spec = importlib.util.spec_from_file_location("_plaid_test_trainer", trainer_path)
        trainer = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(trainer)
        self.assertEqual(trainer.validate_spans(all_rows, spans, "train"), [0] * 5)

    def test_shared_trainer_runs_without_dev_data_and_saves_resumed_final_step(self):
        import importlib.util
        from ctrlg import HMM
        trainer_path = Path(__file__).resolve().parents[2] / "distillation/train_hmm.py"
        spec = importlib.util.spec_from_file_location("_plaid_no_validation_trainer", trainer_path)
        trainer = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(trainer)
        data = self.root / "data"
        data.mkdir()
        torch.save(torch.tensor([[1, 2, 0], [2, 1, -2]]), data / "plaid.train.0")
        torch.save(torch.tensor([[3, 0, -2]]), data / "plaid.train.1")
        output = self.root / "model"
        output.mkdir()
        model = HMM(2, 4, 0)
        saved = []
        def save(path):
            saved.append(Path(path).name)
            Path(path).mkdir(exist_ok=True)
        with patch.object(trainer.HMM, "from_pretrained", return_value=model), \
             patch.object(trainer.dist, "all_reduce"), \
             patch.object(trainer, "tqdm", side_effect=lambda values: values), \
             patch.object(trainer, "load_evaluation_data", side_effect=AssertionError("validation loaded")), \
             patch.object(trainer, "evaluation_scores", side_effect=AssertionError("validation scored")), \
             patch.object(model, "save_pretrained", side_effect=save):
            trainer.train_hmm(0, 1, output, 8, 8, data, "plaid", 2, 2, None,
                              [(2, 1), (1, 2)], output / "train.log", 0, .001,
                              device="cpu", validation=False)
        self.assertEqual(saved, ["checkpoint-12"])
        log = (output / "train.log").read_text()
        self.assertIn("validation=disabled", log)
        self.assertIn("checkpoint=12", log)
        self.assertNotIn("dev_score=", log)
        self.assertTrue(torch.isfinite(model.beta).all())

    def test_official_evaluation_commands_and_denominators(self):
        directory, plaid = self.root / "generation", self.root / "PLaID"
        directory.mkdir()
        plaid.mkdir()
        samples = directory / "samples.csv"
        samples.write_text("gen_str,cif,model_name\na,b,7b\nc,d,7b\n")
        (directory / "manifest.json").write_text(json.dumps({"mode": "generate", "status": "complete",
            "requested": 2, "accepted": 2, "attempts": 3, "elapsed_seconds": 10,
            "generated_tokens": 20, "arm": "mask", "skills": {"policy": "sketch_quota"}}))
        report = self.root / "report"
        commands = []
        def run(command, **kwargs):
            commands.append(command)
            if "evals.novelty" in command:
                Path(command[command.index("--sun_out") + 1]).write_text("num_stable,num_sun_materials\n1,1\n")
            return types.SimpleNamespace(stdout="test-environment", returncode=0)
        args = types.SimpleNamespace(samples=str(samples), plaid_root=str(plaid), out=str(report), run_name="test")
        with patch("ctrlg_plaid.evaluate.subprocess.run", side_effect=run):
            summary = evaluate(args)
        self.assertEqual(summary["sun_percent"], 50)
        self.assertAlmostEqual(summary["sun_percent_per_raw_attempt"], 100 / 3)
        physical = [c for c in commands if "evals.e_above_hull" in c][0]
        self.assertEqual(physical[physical.index("--filename") + 1], str(Path("new_llm_samples/test.csv")))
        self.assertIn("esen_batched", physical)
        with self.assertRaises(FileExistsError):
            evaluate(args)


if __name__ == "__main__":
    unittest.main()
