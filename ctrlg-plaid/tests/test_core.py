import csv
import json
from pathlib import Path
import re
import tempfile
import types
import unittest
from unittest.mock import patch

from ctrlg_plaid.archive import Archive
from ctrlg_plaid.constraints import ExclusionCompiler, accepts
from ctrlg_plaid import distill
from ctrlg_plaid.distill import select_final_checkpoint
from ctrlg_plaid.native import (consistency_error, formula_key, composition_exclusion_pattern,
                               parse_native, sketch_exclusion_pattern)
from ctrlg_plaid.skills import Skills, load_skills
from ctrlg_plaid.generate import trim_tokens


def crystal(formula="Fe2O3", group="P1", rows=None, sites=5):
    if rows is None:
        rows = ["Fe 0.1 0.2 0.3 2a", "O 0.4 0.5 0.6 3b"]
    return (f"{formula}\nSpacegroup: {group}\nabc: 5.00 5.00 6.00\n"
            f"angles: 90 90 90\nSites ({sites})\n" + "\n".join(rows))


class Tokenizer:
    all_special_ids = [128, 129]
    eos_token_id = 128
    def __len__(self):
        return 131  # token 130 spans multiple characters, exercising boundary lifting.
    def decode(self, ids, **kwargs):
        return "".join("Fe2O3\n" if i == 130 else chr(i) if i < 128 else "<special>" for i in ids)
    def batch_decode(self, values, **kwargs):
        return [self.decode(v, **kwargs) for v in values]
    def encode(self, text):
        return [ord(char) for char in text]


class NativeTests(unittest.TestCase):
    def test_composition_aliases_and_boundaries(self):
        key = formula_key("Fe2O3")
        for text in ("O3Fe2", "Fe4 O6", "Fe2O3", "Fe1Fe1O3"):
            self.assertEqual(formula_key(text), key)
        self.assertNotEqual(formula_key("Fe2O30"), key)
        pattern = composition_exclusion_pattern(key, max_atoms=10, max_orders=6)
        for header in ("Fe2O3", "Fe4 O6", "O3Fe2"):
            self.assertIsNotNone(re.fullmatch(pattern, header + "\nanything"))
        for header in ("Fe2O30", "Fe2O3Na1", "Fe2O3X"):
            self.assertIsNone(re.fullmatch(pattern, header + "\nanything"))

    def test_actual_orbit_counts_and_expanded_sites(self):
        record = parse_native(crystal())
        self.assertEqual(record.composition, formula_key("Fe2O3"))
        self.assertIsNone(consistency_error(record))
        self.assertEqual(consistency_error(parse_native(crystal(sites=2))), "header_body_site_count_mismatch")
        self.assertEqual(consistency_error(parse_native(crystal(formula="FeO"))), "header_body_composition_mismatch")

    def test_sketch_is_order_invariant_and_ignores_coordinates(self):
        a = parse_native(crystal())
        b = parse_native(crystal(rows=["O 0.3 0.2 0.1 3b", "Fe 0.9 0.8 0.7 2a"]))
        self.assertEqual(a.sketch, b.sketch)
        self.assertRegex(crystal(rows=["O 0.3 0.2 0.1 3b", "Fe 0.9 0.8 0.7 2a"]),
                         sketch_exclusion_pattern(a))
        c = parse_native(crystal(group="P-1"))
        self.assertNotEqual(a.sketch, c.sketch)

    def test_invalid_elements_and_nonfinite_values(self):
        for text in ("Xx2O3", "", "Fe0O3", "Fe(OH)2"):
            with self.assertRaises(ValueError):
                formula_key(text)
        with self.assertRaises(ValueError):
            parse_native(crystal(rows=["Fe nan 0 0 2a", "O 0 0 0 3b"]))


class ArchiveTests(unittest.TestCase):
    def test_sketch_quota_keeps_polymorph_opportunities(self):
        archive = Archive(Skills(quota=2))
        a = parse_native(crystal())
        for _ in range(2):
            self.assertIsNone(archive.violation(a))
            archive.commit(a)
        self.assertEqual(archive.violation(a), "sketch_quota")
        self.assertIsNone(archive.violation(parse_native(crystal(group="P-1"))))
        self.assertTrue(archive.patterns())

    def test_strict_checks_actual_composition_and_generated_quota(self):
        a = parse_native(crystal())
        archive = Archive(Skills(policy="strict_composition", quota=1))
        self.assertIsNone(archive.violation(a))
        archive.commit(a)
        self.assertEqual(archive.violation(parse_native(crystal(group="P-1"))), "composition_quota")
        reference = Archive(Skills(policy="strict_composition", quota=1), training={a.composition: 1})
        self.assertEqual(reference.violation(a), "training_composition")

    def test_same_batch_sequential_commits(self):
        archive = Archive(Skills(quota=1))
        batch = [parse_native(crystal()), parse_native(crystal())]
        kept = 0
        for record in batch:
            if archive.violation(record) is None:
                archive.commit(record)
                kept += 1
        self.assertEqual(kept, 1)


class DFATests(unittest.TestCase):
    def setUp(self):
        self.tok = Tokenizer()
        self.compiler = ExclusionCompiler(self.tok)

    def test_character_language_survives_alternative_tokenization(self):
        pattern = composition_exclusion_pattern(formula_key("Fe2O3"), 10, 2)
        graph = self.compiler.compile([pattern], 200)
        self.assertEqual(graph["active_patterns"], 1)
        self.assertFalse(accepts(graph, self.tok.encode("Fe2O3\nmore")))
        self.assertFalse(accepts(graph, [130] + self.tok.encode("more")))
        self.assertFalse(accepts(graph, self.tok.encode("O6Fe4\nmore")))
        self.assertTrue(accepts(graph, self.tok.encode("Fe2O30\nmore")))
        self.assertTrue(accepts(graph, self.tok.encode("Fe2O3")))  # field not finished yet

    def test_sketch_excludes_coordinates_not_whole_composition(self):
        a = parse_native(crystal())
        graph = self.compiler.compile([sketch_exclusion_pattern(a)], 300)
        self.assertEqual(graph["active_patterns"], 1)
        self.assertFalse(accepts(graph, self.tok.encode(crystal())))
        self.assertFalse(accepts(graph, self.tok.encode(crystal(rows=["O 0 0 0 3b", "Fe 0 0 0 2a"]))))
        self.assertTrue(accepts(graph, self.tok.encode(crystal(group="P-1"))))

    def test_complete_verifier_covers_uncompiled_alias(self):
        archive = Archive(Skills(policy="strict_composition", quota=1, max_serialized_atoms=5),
                          training={formula_key("Fe2O3"): 1})
        graph = self.compiler.compile(archive.patterns(), 200)
        outside = crystal("Fe4O6", rows=["Fe 0 0 0 4a", "O 0 0 0 6b"], sites=10)
        self.assertTrue(accepts(graph, self.tok.encode(outside)))
        self.assertEqual(archive.violation(parse_native(outside)), "training_composition")

    def test_budget_is_shared_and_explicit(self):
        graph = self.compiler.compile(["ABCDEFGHIJKLMNOP"], 2)
        self.assertEqual(graph["active_patterns"], 0)
        self.assertEqual(graph["requested_patterns"], 1)
        self.assertEqual(graph["num_states"], 1)
        self.assertIs(self.compiler.compile(["ABCDEFGHIJKLMNOP"], 2), graph)

    def test_matches_python_regex_for_small_exhaustive_language(self):
        import itertools
        pattern = r"AB[\s\S]*|CA"
        graph = self.compiler.compile([pattern], 100)
        for length in range(5):
            for chars in itertools.product("ABC\n", repeat=length):
                text = "".join(chars)
                self.assertEqual(accepts(graph, self.tok.encode(text)), re.fullmatch(pattern, text) is None, text)


class DataAndSkillsTests(unittest.TestCase):
    def test_preserve_actual_eos_and_censoring(self):
        self.assertEqual(trim_tokens([1, 2, 9, 9, 9], 9), ([1, 2, 9], True))
        self.assertEqual(trim_tokens([1, 2], 9), ([1, 2], False))

    def test_skill_validation_and_duplicate_rejection(self):
        root = Path(__file__).resolve().parents[1]
        self.assertEqual(load_skills(root / "templates/SKILLS.md")[0].policy, "sketch_quota")
        self.assertEqual(load_skills(root / "templates/SKILLS-strict.md")[0].quota, 1)
        with self.assertRaises(ValueError):
            Skills(policy="strict_composition", quota=2)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "SKILLS.md"
            path.write_text("```plaid-skill\nquota: 1\nquota: 2\n```", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_skills(path)

    def test_final_checkpoint_follows_schedule_and_resume_not_likelihood_or_latest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for step in (0, 8, 16, 17, 24):
                (root / f"checkpoint-{step}").mkdir()
            (root / "train.log").write_text("8\t-1\t-1\n16\t-10\t-10\n")
            schedule = [(2, 4), (1, 1)]
            selected = select_final_checkpoint(root, schedule, resume_checkpoint=8)
            self.assertEqual(selected["checkpoint"], 17)
            self.assertEqual(selected["selection"], "fixed_em_schedule_final_checkpoint")
            self.assertFalse(selected["validation"])
            self.assertNotIn("dev_log_likelihood", selected)
            saved = json.loads((root / "checkpoint_selection.json").read_text())
            self.assertEqual(saved["path"], str((root / "checkpoint-17").resolve()))
            self.assertEqual(saved["em_schedule"], [[2, 4], [1, 1]])

    def test_missing_scheduled_checkpoint_does_not_fall_back(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "checkpoint-8").mkdir()
            with self.assertRaisesRegex(FileNotFoundError, "final scheduled checkpoint"):
                select_final_checkpoint(root, [(2, 8)])
            self.assertFalse((root / "checkpoint_selection.json").exists())

    def test_plaid_training_disables_validation_and_selects_default_schedule_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data, output = root / "data", root / "model"
            data.mkdir()
            metadata = {"schema": "plaid_output_hmm_v2", "train_chunks": 8,
                        "teacher": {"vocab_size": 131, "eos_token_id": 128}}
            (data / "metadata.json").write_text(json.dumps(metadata))
            args = types.SimpleNamespace(data=str(data), out=str(output), hidden_states=4096,
                resume_checkpoint=0, batch_size=32, save_per_step=8, seed=42,
                em_schedule="8,1;4,2;2,4;100,8")
            commands = []
            def run(command, **kwargs):
                commands.append(command)
                if "--output_file" in command:
                    Path(command[command.index("--output_file") + 1]).mkdir()
                else:
                    (output / "checkpoint-824").mkdir()
            with patch.object(distill.subprocess, "run", side_effect=run):
                selected = distill.train(args)
            self.assertEqual(selected["checkpoint"], 824)
            self.assertIn("--no_validation", commands[1])
            self.assertEqual(json.loads((output / "training_data_metadata.json").read_text()), metadata)

    def test_plaid_training_rejects_old_split_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "metadata.json").write_text(json.dumps({"schema": "plaid_output_hmm_v1"}))
            args = types.SimpleNamespace(data=str(root), out=str(root / "model"))
            with self.assertRaisesRegex(ValueError, "rebuild PLaID HMM data"), \
                 patch.object(distill.subprocess, "run") as run:
                distill.train(args)
            run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
