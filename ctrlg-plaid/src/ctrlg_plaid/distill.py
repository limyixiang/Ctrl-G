"""Output-only HMM targets, native-prompt LVD, and the existing Ctrl-G EM trainer."""

from collections import defaultdict
import json
import math
from pathlib import Path
import random
import subprocess
import sys

from .io import file_hash, teacher_identity, write_json
from .model import load_model
from .native import PROMPT


def split_records(records, fraction, seed):
    """Keep exact duplicates and native Wyckoff sketch families in one split."""
    groups = defaultdict(list)
    for record in records:
        native = record.get("native")
        group = (json.dumps([native["composition"], native["space_group"], sorted(native["orbits"])])
                 if native else json.dumps(record["token_ids"]))
        groups[group].append(record)
    if len(groups) < 2 or not 0 < fraction < 1:
        raise ValueError("need at least two families and a dev fraction in (0, 1)")
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    n_dev = max(1, min(len(keys) - 1, round(len(keys) * fraction)))
    dev_keys = set(keys[:n_dev])
    train = [r for key in keys if key not in dev_keys for r in groups[key]]
    dev = [r for key in keys if key in dev_keys for r in groups[key]]
    return train, dev


def build(args):
    import torch
    source = Path(args.samples).resolve()
    manifest = json.loads((source.parent / "manifest.json").read_text())
    if manifest["mode"] != "collect" or manifest["arm"] != "native" or manifest["status"] != "complete":
        raise ValueError("build requires a complete, unfiltered native collection")
    records = [json.loads(line) for line in source.read_text().splitlines() if line.strip()]
    if len(records) != manifest["attempts"] or any(not r["token_ids"] for r in records):
        raise ValueError("attempt count mismatch or empty observed target")
    out = Path(args.out).resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("build requires a fresh output directory")
    if args.train_chunks < 1 or args.lvd_samples < 1 or args.embedding_budget_gib <= 0:
        raise ValueError("chunk count, LVD count, and embedding budget must be positive")
    train, dev = split_records(records, args.dev_fraction, args.seed)
    if len(train) < args.train_chunks:
        raise ValueError("fewer training records than chunks")
    # The LVD subset is strictly from train, including parse failures and censored outputs.
    lvd = random.Random(args.seed).sample(train, min(args.lvd_samples, len(train)))
    model, tokenizer = load_model(args.base_model, args.adapter, args.base_revision,
                                   args.adapter_revision, args.attention, not args.no_quantize)
    if teacher_identity(args, model, tokenizer) != manifest["teacher"] or manifest["prompt"] != PROMPT:
        raise ValueError("collection and LVD teacher/tokenizer/prompt mismatch")
    vocab, eos = len(tokenizer), tokenizer.eos_token_id
    for record in records:
        ids = record["token_ids"]
        if any(type(i) is not int or not 0 <= i < vocab for i in ids):
            raise ValueError("invalid observed token ID")
        if (eos in ids and ids.index(eos) != len(ids) - 1) or record["terminated"] != (ids[-1] == eos):
            raise ValueError("EOS/censoring metadata mismatch")
    width = max(len(r["token_ids"]) for r in records)
    def tensor(rows):
        result = torch.full((len(rows), width), -2, dtype=torch.long)
        for index, row in enumerate(rows):
            result[index, :len(row["token_ids"])] = torch.tensor(row["token_ids"])
        return result
    def spans(rows):
        return [{"length": len(r["token_ids"]), "context_length": 0, "attempt": r["attempt"],
                 "terminated": r["terminated"]} for r in rows]
    hidden = model.config.hidden_size
    estimate = len(lvd) * width * hidden * 2 / 2**30
    if estimate > args.embedding_budget_gib:
        raise MemoryError(f"LVD embeddings require {estimate:.2f} GiB; lower --lvd-samples")
    out.mkdir(parents=True, exist_ok=True)
    prefix = out / "plaid"
    for index in range(args.train_chunks):
        begin, end = len(train) * index // args.train_chunks, len(train) * (index + 1) // args.train_chunks
        torch.save(tensor(train[begin:end]), f"{prefix}.train.{index}")
    torch.save(tensor(dev), f"{prefix}.dev")
    torch.save(tensor(lvd), f"{prefix}.lvd")
    write_json(f"{prefix}.train.spans.json", spans(train))
    write_json(f"{prefix}.dev.spans.json", spans(dev))
    embeddings = torch.zeros((len(lvd), width, hidden), dtype=torch.bfloat16)
    # get_base_model retains adapter modules; .model avoids materializing vocabulary logits.
    decoder = model.get_base_model().model
    for index, record in enumerate(lvd):
        prompt, target = record["prompt_token_ids"], record["token_ids"]
        if not prompt:
            raise ValueError("LVD requires a causal predecessor token")
        ids = torch.tensor([prompt + target], device=model.device)
        with torch.inference_mode():
            output = decoder(input_ids=ids, use_cache=False, return_dict=True)
        aligned = output.last_hidden_state[0, len(prompt) - 1:len(prompt) + len(target) - 1]
        embeddings[index, :len(target)] = aligned.detach().cpu().to(torch.bfloat16)
        del output, aligned, ids
        if (index + 1) % 100 == 0:
            print(f"LVD embeddings: {index + 1}/{len(lvd)}", flush=True)
    torch.save(embeddings, f"{prefix}.lvd.embeddings")
    metadata = {"schema": "plaid_output_hmm_v1", "teacher": manifest["teacher"], "prompt": PROMPT,
                "source_sha256": file_hash(source), "seed": args.seed,
                "sampling": {k: manifest[k] for k in ("temperature", "top_p", "max_new_tokens")},
                "train_rows": len(train), "dev_rows": len(dev), "lvd_rows": len(lvd),
                "train_chunks": args.train_chunks, "width": width,
                "split_unit": "native_wyckoff_sketch_or_exact_invalid_target",
                "target": "exact observed output tokens; actual EOS only; -2 padding",
                "lvd_alignment": "native prompt causal predecessor hidden state"}
    write_json(out / "metadata.json", metadata)
    return metadata


def select_checkpoint(root):
    candidates = []
    with open(Path(root) / "train.log") as source:
        for line in source:
            parts = line.strip().split("\t")
            if len(parts) == 3:
                try:
                    step, dev = int(parts[0]), float(parts[2])
                except ValueError:
                    continue
                if math.isfinite(dev) and (Path(root) / f"checkpoint-{step}").is_dir():
                    candidates.append((dev, step))
    if not candidates:
        raise ValueError("no saved checkpoint with finite development likelihood")
    dev, step = max(candidates)
    value = {"checkpoint": step, "path": str((Path(root) / f"checkpoint-{step}").resolve()),
             "dev_log_likelihood": dev, "metric": "mean output log likelihood per raw attempt"}
    write_json(Path(root) / "checkpoint_selection.json", value)
    print(value["path"], flush=True)
    return value


def train(args):
    root, data = Path(args.out).resolve(), Path(args.data).resolve()
    metadata = json.loads((data / "metadata.json").read_text())
    if metadata["schema"] != "plaid_output_hmm_v1":
        raise ValueError("wrong data format")
    schedule = [tuple(map(int, part.split(","))) for part in args.em_schedule.split(";") if part]
    if not schedule or any(len(pair) != 2 or min(pair) < 1 for pair in schedule):
        raise ValueError("invalid EM schedule")
    if args.resume_checkpoint < 0 or args.hidden_states < 2 or args.batch_size < 1 or args.save_per_step < 1:
        raise ValueError("invalid training parameter")
    repo = Path(__file__).resolve().parents[3]
    if args.resume_checkpoint == 0:
        if root.exists() and any(root.iterdir()):
            raise FileExistsError("initial training requires a fresh output directory")
        root.mkdir(parents=True, exist_ok=True)
        write_json(root / "training_data_metadata.json", metadata)
        subprocess.run([sys.executable, str(repo / "distillation/lvd_hmm.py"),
                        "--sequences_file", str(data / "plaid.lvd"),
                        "--embeddings_file", str(data / "plaid.lvd.embeddings"),
                        "--hidden_states", str(args.hidden_states),
                        "--vocab_size", str(metadata["teacher"]["vocab_size"]),
                        "--eos_token_id", str(metadata["teacher"]["eos_token_id"]),
                        "--seed", str(args.seed), "--output_file", str(root / "checkpoint-0")], check=True)
    else:
        if json.loads((root / "training_data_metadata.json").read_text()) != metadata:
            raise ValueError("resume data provenance mismatch")
        checkpoint = root / f"checkpoint-{args.resume_checkpoint}"
        if not checkpoint.is_dir():
            raise FileNotFoundError(checkpoint)
        config = json.loads((checkpoint / "config.json").read_text())
        if config["hidden_states"] != args.hidden_states:
            raise ValueError("resume hidden-state size differs from checkpoint")
    subprocess.run([sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node=1",
                    str(repo / "distillation/train_hmm.py"), "--model_path", str(root),
                    "--checkpoint", str(args.resume_checkpoint), "--save_per_step", str(args.save_per_step),
                    "--data_path", str(data), "--dataset", "plaid", "--total_chunks", str(metadata["train_chunks"]),
                    "--batch_size", str(args.batch_size), "--em_schedule", args.em_schedule,
                    "--seed", str(args.seed), "--log_file", str(root / "train.log")], check=True)
    return select_checkpoint(root)
