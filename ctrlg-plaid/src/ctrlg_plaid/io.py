"""Run provenance and append-only attempt records."""

import csv
import hashlib
import json
from pathlib import Path
import subprocess


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def file_hash(path):
    digest = hashlib.sha256()
    with open(path, "rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_commit(root):
    result = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"],
                            capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else None


def teacher_identity(args, model, tokenizer):
    from .model import tokenizer_fingerprint
    adapter = Path(args.adapter)
    weights = {}
    if adapter.is_dir():
        for path in sorted(adapter.glob("adapter*")):
            if path.is_file():
                weights[path.name] = file_hash(path)
    return {"base_model": args.base_model, "base_revision": args.base_revision,
            "resolved_base_commit": getattr(model.config, "_commit_hash", None),
            "adapter": str(adapter.resolve()) if adapter.is_dir() else args.adapter,
            "adapter_revision": args.adapter_revision, "adapter_files": weights,
            "tokenizer_sha256": tokenizer_fingerprint(tokenizer),
            "vocab_size": len(tokenizer), "eos_token_id": tokenizer.eos_token_id,
            "attention": args.attention, "quantize_4bit": not args.no_quantize}


def read_reference(path):
    from collections import Counter
    from .native import reduce_counts
    from pymatgen.core import Composition, Structure
    result = Counter()
    with open(path, newline="", encoding="utf-8") as source:
        for number, row in enumerate(csv.DictReader(source), start=2):
            try:
                # Use CIFs when present, aligning the exclusion key with the scored material.
                comp = (Structure.from_str(row["cif"], fmt="cif").composition
                        if row.get("cif") else Composition(row["pretty_formula"]))
                integer, _ = comp.get_integer_formula_and_factor()
                result[reduce_counts({e: int(n) for e, n in Composition(integer).get_el_amt_dict().items()})] += 1
            except Exception as error:
                raise ValueError(f"invalid reference composition at CSV row {number}") from error
    if not result:
        raise ValueError("reference CSV has no compositions")
    return result
