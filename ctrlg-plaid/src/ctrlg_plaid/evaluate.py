"""Delegate physical evaluation to the user's already validated PLaID checkout."""

import csv
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
import re

from .io import write_json, source_commit


def evaluate(args):
    samples = Path(args.samples).resolve()
    manifest = json.loads((samples.parent / "manifest.json").read_text())
    if manifest["mode"] != "generate" or manifest["status"] != "complete":
        raise ValueError("evaluation requires a complete generation run")
    with open(samples, newline="", encoding="utf-8") as source:
        count = sum(1 for _ in csv.DictReader(source))
    if count != manifest["requested"] or count != manifest["accepted"]:
        raise ValueError("sample count differs from original denominator")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.run_name):
        raise ValueError("run name must be a simple filename component")
    root, report = Path(args.plaid_root).resolve(), Path(args.out).resolve()
    original = root / "new_llm_samples" / f"{args.run_name}.csv"
    result_folder = root / "evals/results" / args.run_name
    if original.exists() or result_folder.exists() or (report.exists() and any(report.iterdir())):
        raise FileExistsError("evaluation paths already exist; use a fresh run name/output")
    original.parent.mkdir(parents=True, exist_ok=True)
    report.mkdir(parents=True, exist_ok=True)
    shutil.copy2(samples, original)
    freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True, check=True)
    (report / "environment.txt").write_text(freeze.stdout, encoding="utf-8")
    started = time.monotonic()
    commands = [
        [sys.executable, "-m", "evals.e_above_hull", "--filename", str(original.relative_to(root)),
         "--relaxer", "esen_batched", "--num_jobs", "1", "--fmax", "0.02", "--out_folder", args.run_name],
        [sys.executable, "-m", "evals.novelty", str(result_folder / f"{args.run_name}_esen_ehull_results.csv"),
         str(report / "matches.json"), args.run_name, "--tabular_dataset", "diffcsp_mp20",
         "--e_above_hull_maximum", "0.0", "--sun_out", str(report / "metrics.csv")]]
    write_json(report / "evaluation_manifest.json", {"status": "running", "commands": commands,
                                                     "plaid_commit": source_commit(root)})
    for command in commands:
        subprocess.run(command, cwd=root, check=True)
    with open(report / "metrics.csv", newline="", encoding="utf-8") as source:
        metrics = list(csv.DictReader(source))[-1]
    sun = int(float(metrics["num_sun_materials"]))
    stable = int(float(metrics["num_stable"]))
    elapsed = time.monotonic() - started
    total = manifest["elapsed_seconds"] + elapsed
    summary = {"status": "complete", "arm": manifest["arm"], "policy": manifest["skills"]["policy"],
               "generated_denominator": count, "raw_attempts": manifest["attempts"],
               "num_stable": stable, "num_sun": sun, "sun_percent": 100 * sun / count,
               "sun_percent_per_raw_attempt": 100 * sun / manifest["attempts"],
               "generated_tokens": manifest["generated_tokens"],
               "evaluation_seconds": elapsed, "generation_and_evaluation_seconds": total,
               "sun_per_allocated_gpu_hour": sun * 3600 / total,
               "notes": "single-GPU workload wall time including generator loading; excludes one-time HMM training and job startup",
               "metrics": metrics, "commands": commands, "plaid_commit": source_commit(root)}
    write_json(report / "summary.json", summary)
    write_json(report / "evaluation_manifest.json", {"status": "complete", "commands": commands})
    print(json.dumps(summary, indent=2), flush=True)
    return summary
