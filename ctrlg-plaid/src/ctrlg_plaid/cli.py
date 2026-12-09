"""All cluster commands are available through python -m ctrlg_plaid."""

import argparse
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    def teacher(p):
        p.add_argument("--base-model", default="Qwen/Qwen2.5-7B")
        p.add_argument("--base-revision")
        p.add_argument("--adapter", required=True, help="published train_dpo adapter directory")
        p.add_argument("--adapter-revision")
        p.add_argument("--attention", choices=["sdpa", "eager", "flash_attention_2"], default=None)
        p.add_argument("--no-quantize", action="store_true")
        p.add_argument("--seed", type=int, default=42)
    for name in ("generate", "collect"):
        p = sub.add_parser(name)
        teacher(p)
        p.add_argument("--plaid-root", required=True)
        p.add_argument("--out", required=True)
        p.add_argument("--skills", required=True)
        p.add_argument("--arm", choices=["native", "mask", "hmm"], default="native")
        p.add_argument("--hmm")
        p.add_argument("--hmm-alpha", type=float, default=1.0)
        p.add_argument("--reference-csv")
        p.add_argument("--num-samples", type=int, default=10000 if name == "generate" else 50000)
        p.add_argument("--batch-size", type=int, default=16)
        p.add_argument("--max-new-tokens", type=int, default=500)
        p.add_argument("--max-attempts", type=int)
        p.add_argument("--temperature", type=float, default=1.3)
        p.add_argument("--top-p", type=float, default=0.9)
    p = sub.add_parser("build-hmm-data")
    teacher(p)
    p.add_argument("--samples", required=True, help="attempts.jsonl from collect")
    p.add_argument("--out", required=True)
    p.add_argument("--train-chunks", type=int, default=8)
    p.add_argument("--dev-fraction", type=float, default=0.1)
    p.add_argument("--lvd-samples", type=int, default=1024)
    p.add_argument("--embedding-budget-gib", type=float, default=16)
    p = sub.add_parser("train-hmm")
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--hidden-states", type=int, default=4096)
    p.add_argument("--resume-checkpoint", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--save-per-step", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--em-schedule", default="8,1;4,2;2,4;100,8")
    p = sub.add_parser("evaluate")
    p.add_argument("--samples", required=True)
    p.add_argument("--plaid-root", required=True)
    p.add_argument("--run-name", required=True)
    p.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    if args.command in {"generate", "collect"}:
        from .generate import run
        return run(args, collect=args.command == "collect")
    if args.command == "build-hmm-data":
        from .distill import build
        return build(args)
    if args.command == "train-hmm":
        from .distill import train
        return train(args)
    from .evaluate import evaluate
    return evaluate(args)
