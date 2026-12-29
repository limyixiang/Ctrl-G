"""Replay identical completion prompts against cache-on/off servers.

First prepare a bounded teacher fixture on either server (--prepare). Each later
run sends those exact token IDs; sampled text never changes its trajectory.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ctrlg_alfworld.prompts import EpisodeHistory, PROMPT_FORMAT
from ctrlg_alfworld.backends import BaseBackend, GenConfig, ExactPrompt, _crop_chunk_at_stop
from ctrlg_alfworld.generation import GeneratedChunk
from ctrlg_alfworld.telemetry import summarize_phase_telemetry


def memory_snapshot():
    try:
        command = ["nvidia-smi", "--query-gpu=uuid,memory.used,memory.total", "--format=csv,noheader,nounits"]
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0]
        if visible:
            command.append("--id=" + visible)
        return subprocess.check_output(command, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def summarize_requests(records):
    turns = {}
    for record in records:
        turns.setdefault(record["step"], {})[record["phase"]] = record["telemetry"]
    return summarize_phase_telemetry(list(turns.values()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--tokenizer")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--fixture", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--decode-tokens", type=int, default=1, help="Fixed decode length for isolated prefill timing")
    parser.add_argument("--require-reuse", action="store_true")
    parser.add_argument("--thought-tokens", type=int, default=1024)
    parser.add_argument("--state-tokens", type=int, default=512)
    parser.add_argument("--action-tokens", type=int, default=32)
    parser.add_argument("--feedback-tokens", type=int, default=2048, help="Fixed synthetic feedback length to cross hybrid checkpoint boundaries")
    args = parser.parse_args()
    if args.decode_tokens < 1 or args.feedback_tokens < 0:
        parser.error("decode length must be positive and feedback length nonnegative")
    from openai import OpenAI
    from transformers import AutoTokenizer
    client = OpenAI(base_url=args.base_url, api_key="EMPTY", max_retries=0)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer or args.model)
    manifest = json.loads(Path(args.manifest).read_text())
    if manifest["prompt_format"] != PROMPT_FORMAT:
        parser.error("benchmark requires the current prompt format")
    def request(ids, budget, stops):
        started = time.perf_counter()
        response = client.completions.create(model=args.model, prompt=ids,
            max_tokens=budget, temperature=0, stop=stops, extra_body={
                "return_token_ids": True, "skip_special_tokens": False,
                "add_special_tokens": False, "include_stop_str_in_output": True,
                "seed": 42, "top_p": 1, "top_k": -1, "min_p": 0,
                "repetition_penalty": 1})
        latency = time.perf_counter() - started
        usage = response.usage
        details = getattr(usage, "prompt_tokens_details", None)
        cached = getattr(details, "cached_tokens", None)
        logical = usage.prompt_tokens
        return response.choices[0], dict(logical_input_tokens=logical,
            cached_input_tokens=cached, prefill_input_tokens=(logical-cached if cached is not None else None),
            generated_tokens=usage.completion_tokens, request_latency_seconds=latency)
    if args.prepare:
        scene = tokenizer.decode(tokenizer.encode(" You see a cupboard 1 with a plate 1, a bowl 1, and a cup 1." * 256, add_special_tokens=False)[:args.feedback_tokens], skip_special_tokens=False)
        fixed = [("go to countertop 1", "A cup 1 is on countertop 1."),
                 ("take cup 1 from countertop 1", "You pick up cup 1."),
                 ("put cup 1 in/on shelf 1", "Task complete.")]
        skills = (Path(__file__).resolve().parents[1]/"templates/SKILLS.md").read_text()
        history = EpisodeHistory(tokenizer, skills, "put a cup on shelf 1", "You see countertop 1 and shelf 1.")
        helper = BaseBackend()
        helper.tokenizer, helper.cfg = tokenizer, GenConfig()
        fixture = []
        initial_tokens = len(history.token_ids)
        for step, (action, observation) in enumerate(fixed):
            prompt = ExactPrompt(history.prompt(), tokenizer.encode(history.prompt(), add_special_tokens=False))
            for phase, budget, stop, next_open in [
                ("thought", args.thought_tokens, "</think>", "<state>"),
                ("state", args.state_tokens, "</state>", "<action>"),
                ("action", args.action_tokens, "</action>", "")]:
                if len(prompt.token_ids) + budget > manifest["max_model_len"]:
                    parser.error("fixture exceeds server context limit; reduce --feedback-tokens or increase --max-model-len")
                fixture.append(dict(step=step, phase=phase, prompt_token_ids=prompt.token_ids,
                    max_tokens=budget, stop=stop, canonical_tokens=len(history.token_ids)))
                choice, _ = request(prompt.token_ids, budget, [stop])
                if choice.token_ids is None:
                    raise RuntimeError("server must return exact token IDs")
                text, ids, found = _crop_chunk_at_stop(tokenizer, list(choice.token_ids), [stop])
                prompt = helper._extend_prompt(prompt, text, ids)
                if not found:
                    prompt = helper._extend_prompt(prompt, stop)
                prompt = helper._extend_prompt(prompt, next_open)
            # Commit the fixed executed action, independent of the sampled one.
            history.commit(action, observation + scene)
        Path(args.fixture).write_text(json.dumps(dict(prompt_format=PROMPT_FORMAT,
            tokenizer=args.tokenizer or args.model, initial_tokens=initial_tokens, requests=fixture)))
        print("Prepared fixed prompts; restart the server before measuring.")
        return
    fixture = json.loads(Path(args.fixture).read_text())
    if fixture["prompt_format"] != PROMPT_FORMAT or fixture["tokenizer"] != (args.tokenizer or args.model):
        parser.error("fixture format/tokenizer mismatch")
    records = []
    for item in fixture["requests"]:
        _, telemetry = request(item["prompt_token_ids"], args.decode_tokens, [])
        records.append(dict(step=item["step"], phase=item["phase"],
            canonical_tokens=item["canonical_tokens"], telemetry=telemetry,
            gpu_memory=memory_snapshot()))
    phase_reuse = any(r["phase"] != "thought" and
        r["telemetry"]["cached_input_tokens"] is not None and
        r["telemetry"]["cached_input_tokens"] > r["canonical_tokens"] for r in records)
    history_reuse = any(r["step"] > 0 and r["telemetry"]["cached_input_tokens"] is not None and
        r["telemetry"]["cached_input_tokens"] > fixture["initial_tokens"] for r in records)
    import hashlib
    result = dict(prompt_format=PROMPT_FORMAT, manifest=manifest,
        fixture_sha256=hashlib.sha256(Path(args.fixture).read_bytes()).hexdigest(),
        records=records, decode_tokens=args.decode_tokens, phase_reuse_beyond_canonical_prefix=phase_reuse,
        reuse_beyond_initial_history=history_reuse,
        totals=summarize_requests(records))
    Path(args.out).write_text(json.dumps(result, indent=2))
    if args.require_reuse and not (phase_reuse and history_reuse):
        raise SystemExit("Required cache reuse was not observed; inspect checkpoint alignment, cache capacity, and records")
    print(json.dumps(result["totals"], indent=2))


if __name__ == "__main__":
    main()
