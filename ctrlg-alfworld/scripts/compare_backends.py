"""Prepare, run and summarize a matched, unmasked HF/vLLM accuracy diagnostic."""
import argparse
import json
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from ctrlg_alfworld.matched_comparison import (
    ARMS, FORMAT, ClosedLoopBackend, HFEngine, VLLMEngine, compare_runs,
    game_key, make_fixture, model_identity, replay, replay_metrics,
    tokenizer_fingerprint,
)
from ctrlg_alfworld.provenance import file_sha256, json_sha256, runtime_versions, source_tree_sha256
from ctrlg_alfworld.skills import SkillSet

ROOT = Path(__file__).resolve().parents[1]


def write_new(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as output:
        json.dump(value, output, indent=2)
        output.write("\n")


def run_games(engine, tokenizer, fixture, skills, config_path, split, max_steps):
    import numpy as np
    import torch
    import yaml
    import alfworld.agents.environment as environment
    from ctrlg_alfworld.agent_loop import run_episode
    config = yaml.safe_load(Path(config_path).read_text())
    if config["env"].get("domain_randomization") or config["env"].get("goal_desc_human_anns_prob", 0):
        raise ValueError("matched games require domain_randomization=false and fixed templated goals")
    config["general"]["random_seed"] = fixture["seeds"][0]
    factory = environment.get_environment(config["env"]["type"])(config, train_eval=split)
    # ALFWorld reads metadata for thousands of games during discovery. Discover
    # once; each trial still constructs a fresh, independently seeded environment.
    discovered = {}
    for path in factory.game_files:
        discovered.setdefault(game_key(path), []).append(path)
    records = []
    for profile in fixture["profiles"]:
        for seed in fixture["seeds"]:
            for episode in fixture["episodes"]:
                random.seed(seed)
                np.random.seed(seed)
                torch.manual_seed(seed)
                config["general"]["random_seed"] = seed
                matches = discovered.get(episode["game"], [])
                if len(matches) != 1:
                    raise ValueError(f"expected one matching game in {split}: {episode['game']}")
                # One game per fresh environment prevents train-mode shuffling
                # from changing the evaluated game or episode order.
                factory.game_files, factory.num_games = matches, 1
                env = factory.init_env(batch_size=1)
                env.seed(seed)
                backend = ClosedLoopBackend(engine, tokenizer, fixture,
                    profile=profile, seed=seed, episode=episode)
                try:
                    result = run_episode(env, backend, skills, "state_prompt", max_steps=max_steps)
                finally:
                    env.close()
                if game_key(result.gamefile) != episode["game"]:
                    raise ValueError("environment selected a different game")
                record = result.to_dict()
                record.update(profile=profile, seed=seed, game=episode["game"],
                    initial_prompt_sha256=episode["initial_prompt_sha256"])
                records.append(record)
                print(f"game {profile} seed={seed}: {episode['game']} success={result.success} steps={result.num_steps}", flush=True)
    return records


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    snapshot = commands.add_parser("snapshot", help="Resolve/download a single frozen snapshot for all arms")
    snapshot.add_argument("--model", required=True)
    snapshot.add_argument("--revision", default="main")
    snapshot.add_argument("--source-model", help="Original model ID when --model is a local directory")
    snapshot.add_argument("--out", required=True)
    prepare = commands.add_parser("prepare", help="Freeze phase prompts from selected observed sample attempts")
    prepare.add_argument("--samples", required=True)
    prepare.add_argument("--tokenizer", required=True)
    prepare.add_argument("--skills", default=str(ROOT/"templates/SKILLS.md"))
    prepare.add_argument("--out", required=True)
    prepare.add_argument("--temperature", type=float, default=.7)
    prepare.add_argument("--top-k", type=int, default=-1)
    prepare.add_argument("--top-p", type=float, default=1.)
    prepare.add_argument("--seeds", default="42")
    prepare.add_argument("--max-model-len", type=int, default=16384)
    prepare.add_argument("--max-cases", type=int, default=0, help="0 uses every executed decision")
    for phase, cap in (("thought",1024),("state",512),("action",32)):
        prepare.add_argument(f"--{phase}-tokens", type=int, default=cap)
    run = commands.add_parser("run", help="Run one arm against the same fixture and frozen snapshot")
    run.add_argument("--fixture", required=True)
    run.add_argument("--snapshot-info", required=True)
    run.add_argument("--arm", choices=ARMS, required=True)
    run.add_argument("--manifest")
    run.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    run.add_argument("--dtype", choices=("bfloat16","float16","float32"), default="bfloat16")
    run.add_argument("--device", default="cuda")
    run.add_argument("--skills", default=str(ROOT/"templates/SKILLS.md"))
    run.add_argument("--config", default=str(ROOT/"configs/config_tw.yaml"))
    run.add_argument("--split", choices=("train","eval_in_distribution","eval_out_of_distribution"), default="train")
    run.add_argument("--max-steps", type=int, default=50)
    run.add_argument("--skip-games", action="store_true", help="Replay only; task success is then unavailable")
    run.add_argument("--out", required=True)
    summarize = commands.add_parser("summarize", help="Reject mismatched runs and write paired comparisons")
    for arm in ARMS:
        summarize.add_argument("--"+arm.replace("_","-"), dest=arm, required=True)
    summarize.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    if Path(args.out).exists():
        parser.error("output already exists; select a new path")
    if args.command == "snapshot":
        path = Path(args.model)
        if not path.is_dir():
            from huggingface_hub import snapshot_download
            path = Path(snapshot_download(args.model, revision=args.revision))
        identity = model_identity(path)
        write_new(args.out, dict(source_model=args.source_model or args.model, model=identity))
        print(identity["snapshot"])
    elif args.command == "prepare":
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
        rows = [json.loads(line) for line in Path(args.samples).read_text().splitlines() if line.strip()]
        fixture = make_fixture(rows, tokenizer, SkillSet.from_file(args.skills),
            temperature=args.temperature, top_k=args.top_k, top_p=args.top_p,
            seeds=tuple(int(s) for s in args.seeds.split(",")),
            budgets={p:getattr(args,p+"_tokens") for p in ("thought","state","action")},
            max_model_len=args.max_model_len, max_cases=args.max_cases)
        fixture["source_samples_sha256"] = file_sha256(args.samples)
        write_new(args.out, fixture)
        print(f"Prepared {len(fixture['cases'])} decisions, {len(fixture['episodes'])} games; profiles=greedy,collection")
    elif args.command == "run":
        from transformers import AutoTokenizer
        fixture = json.loads(Path(args.fixture).read_text())
        if fixture.get("format") != FORMAT:
            raise ValueError("unsupported comparison fixture")
        frozen = json.loads(Path(args.snapshot_info).read_text())
        snapshot = frozen["model"]["snapshot"]
        if frozen["source_model"] != fixture["source_model"] or model_identity(snapshot) != frozen["model"]:
            raise ValueError("frozen snapshot model identity differs")
        tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
        if tokenizer_fingerprint(tokenizer) != fixture["tokenizer_sha256"]:
            raise ValueError("runtime tokenizer differs from fixture tokenizer")
        skills = SkillSet.from_file(args.skills)
        if skills.content_sha256 != fixture["skills_sha256"] or skills.raw_markdown != fixture["skills_text"]:
            raise ValueError("runtime skill document differs from frozen fixture")
        if args.arm == "hf":
            engine = HFEngine(snapshot, tokenizer, fixture, dtype=args.dtype, device=args.device)
        else:
            if not args.manifest:
                parser.error("vLLM arm requires --manifest")
            engine = VLLMEngine(snapshot, tokenizer, fixture, manifest=args.manifest,
                cache=args.arm.split("_")[1], base_url=args.base_url, dtype=args.dtype)
        contract = dict(fixture_sha256=file_sha256(args.fixture), model=frozen,
            tokenizer_sha256=fixture["tokenizer_sha256"], sampling=fixture["sampling"],
            profiles=fixture["profiles"], seeds=fixture["seeds"], budgets=fixture["budgets"],
            eos_token_ids=engine.eos_token_ids, dtype=args.dtype, max_model_len=fixture["max_model_len"],
            source_tree_sha256=source_tree_sha256(ROOT),
            games_enabled=not args.skip_games, split=args.split, max_steps=args.max_steps,
            replay_requests_expected=sum(len(c["phase_suffix_token_ids"]) for c in fixture["cases"])
                *len(fixture["profiles"])*len(fixture["seeds"]),
            episodes_expected=0 if args.skip_games else len(fixture["episodes"])*len(fixture["profiles"])*len(fixture["seeds"]),
            environment_config_sha256=file_sha256(args.config))
        records = replay(engine, tokenizer, fixture, skills)
        games = [] if args.skip_games else run_games(engine, tokenizer, fixture, skills,
            args.config, args.split, args.max_steps)
        write_new(args.out, dict(format=FORMAT, complete=True, arm=args.arm, contract=contract,
            runtime=runtime_versions(), server=getattr(engine,"manifest",None),
            cache_probe=engine.cache_probe, replay=records, episodes=games,
            replay_quality=replay_metrics(records)))
    else:
        runs = {arm:json.loads(Path(getattr(args,arm)).read_text()) for arm in ARMS}
        result = compare_runs(runs)
        write_new(args.out, result)
        print(json.dumps(dict(task_success=result["task_success"],
            replay_quality=result["replay_quality"]), indent=2))


if __name__ == "__main__":
    main()
