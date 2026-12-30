"""First-turn reproducibility probe. The compare command uses only the standard library."""

import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "configs/experiment_j.json"
ARMS = ("mask_only", "k8")
EPISODES = (1, 2, 3, 4, 8, 12, 38, 44, 56, 71, 82, 132)


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_fixture():
    fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
    games = fixture["games"]
    manifest = (ROOT / "configs/eval_ood_seed42_games.txt").read_text().splitlines()
    if (tuple(g["episode"] for g in games) != EPISODES or
            any(manifest[g["episode"] - 1] != g["gamefile"] for g in games)):
        raise ValueError("Experiment J requires the 12 selected seed-42 OOD games in order")
    return fixture


def passes(arm):
    # Keep the first two passes identical in both launches. Then test masking
    # with the checkpoint still loaded, without another server restart.
    return ("first", "repeat", "mask_control") if arm == "k8" else ("first", "repeat")


class ThoughtRecorder:
    """Observe the actual completions call before stop cropping or delimiter repair."""

    def __init__(self, completions):
        self.completions = completions
        self.record = None

    def create(self, **request):
        if request["stop"] != ["</think>"]:
            return self.completions.create(**request)
        if self.record is not None or "vllm_xargs" in request["extra_body"]:
            raise ValueError("Expected one unguided thought request per turn")
        response = self.completions.create(**request)
        choice = response.choices[0]
        ids = getattr(choice, "token_ids", None)
        if ids is None:
            ids = (choice.model_extra or {}).get("token_ids")
        if not ids:
            raise ValueError("Missing raw thought token IDs")
        self.record = dict(prompt_token_ids=list(request.pop("prompt")),
                           request=request, thought_token_ids=list(ids),
                           finish_reason=choice.finish_reason)
        return response


def replay(backend, skills, games, arm):
    from ctrlg_alfworld.hmm_context import build_hmm_context
    from ctrlg_alfworld.prompts import EpisodeHistory, task_key_from_gamefile

    recorder = ThoughtRecorder(backend.client.completions)
    backend.client = SimpleNamespace(completions=recorder)
    for name in passes(arm):
        guided = arm == "k8" and name != "mask_control"
        for game in games:
            task, obs = game["task"], game["initial_observation"]
            prompt = EpisodeHistory(backend.tokenizer, skills.raw_markdown, task, obs,
                                    enable_thinking=True).prompt()
            context = build_hmm_context(backend.tokenizer, task, obs, obs, [], k=8, max_tokens=1024)
            recorder.record = None
            turn = backend.generate_turn(
                prompt, skills, task_key_from_gamefile(game["gamefile"]),
                constrained=True, use_hmm=guided, greedy_head=True, hmm_context=context,
            )
            if not recorder.record or (turn.state_hmm_applied, turn.hmm_applied) != (guided, guided):
                raise ValueError(f"Unexpected first-turn guidance for {name}, game {game['episode']}")
            yield dict(episode=game["episode"], gamefile=game["gamefile"], trial=name,
                       use_hmm=guided, **recorder.record,
                       parsed_thought_sha256=sha(turn.parsed.thought),
                       thought_truncated=turn.thought_truncated,
                       state_token_ids=list(turn.state_token_ids), action=turn.parsed.action,
                       action_token_ids=list(turn.action_token_ids), telemetry=turn.phase_telemetry)


def nvidia_smi(*args):
    try:
        return subprocess.check_output(["nvidia-smi", *args], text=True, timeout=10).splitlines()
    except (OSError, subprocess.SubprocessError) as exc:
        print("WARNING: optional nvidia-smi query failed", exc, file=sys.stderr)
        return []


def mig_profile(device_uuid, name, inventory):
    # Slurm can remap CUDA device 0. The first listed slice may belong to another job.
    for line in inventory:
        match = re.match(r"\s*MIG\s+(\S+)\s+Device\s+\d+:\s+\(UUID:\s*(MIG-[^)]+)\)", line)
        if match and match[2].lower() in (device_uuid.lower(), "mig-" + device_uuid.lower()):
            return match[1]
    match = re.search(r"\bMIG\s+((?:\d+c\.)?\d+g\.\d+gb\S*)", name, re.IGNORECASE)
    return match[1] if match else None


def hardware_info():
    import torch

    device = torch.cuda.get_device_properties(0)
    uuid = str(getattr(device, "uuid", "unknown"))
    inventory = nvidia_smi("-L")
    drivers = nvidia_smi("--query-gpu=driver_version", "--format=csv,noheader")
    gpu = dict(name=device.name, uuid=uuid, multi_processor_count=device.multi_processor_count,
               mig_profile=mig_profile(uuid, device.name, inventory),
               total_memory=device.total_memory, capability=[device.major, device.minor],
               driver=drivers[0] if drivers else None, visible=os.environ.get("CUDA_VISIBLE_DEVICES"))
    # Keep node inventory separate from the device identity compared across arms.
    return dict(host=platform.node(), gpu=gpu, nvidia_smi_L=inventory)


def print_hardware(label, metadata):
    gpu = metadata["gpu"]
    print(label, metadata["host"], gpu.get("name"), "MIG", gpu.get("mig_profile") or "unknown",
          "SMs", gpu.get("multi_processor_count", "unknown"), "UUID", gpu.get("uuid"), flush=True)


def run(args, fixture):
    sys.path.insert(0, str(ROOT / "src"))
    from run_eval import validate_hmm_provenance
    from ctrlg_alfworld.backends import GenConfig, VLLMBackend
    from ctrlg_alfworld.prompts import PROMPT_FORMAT
    from ctrlg_alfworld.provenance import git_revision, runtime_versions, source_tree_sha256
    from ctrlg_alfworld.skills import SkillSet

    skills = SkillSet.from_file(ROOT / "templates/SKILLS.md")
    if skills.content_sha256 != fixture["skills_sha256"] or PROMPT_FORMAT != fixture["prompt_format"]:
        raise ValueError("Expected the Experiment I skills and prompt format")
    guided = args.arm == "k8"
    if guided != bool(args.hmm):
        raise ValueError("Only the k8 launch requires --hmm")
    validate_hmm_provenance(args.hmm, skillset=skills, model=fixture["model"], hmm_context_steps=8)
    config = GenConfig(enable_thinking=True, seed=42, beam_size=1, do_sample=False,
                       max_thought_tokens=1024, max_state_tokens=512, max_action_tokens=32,
                       hmm_context_steps=8, state_hmm_alpha=0.5, action_hmm_alpha=0.5)
    backend = VLLMBackend(fixture["model"], base_url=args.base_url, server_manifest=args.manifest,
                          hmm_path=args.hmm, gen_config=config, max_retries=0)
    if backend.runtime_info.get("hmm_sha256") != (fixture["hmm_sha256"] if guided else None):
        raise ValueError("Server checkpoint differs from Experiment I or unexpected HMM on mask server")
    metadata = dict(arm=args.arm, replica=args.replica, **hardware_info(),
                    job=os.environ.get("SLURM_JOB_ID"), array=os.environ.get("SLURM_ARRAY_JOB_ID"),
                    fixture_sha256=sha(FIXTURE.read_text(encoding="utf-8")),
                    git_revision=git_revision(ROOT.parent), source_sha256=source_tree_sha256(ROOT),
                    runtime=runtime_versions(), server=backend.runtime_info, config=asdict(config),
                    cache_verification=backend.cache_verification, sampling=backend.sampling_defaults)
    with (args.out / "runtime.json").open("x") as f:
        json.dump(metadata, f, indent=2)
    print_hardware(f"{args.replica}/{args.arm}", metadata)
    with (args.out / "turns.jsonl").open("x") as f:
        for record in replay(backend, skills, fixture["games"], args.arm):
            print(json.dumps(record, separators=(",", ":")), file=f, flush=True)
            print(args.arm, record["trial"], record["episode"], record["action"], flush=True)


def first_difference(left, right):
    """Zero-based offset, including when one sequence is a strict prefix."""
    for index, (a, b) in enumerate(zip(left, right)):
        if a != b:
            return index
    return min(len(left), len(right)) if len(left) != len(right) else None


def compare_pair(left, right):
    if len(left) != len(right):
        raise ValueError("Mismatched game counts")
    result = []
    for a, b in zip(left, right):
        prompt = first_difference(a["prompt_token_ids"], b["prompt_token_ids"])
        thought = first_difference(a["thought_token_ids"], b["thought_token_ids"])
        matched_input = prompt is None and a["request"] == b["request"]
        result.append(dict(episode=a["episode"], same_input=matched_input,
                           first_prompt_difference=prompt, same_settings=a["request"] == b["request"],
                           first_thought_difference=thought,
                           same_thought_text=a["parsed_thought_sha256"] == b["parsed_thought_sha256"],
                           same_state=a["state_token_ids"] == b["state_token_ids"],
                           same_action=a["action"] == b["action"]))
    return dict(games=len(result), identical_inputs=sum(r["same_input"] for r in result),
                identical_thought_ids_on_identical_inputs=sum(
                    r["same_input"] and r["first_thought_difference"] is None for r in result),
                identical_actions=sum(r["same_action"] for r in result), details=result)


def read_run(folder, fixture, replica, arm):
    meta = json.loads((folder / "runtime.json").read_text())
    expected_hmm = fixture["hmm_sha256"] if arm == "k8" else None
    if (meta["arm"] != arm or meta["replica"] != replica or
            meta["fixture_sha256"] != sha(FIXTURE.read_text(encoding="utf-8")) or
            meta["server"]["model"] != fixture["model"] or
            meta["server"].get("hmm_sha256") != expected_hmm):
        raise ValueError(f"Wrong launch metadata in {folder}")
    with (folder / "turns.jsonl").open() as f:
        rows = [json.loads(line) for line in f]
    expected = [(name, game) for name in passes(arm) for game in fixture["games"]]
    if len(rows) != len(expected):
        raise ValueError(f"Incomplete or duplicate records in {folder}: {len(rows)} of {len(expected)}")
    trials = {name: [] for name in passes(arm)}
    for row, (name, game) in zip(rows, expected):
        if (row["episode"] != game["episode"] or row["gamefile"] != game["gamefile"] or
                row["trial"] != name or row["use_hmm"] != (arm == "k8" and name != "mask_control") or
                not row["prompt_token_ids"] or not row["thought_token_ids"]):
            raise ValueError(f"Wrong or incomplete {name} record for game {game['episode']} in {folder}")
        trials[name].append(row)
    return meta, trials


def compare(root, fixture):
    comparisons, launches, references, runs = {}, {}, {}, {}
    for replica in (0, 1):
        for arm in ARMS:
            folder = root / f"replica_{replica}" / arm
            meta, trials = read_run(folder, fixture, replica, arm)
            key = f"{replica}/{arm}"
            launches[key] = {k: meta[k] for k in ("host", "gpu", "job", "array", "runtime",
                                                   "git_revision", "source_sha256", "config")}
            for name, rows in trials.items():
                runs[key + "/" + name] = rows
                # Experiment I retained parsed text and prompt lengths, not raw thought IDs.
                refs = {}
                for label in ARMS:
                    refs[label] = [g["episode"] for r, g in zip(rows, fixture["games"])
                                   if r["parsed_thought_sha256"] == g[label]["thought_sha256"]]
                refs["prompt_length_mismatches"] = [
                    g["episode"] for r, g in zip(rows, fixture["games"])
                    if len(r["prompt_token_ids"]) != g["prompt_tokens"]]
                refs["truncated"] = [r["episode"] for r in rows if r["thought_truncated"]]
                references[key + "/" + name] = refs

    def pair(a, b):
        comparisons[f"{a} vs {b}"] = compare_pair(runs[a], runs[b])

    for replica in (0, 1):
        for arm in ARMS:
            pair(f"{replica}/{arm}/first", f"{replica}/{arm}/repeat")
        for trial in ("first", "repeat"):
            pair(f"{replica}/mask_only/{trial}", f"{replica}/k8/{trial}")
        pair(f"{replica}/k8/repeat", f"{replica}/k8/mask_control")
        pair(f"{replica}/mask_only/repeat", f"{replica}/k8/mask_control")
    for arm in ARMS:
        for trial in passes(arm):
            pair(f"0/{arm}/{trial}", f"1/{arm}/{trial}")

    warnings = []
    for field in ("array", "source_sha256", "runtime", "config"):
        if len({json.dumps(m[field], sort_keys=True) for m in launches.values()}) > 1:
            warnings.append(f"Launches differ in {field}. Check runtime.json before attributing differences.")
    for replica in (0, 1):
        left, right = (launches[f"{replica}/{arm}"] for arm in ARMS)
        if any(left[key] != right[key] for key in ("job", "host", "gpu")):
            warnings.append(f"Replica {replica} has different jobs, hosts or GPUs across arms.")
    if any(ref["prompt_length_mismatches"] for ref in references.values()):
        warnings.append("Some prompts differ in length from Experiment I.")
    return dict(launches=launches, comparisons=comparisons, warnings=warnings,
                experiment_i_thought_text_matches=references)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("hardware", help="Show the allocated CUDA device and visible NVIDIA inventory")
    launch = commands.add_parser("run", help="Run one server's first-turn trials")
    launch.add_argument("--arm", choices=ARMS, required=True)
    launch.add_argument("--replica", type=int, choices=(0, 1), required=True)
    launch.add_argument("--base-url", required=True)
    launch.add_argument("--manifest", required=True)
    launch.add_argument("--out", type=Path, required=True)
    launch.add_argument("--hmm")
    commands.add_parser("compare", help="Compare all four launches").add_argument(
        "--root", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "hardware":
        print(json.dumps(hardware_info(), indent=2))
        return
    fixture = load_fixture()
    if args.command == "run":
        run(args, fixture)
        return
    report = compare(args.root, fixture)
    output = args.root / "summary.json"
    output.write_text(json.dumps(report, indent=2) + "\n")
    for label, metadata in report["launches"].items():
        print_hardware(label, metadata)
    for warning in report["warnings"]:
        print("WARNING", warning)
    print("Pair                                         Same inputs   Same thought IDs*   Same actions")
    for name, row in report["comparisons"].items():
        n, m = row["games"], row["identical_inputs"]
        ids = row["identical_thought_ids_on_identical_inputs"]
        print(f"{name:44} {m:2}/{n}          {ids:2}/{m:<2}              {row['identical_actions']:2}/{n}")
    print("* Only pairs with identical prompts and request settings. Details in", output)


if __name__ == "__main__":
    main()
