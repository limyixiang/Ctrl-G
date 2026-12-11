"""Controlled, unmasked HF/vLLM diagnostics with frozen phase prompts.

Oracle admissible commands are used only by score_output, after generation.
This experiment runner deliberately does not change production backend defaults.
"""
from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path
import time

import torch

from .backends import (BaseBackend, ExactPrompt, GenConfig, StopOnStrings,
                       VLLMBackend, _crop_chunk_at_stop, _synchronize_if_cuda,
                       load_generation_defaults)
from .constraints import action_grammar_valid, parse_state
from .generation import GeneratedChunk
from .prompts import ACTION_CLOSE, PROMPT_FORMAT, STATE_CLOSE, THINK_CLOSE
from .provenance import file_sha256, json_sha256
from .skills import SkillSet


FORMAT = "matched_backend_comparison_v1"
STOPS = {"thought": THINK_CLOSE, "state": STATE_CLOSE, "action": ACTION_CLOSE}
ARMS = ("hf", "vllm_off", "vllm_on")


def tokenizer_fingerprint(tokenizer):
    return json_sha256(dict(vocab=tokenizer.get_vocab(),
        eos=tokenizer.eos_token_id, bos=tokenizer.bos_token_id,
        pad=tokenizer.pad_token_id, chat_template=tokenizer.chat_template))


def game_key(path):
    parts = str(path).replace("\\", "/").split("/")
    return "/".join(parts[-3:])


def make_fixture(rows, tokenizer, skills, *, temperature=.7, top_k=-1, top_p=1.,
                 seeds=(42,), budgets=None, max_model_len=16384, max_cases=0):
    if not rows or not seeds or not math.isfinite(temperature) or temperature <= 0 or not 0 < top_p <= 1:
        raise ValueError("nonempty samples/seeds, positive temperature and 0 < top_p <= 1 required")
    if len(set(seeds)) != len(seeds) or any(type(s) is not int or not 0 <= s < 2**63 for s in seeds):
        raise ValueError("seeds must be unique nonnegative 63-bit integers")
    if max_cases < 0:
        raise ValueError("max_cases must be nonnegative")
    if top_k != -1 and top_k < 1:
        raise ValueError("top_k must be -1 (disabled) or positive")
    budgets = budgets or dict(thought=1024, state=512, action=32)
    if set(budgets) != set(STOPS) or any(v < 1 for v in budgets.values()):
        raise ValueError("positive thought/state/action budgets required")
    modes = {r.get("enable_thinking", True) for r in rows}
    models = {r["model"] for r in rows}
    if len(modes) != 1 or len(models) != 1:
        raise ValueError("mixed model or thinking modes in samples")
    helper = BaseBackend()
    helper.tokenizer = tokenizer
    helper.cfg = GenConfig(enable_thinking=modes.pop())
    cases, episodes, seen = [], {}, set()
    for row in sorted(rows, key=lambda r: (r["episode"], r["step"], r["sample"])):
        if row.get("prompt_format") != PROMPT_FORMAT:
            raise ValueError("comparison requires current canonical prompt_format")
        if row["skills_sha256"] != skills.content_sha256:
            raise ValueError("sample skills differ from the supplied skill document")
        # One observed decision per actual environment state, without retry weighting.
        if row.get("selected_for_execution") is not True:
            continue
        key = (row["episode"], row["step"])
        if key in seen:
            raise ValueError("multiple selected attempts for one episode/step")
        seen.add(key)
        base = list(row["prompt_token_ids"])
        if tokenizer.decode(base, skip_special_tokens=False) != row["prompt_text"]:
            raise ValueError("sample prompt tokens disagree with the selected tokenizer")
        if tokenizer.encode(row["prompt_text"], add_special_tokens=False) != base:
            raise ValueError("sample prompt tokenization differs")
        def chunk(phase):
            ids = tuple(row[f"{phase}_token_ids"])
            return GeneratedChunk(tokenizer.decode(ids, skip_special_tokens=False), ids,
                row[f"{phase}_stop_found"], row[f"{phase}_truncated"], 0.)
        thought, state = chunk("thought"), chunk("state")
        prompt = ExactPrompt(row["prompt_text"], base)
        state_prompt = helper._state_prompt(prompt, thought)
        # Rebuild with the fixed delimiter assembly; never copy an old doubled opener.
        head = helper._assemble_head(thought, state, use_state=True)
        suffixes = dict(state=state_prompt.token_ids[len(base):], action=list(head.chunk.token_ids))
        if helper.cfg.enable_thinking:
            suffixes = dict(thought=[], **suffixes)
        if any(len(base) + len(suffix) + budgets[phase] > max_model_len
               for phase, suffix in suffixes.items()):
            raise ValueError(f"episode/step {key} exceeds the common context budget")
        case = dict(id=f"{row['episode']}:{row['step']}", episode=row["episode"],
            step=row["step"], task_key=row["task_key"], game=game_key(row["gamefile"]),
            prompt_token_ids=base, phase_suffix_token_ids=suffixes,
            admissible_gt=row["admissible_gt"], reference_action=row["action"])
        cases.append(case)
        if row["step"] == 0:
            episodes[case["game"]] = dict(game=case["game"], episode=row["episode"],
                initial_prompt_sha256=json_sha256(base))
    if max_cases:
        cases = cases[:max_cases]
    if not cases:
        raise ValueError("no executed decisions in samples")
    relevant = {c["game"] for c in cases}
    if relevant - episodes.keys():
        raise ValueError("each selected game needs its step-zero sample for initial-prompt verification")
    return dict(format=FORMAT, prompt_format=PROMPT_FORMAT, source_model=models.pop(),
        tokenizer_sha256=tokenizer_fingerprint(tokenizer), skills_text=skills.raw_markdown,
        skills_sha256=skills.content_sha256, enable_thinking=helper.cfg.enable_thinking,
        sampling=dict(top_k=top_k, top_p=top_p, min_p=0., repetition_penalty=1.),
        profiles=dict(greedy=dict(thought=0., state=0., action=0.),
                      collection=dict(thought=0., state=temperature, action=temperature)),
        seeds=list(seeds), budgets=budgets, max_model_len=max_model_len,
        episodes=[v for k,v in episodes.items() if k in relevant], cases=cases)


def model_identity(snapshot):
    path = Path(snapshot).resolve()
    weights = sorted(path.glob("*.safetensors"))
    if not weights or not (path / "config.json").is_file():
        raise ValueError("--model must be one local model snapshot with config and safetensors weights")
    config = json.loads((path / "config.json").read_text())
    if config.get("quantization_config"):
        raise ValueError("matched comparison requires an unquantized checkpoint")
    return dict(snapshot=str(path), revision=path.name if path.parent.name == "snapshots" else None,
        config_sha256=file_sha256(path/"config.json"),
        generation_config_sha256=file_sha256(path/"generation_config.json") if (path/"generation_config.json").exists() else None,
        weights=[dict(name=w.name, bytes=w.stat().st_size) for w in weights])


def eos_ids(snapshot, tokenizer):
    value = load_generation_defaults(str(snapshot)).eos_token_id
    value = value if isinstance(value, list) else [value]
    return sorted({i for i in [*value, tokenizer.eos_token_id] if i is not None})


def hf_generation_config(sampling, eos, *, temperature, budget, pad_token_id):
    from transformers import GenerationConfig
    # A fresh config avoids implicit model generation defaults or processors.
    return GenerationConfig(do_sample=temperature > 0, temperature=temperature or 1.,
        top_k=0 if sampling["top_k"] == -1 else sampling["top_k"],
        top_p=sampling["top_p"], min_p=sampling["min_p"],
        repetition_penalty=sampling["repetition_penalty"],
        eos_token_id=eos, pad_token_id=pad_token_id,
        max_new_tokens=budget, min_new_tokens=0, num_beams=1,
        num_return_sequences=1, use_cache=True)


class HFEngine:
    def __init__(self, snapshot, tokenizer, fixture, *, dtype="bfloat16", device="cuda"):
        from transformers import AutoConfig, AutoModelForCausalLM
        config = AutoConfig.from_pretrained(snapshot, local_files_only=True)
        # Qwen3.5 checkpoints use the conditional-generation (vision/text) class,
        # even though this experiment supplies text tokens only.
        if config.model_type == "qwen3_5":
            from transformers import Qwen3_5ForConditionalGeneration
            model_class = Qwen3_5ForConditionalGeneration
        else:
            model_class = AutoModelForCausalLM
        self.model = model_class.from_pretrained(snapshot, local_files_only=True,
            dtype=getattr(torch, dtype)).to(device).eval()
        from transformers import GenerationConfig
        # Both Transformers 4 and 5 may merge model defaults into a supplied
        # config. Replace that fallback too, so unset processors stay neutral.
        self.model.generation_config = GenerationConfig()
        self.tokenizer, self.fixture, self.device = tokenizer, fixture, device
        self.eos_token_ids = eos_ids(snapshot, tokenizer)
        self.cache_probe = None

    def generate(self, ids, phase, temperature, seed):
        from transformers import StoppingCriteriaList
        torch.manual_seed(seed)
        if str(self.device).startswith("cuda"):
            torch.cuda.manual_seed_all(seed)
        inputs = torch.tensor([ids], dtype=torch.long, device=self.device)
        config = hf_generation_config(self.fixture["sampling"], self.eos_token_ids,
            temperature=temperature, budget=self.fixture["budgets"][phase],
            pad_token_id=self.tokenizer.eos_token_id)
        _synchronize_if_cuda(self.device)
        start = time.perf_counter()
        with torch.inference_mode():
            output = self.model.generate(input_ids=inputs, attention_mask=torch.ones_like(inputs),
                generation_config=config,
                stopping_criteria=StoppingCriteriaList([StopOnStrings([STOPS[phase]], self.tokenizer, len(ids))]))
        _synchronize_if_cuda(self.device)
        latency = time.perf_counter() - start
        sampled = output[0, len(ids):].tolist()
        text, cropped, found = _crop_chunk_at_stop(self.tokenizer, sampled, [STOPS[phase]])
        return GeneratedChunk(text, tuple(cropped), found, not found, latency,
            telemetry=dict(logical_input_tokens=len(ids), cached_input_tokens=None,
                prefill_input_tokens=None, generated_tokens=len(sampled), request_latency_seconds=latency))


def validate_server_manifest(manifest, *, snapshot, cache, dtype, max_model_len):
    expected = dict(model=str(Path(snapshot).resolve()), prompt_format=PROMPT_FORMAT,
        vllm_version="0.17.1", enable_prefix_caching=cache == "on",
        mamba_cache_mode="align" if cache == "on" else "none", dtype=dtype,
        tensor_parallel_size=1, max_num_seqs=1, max_model_len=max_model_len,
        async_scheduling=False, speculative_decoding=False)
    mismatch = [k for k,v in expected.items() if manifest.get(k) != v]
    if mismatch or manifest.get("hmm_sha256"):
        raise ValueError("comparison server mismatch: " + ", ".join(mismatch or ["unexpected HMM"]))


class VLLMEngine:
    def __init__(self, snapshot, tokenizer, fixture, *, manifest, cache, base_url, dtype="bfloat16"):
        from openai import OpenAI
        self.manifest = json.loads(Path(manifest).read_text())
        validate_server_manifest(self.manifest, snapshot=snapshot, cache=cache,
            dtype=dtype, max_model_len=fixture["max_model_len"])
        self.backend = object.__new__(VLLMBackend)
        self.backend.client = OpenAI(base_url=base_url, api_key="EMPTY", max_retries=0, timeout=600)
        if self.backend.client.get("../version", cast_to=dict)["version"] != "0.17.1":
            raise ValueError("live vLLM version differs from pinned comparison version")
        self.backend.tokenizer, self.backend.model = tokenizer, str(Path(snapshot).resolve())
        self.backend.cfg = GenConfig()
        self.backend.sampling_defaults = fixture["sampling"]
        self.eos_token_ids = self.backend.eos_token_ids = eos_ids(snapshot, tokenizer)
        self.fixture, self.cache = fixture, cache
        # Warm-up is excluded from accuracy/timing metrics. Both draws are greedy.
        ids = fixture["cases"][0]["prompt_token_ids"]
        first = self.backend._generate_until(ExactPrompt(tokenizer.decode(ids, skip_special_tokens=False), ids), [], 1, seed=42)
        second = self.backend._generate_until(ExactPrompt(tokenizer.decode(ids, skip_special_tokens=False), ids), [], 1, seed=42)
        cached = second.telemetry["cached_input_tokens"]
        if cached is None or (cache == "on" and cached <= 0) or (cache == "off" and cached != 0):
            raise ValueError(f"cache-{cache} telemetry did not verify the requested treatment: {cached}")
        self.cache_probe = dict(cached_input_tokens=cached,
            repeated_greedy_token_agreement=first.token_ids == second.token_ids,
            first_token_ids=list(first.token_ids), second_token_ids=list(second.token_ids))

    def generate(self, ids, phase, temperature, seed):
        chunk = self.backend._generate_until(ExactPrompt(
            self.backend.tokenizer.decode(ids, skip_special_tokens=False), ids),
            [STOPS[phase]], self.fixture["budgets"][phase], temperature, seed=seed)
        cached = chunk.telemetry["cached_input_tokens"]
        if cached is None or (self.cache == "off" and cached != 0):
            raise ValueError("missing cache telemetry or prefix reuse in the cache-off control")
        return chunk


def score_output(chunk, phase, case, skills):
    result = dict(stop_found=chunk.stop_found, truncated=chunk.truncated)
    if phase == "state":
        state = chunk.text.split(STATE_CLOSE, 1)[0].strip()
        try:
            parse_state(state, skills.state_schemas[case["task_key"]], skills)
            result["state_schema_valid"] = True
        except ValueError:
            result["state_schema_valid"] = False
    elif phase == "action":
        action = chunk.text.split(ACTION_CLOSE, 1)[0].strip()
        result.update(action=action, action_grammar_valid=action_grammar_valid(action, skills),
            action_was_admissible=action in case["admissible_gt"],
            exact_action_close=chunk.text.endswith(ACTION_CLOSE))
    return result


def replay(engine, tokenizer, fixture, skills, *, progress=print):
    records = []
    for profile, temperatures in fixture["profiles"].items():
        for seed in fixture["seeds"]:
            for index, case in enumerate(fixture["cases"]):
                for phase, suffix in case["phase_suffix_token_ids"].items():
                    ids = case["prompt_token_ids"] + suffix
                    request_seed = VLLMBackend._stable_seed(seed, (case["episode"], case["step"]), 0, phase)
                    # Only IDs and generation parameters enter the engine; no oracle labels.
                    chunk = engine.generate(ids, phase, temperatures[phase], request_seed)
                    records.append(dict(profile=profile, seed=seed, case=case["id"], phase=phase,
                        prompt_sha256=json_sha256(ids), logical_input_tokens=len(ids),
                        request_seed=request_seed, temperature=temperatures[phase],
                        generated_token_ids=list(chunk.token_ids), text=chunk.text,
                        telemetry=chunk.telemetry, **score_output(chunk, phase, case, skills)))
                progress(f"replay {profile} seed={seed}: {index+1}/{len(fixture['cases'])}", flush=True)
    return records


class ClosedLoopBackend(BaseBackend):
    def __init__(self, engine, tokenizer, fixture, *, profile, seed, episode):
        self.engine, self.tokenizer, self.fixture = engine, tokenizer, fixture
        self.cfg = GenConfig(seed=seed, enable_thinking=fixture["enable_thinking"],
            rollout_temperature=fixture["profiles"][profile]["state"],
            **{f"max_{p}_tokens":v for p,v in fixture["budgets"].items()})
        self.episode, self.turn_index = episode, 0

    _stable_seed = staticmethod(VLLMBackend._stable_seed)

    def _generate_until(self, prompt, stops, budget, temperature=None, *, seed=None):
        phase = next(p for p,s in STOPS.items() if stops == [s])
        ids = self._prompt_ids(prompt)
        if len(ids) + budget > self.fixture["max_model_len"]:
            raise ValueError("closed-loop prompt exceeds common context limit")
        return self.engine.generate(ids, phase, temperature or 0., seed)

    def generate_turn(self, prompt, skillset, task_key, **kwargs):
        if kwargs.get("constrained") or kwargs.get("use_hmm"):
            raise ValueError("matched comparison supports the unmasked condition only")
        if self.turn_index == 0 and json_sha256(self._prompt_ids(prompt)) != self.episode["initial_prompt_sha256"]:
            raise ValueError("initial game prompt differs from the fixed sample fixture")
        turn = self.generate_turns_training(prompt, skillset, task_key, count=1,
            seed_context=(self.episode["episode"], self.turn_index))[0]
        self.turn_index += 1
        return turn


def replay_metrics(records):
    output = {}
    for profile in sorted({r["profile"] for r in records}):
        output[profile] = {}
        for phase in STOPS:
            subset = [r for r in records if r["profile"] == profile and r["phase"] == phase]
            if not subset:
                continue
            metrics = dict(requests=len(subset))
            for key in ("stop_found", "truncated", "state_schema_valid", "action_grammar_valid", "action_was_admissible", "exact_action_close"):
                values = [r[key] for r in subset if key in r]
                if values:
                    metrics[key] = dict(count=sum(values), total=len(values), rate=sum(values)/len(values))
            output[profile][phase] = metrics
    return output


def compare_runs(runs):
    if set(runs) != set(ARMS):
        raise ValueError("comparison needs hf, vllm_off and vllm_on results")
    reference = runs["hf"]["contract"]
    for arm, run in runs.items():
        if run.get("arm") != arm or not run.get("complete") or run["contract"] != reference:
            raise ValueError(f"{arm} has incomplete or mismatched comparison provenance")
        if (len(run["replay"]) != reference["replay_requests_expected"]
                or len(run["episodes"]) != reference["episodes_expected"]):
            raise ValueError(f"{arm} has missing replay requests or episodes")
    if (runs["vllm_on"]["cache_probe"]["cached_input_tokens"] <= 0
            or runs["vllm_off"]["cache_probe"]["cached_input_tokens"] != 0):
        raise ValueError("cache treatments were not verified")
    def index(records, fields):
        output = {tuple(r[f] for f in fields):r for r in records}
        if len(output) != len(records):
            raise ValueError("duplicate comparison record keys")
        return output
    indexed = {a:index(r["replay"], ("profile", "seed", "case", "phase")) for a,r in runs.items()}
    keys = set(indexed["hf"])
    if not keys or any(set(v) != keys for v in indexed.values()):
        raise ValueError("comparison request sets differ or are empty")
    for key in keys:
        expected = indexed["hf"][key]
        for arm in ARMS[1:]:
            other = indexed[arm][key]
            if any(expected[k] != other[k] for k in ("prompt_sha256", "request_seed", "temperature", "logical_input_tokens")):
                raise ValueError("replayed prompt IDs or sampling requests differ")
    pairs = {}
    for first, second in (("hf", "vllm_off"), ("vllm_off", "vllm_on"), ("hf", "vllm_on")):
        counts, differences = {}, []
        for key in sorted(keys):
            one, two = indexed[first][key], indexed[second][key]
            a, b = one["generated_token_ids"], two["generated_token_ids"]
            bucket = counts.setdefault(key[0], {}).setdefault(key[3], dict(requests=0, token_exact_matches=0))
            bucket["requests"] += 1
            bucket["token_exact_matches"] += a == b
            if a != b:
                prefix = next((i for i,(x,y) in enumerate(zip(a,b)) if x != y), min(len(a),len(b)))
                differences.append(dict(profile=key[0], seed=key[1], case=key[2], phase=key[3],
                    shared_prefix_tokens=prefix, first_text=one["text"], second_text=two["text"]))
        ep = {a:index(runs[a]["episodes"], ("profile", "seed", "game")) for a in (first,second)}
        if set(ep[first]) != set(ep[second]):
            raise ValueError("closed-loop episode sets differ")
        outcomes = {}
        for key in sorted(ep[first]):
            one,two = ep[first][key],ep[second][key]
            if one["initial_prompt_sha256"] != two["initial_prompt_sha256"]:
                raise ValueError("closed-loop initial prompts differ")
            counts_ep = outcomes.setdefault(key[0], Counter())
            counts_ep[f"{int(one['success'])},{int(two['success'])}"] += 1
        pairs[f"{first}_vs_{second}"] = dict(replay_agreement=counts,
            first_divergences=differences, paired_task_outcomes=outcomes)
    return dict(format=FORMAT, contract=reference, comparisons=pairs,
        replay_quality={a:replay_metrics(r["replay"]) for a,r in runs.items()},
        task_success={a:{profile:dict(episodes=len(rr), successes=sum(r["success"] for r in rr))
            for profile in reference["profiles"]
            if (rr := [e for e in run["episodes"] if e["profile"] == profile])}
            for a,run in runs.items()},
        cache_probes={a:r["cache_probe"] for a,r in runs.items()},
        interpretation=["Greedy comparisons isolate backend/cache effects on identical token prompts.",
            "Identical stochastic seeds do not imply identical random draws across HF and vLLM.",
            "Schema validity and action admissibility are not task success.",
            "Closed-loop prompts are identical initially and may diverge after different actions."])
