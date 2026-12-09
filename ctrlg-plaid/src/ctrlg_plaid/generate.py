"""Three arms share native inputs and an auditable bounded retry loop."""

from __future__ import annotations

from collections import Counter
import csv
from dataclasses import asdict
import json
import math
from pathlib import Path
import time

from .archive import Archive
from .io import read_reference, source_commit, teacher_identity, write_json, file_hash
from .model import load_model, native_parser
from .native import PROMPT, parse_native, reduce_counts
from .skills import load_skills


def trim_tokens(tokens, eos):
    tokens = list(tokens)
    if eos in tokens:
        return tokens[:tokens.index(eos) + 1], True
    return tokens, False


def run(args, collect=False):
    started = time.monotonic()
    import torch
    from transformers import LogitsProcessorList, set_seed
    from pymatgen.core import Structure

    out = Path(args.out).resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"use a fresh output directory: {out}")
    out.mkdir(parents=True, exist_ok=True)
    skills, skills_hash = load_skills(args.skills)
    if collect and args.arm != "native":
        raise ValueError("distillation collection must use the unfiltered native arm")
    if args.num_samples < 1 or args.batch_size < 1 or args.max_new_tokens < 2:
        raise ValueError("sample count, batch size, and token budget must be positive")
    if (not all(math.isfinite(v) for v in (args.temperature, args.top_p, args.hmm_alpha)) or
            args.temperature <= 0 or not 0 < args.top_p <= 1 or args.hmm_alpha <= 0):
        raise ValueError("invalid temperature, top-p, or HMM alpha")
    if args.arm == "hmm" and not args.hmm:
        raise ValueError("--hmm is required for the HMM arm")
    if args.arm != "hmm" and args.hmm:
        raise ValueError("--hmm is only valid with --arm hmm")
    if args.max_attempts is not None and args.max_attempts < args.num_samples:
        raise ValueError("max-attempts cannot be smaller than num-samples")
    if skills.policy == "strict_composition" and not args.reference_csv:
        raise ValueError("strict_composition requires --reference-csv for all arms")
    reference = read_reference(args.reference_csv) if skills.policy == "strict_composition" else Counter()
    archive = Archive(skills, reference)
    parse_cif, parser_hash = native_parser(args.plaid_root)
    set_seed(args.seed)
    model, tokenizer = load_model(args.base_model, args.adapter, args.base_revision,
                                   args.adapter_revision, args.attention, not args.no_quantize)
    teacher = teacher_identity(args, model, tokenizer)
    hmm = compiler = None
    if args.arm != "native":
        from .constraints import ExclusionCompiler
        compiler = ExclusionCompiler(tokenizer)
    if args.arm == "hmm":
        from ctrlg import HMM
        provenance = json.loads((Path(args.hmm).parent / "training_data_metadata.json").read_text())
        if provenance["teacher"] != teacher or provenance["prompt"] != PROMPT:
            raise ValueError("HMM teacher/tokenizer/prompt provenance does not match this generator")
        hmm = HMM.from_pretrained(args.hmm, map_location="cpu").to(model.device)
        if hmm.vocab_size != len(tokenizer) or hmm.eos_token_id != tokenizer.eos_token_id:
            raise ValueError("HMM vocabulary or EOS mismatch")
    manifest = {"schema": "plaid_native_attempts_v1", "mode": "collect" if collect else "generate",
                "status": "running", "arm": args.arm, "teacher": teacher, "prompt": PROMPT,
                "skills": skills.to_dict(), "skills_sha256": skills_hash,
                "plaid_commit": source_commit(args.plaid_root), "parser_sha256": parser_hash,
                "ctrlg_commit": source_commit(Path(__file__).resolve().parents[3]),
                "reference_sha256": file_hash(args.reference_csv) if args.reference_csv and reference else None,
                "hmm": str(Path(args.hmm).resolve()) if args.hmm else None,
                "seed": args.seed, "temperature": args.temperature, "top_p": args.top_p,
                "max_new_tokens": args.max_new_tokens, "batch_size": args.batch_size,
                "hmm_alpha": args.hmm_alpha, "requested": args.num_samples}
    write_json(out / "manifest.json", manifest)
    prompt = tokenizer(PROMPT, return_tensors="pt")
    prompt_ids = prompt["input_ids"][0].tolist()
    attempts = accepted = generated_tokens = 0
    failures, violation_counts = Counter(), Counter()
    compiled_batches = active_batches = active_patterns = dropped_patterns = 0
    guided_processor = guided_hash = None
    hmm_cache_builds = 0
    budget = args.num_samples if collect else (args.max_attempts or args.num_samples * 20)
    with open(out / "attempts.jsonl", "w", encoding="utf-8") as log, \
         open(out / "samples.csv", "w", encoding="utf-8", newline="") as samples:
        writer = csv.DictWriter(samples, fieldnames=["gen_str", "cif", "model_name"])
        writer.writeheader()
        while attempts < budget and (attempts if collect else accepted) < args.num_samples:
            remaining = args.num_samples - (attempts if collect else accepted)
            batch = min(args.batch_size, remaining, budget - attempts)
            inputs = {key: tensor.repeat(batch, 1).to(model.device) for key, tensor in prompt.items()}
            processors = LogitsProcessorList()
            graph = None
            if compiler:
                from .constraints import HardExclusionProcessor
                graph = compiler.compile(archive.patterns(), skills.max_dfa_states)
                compiled_batches += 1
                active_batches += bool(graph["active_patterns"])
                active_patterns += graph["active_patterns"]
                dropped_patterns += graph["requested_patterns"] - graph["active_patterns"]
                if hmm is not None and graph["active_patterns"]:
                    from ctrlg import ConstraintLogitsProcessor, DFAModel
                    cache_gib = args.max_new_tokens * graph["num_states"] * hmm.hidden_states * 4 / 2**30
                    if cache_gib > skills.max_hmm_cache_gib:
                        raise MemoryError(f"estimated HMM cache {cache_gib:.2f} GiB exceeds skills limit; "
                                          "reduce max_dfa_states, token budget, or HMM size")
                    if guided_hash != graph["pattern_sha256"]:
                        guided_processor = None  # Release the old large backward cache first.
                        dfa = DFAModel(graph, len(tokenizer), dense_token_mask=False).to(model.device)
                        guided_processor = ConstraintLogitsProcessor(
                            hmm, dfa, 0, args.max_new_tokens - 1, prompt_ids,
                            suffix_ids=[tokenizer.eos_token_id], alpha=args.hmm_alpha, temperature=1.0)
                        guided_hash = graph["pattern_sha256"]
                        hmm_cache_builds += 1
                    # Reuse suffix/backward messages, clearing only per-batch prefix evidence.
                    guided_processor.A_cache = {(): hmm.gamma.clone()}
                    guided_processor.D_cache = {(): guided_processor.dfa_model.initial_state}
                    processors.append(guided_processor)
                if graph["active_patterns"]:
                    processors.append(HardExclusionProcessor(graph, len(prompt_ids), args.max_new_tokens,
                                                            tokenizer.eos_token_id, tokenizer.all_special_ids))
            with torch.inference_mode():
                outputs = model.generate(**inputs, do_sample=True, max_new_tokens=args.max_new_tokens,
                                         temperature=args.temperature, top_p=args.top_p,
                                         eos_token_id=tokenizer.eos_token_id,
                                         pad_token_id=tokenizer.pad_token_id,
                                         logits_processor=processors)
            for output in outputs:
                tokens, terminated = trim_tokens(output[len(prompt_ids):].tolist(), tokenizer.eos_token_id)
                text = tokenizer.decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                full_text = tokenizer.decode(prompt_ids + tokens, skip_special_tokens=True,
                                             clean_up_tokenization_spaces=False)
                attempts += 1
                generated_tokens += len(tokens)
                reason = violation = None
                descriptor = None
                cif = None
                try:
                    cif = parse_cif(text)
                    structure = Structure.from_str(cif, fmt="cif")
                except Exception as error:
                    reason = "parse_failure"
                    parse_error = f"{type(error).__name__}: {error}"
                else:
                    parse_error = None
                    try:
                        descriptor = parse_native(text)
                        violation = archive.violation(descriptor)
                        actual = reduce_counts({e: int(n) for e, n in structure.composition.get_el_amt_dict().items()})
                        if actual != descriptor.composition:
                            violation = "reconstructed_composition_mismatch"
                    except (ValueError, OverflowError) as error:
                        violation = "unsupported_native_record"
                        parse_error = f"{type(error).__name__}: {error}"
                    if violation:
                        violation_counts[violation] += 1
                    if args.arm != "native" and violation:
                        reason = violation
                keep = cif is not None and reason is None
                if keep:
                    accepted += 1
                    writer.writerow({"gen_str": full_text, "cif": cif, "model_name": "7b"})
                    if descriptor is not None:
                        archive.commit(descriptor)
                elif reason:
                    failures[reason] += 1
                record = {"attempt": attempts, "prompt_token_ids": prompt_ids, "token_ids": tokens,
                          "terminated": terminated, "text": text, "accepted": keep,
                          "rejection_reason": reason, "policy_violation": violation,
                          "parse_error": parse_error, "native": asdict(descriptor) if descriptor else None,
                          "active_patterns": graph["active_patterns"] if graph else 0,
                          "dfa_states": graph["num_states"] if graph else 0}
                log.write(json.dumps(record) + "\n")
            log.flush()
            samples.flush()
            print(f"attempts={attempts} accepted={accepted} tokens={generated_tokens}", flush=True)
            # The one reusable HMM backward cache survives; prefix caches reset next batch.
            del processors, outputs, inputs
        complete = attempts == args.num_samples if collect else accepted == args.num_samples
    manifest.update(status="complete" if complete else "attempt_budget_exhausted",
                    attempts=attempts, accepted=accepted, generated_tokens=generated_tokens,
                    elapsed_seconds=time.monotonic() - started, failures=dict(failures),
                    policy_violations=dict(violation_counts), compiled_batches=compiled_batches,
                    batches_with_active_dfa=active_batches, active_patterns_total=active_patterns,
                    dropped_patterns_total=dropped_patterns, hmm_cache_builds=hmm_cache_builds)
    write_json(out / "manifest.json", manifest)
    if not complete:
        raise RuntimeError("attempt budget exhausted; partial outputs retained and marked incomplete")
    return manifest
