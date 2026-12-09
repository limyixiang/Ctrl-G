# ctrlg-alfworld vLLM migration

The replacement prompt format is `canonical_action_observation_v2`. Recollect
rollouts and retrain the HMM; old or mixed prompt-format samples, resume inputs,
checkpoints, and evaluation traces are rejected. Historical artifacts are never
rewritten by the migration. No legacy prompt switch exists.

`EpisodeHistory` retains a canonical system/skill/task/observation render and
commits only an executed `<action>` message and its actual observation message.
The next decision appends the tokenizer's assistant-generation suffix. Thought,
state, and action requests use exact continuation token IDs on a temporary branch.
Appending a turn checks both text and real tokenizer prefix equality. A template
that rewrites earlier messages fails clearly. Generated thoughts/states stay in
logs. Observations occur once; no changing counters live in the canonical prefix.
An action is prefetched again on the canonical branch when committed, because its
temporary thought/state-dependent KV representation is unsuitable there.

All three evaluation arms default to vLLM. `state_prompt` is unconstrained;
`state_mask` uses the original token DFA and budget reachability; `state_ctrlg`
uses the original `ConstraintLogitsProcessor`, context-conditioned forward pass,
state-to-generic-action lookahead, and policy-action joint guidance. Policy parsing,
compilation, priorities, HMM context JSON, window/truncation rules, censoring and
training target boundaries retain their existing algorithms. No environment
admissible-command list enters a prompt or processor.

The V1 worker adapter owns one request state per live slot. Removal, replacement,
swap, unidirectional movement, preemption/re-addition and concurrent requests are
handled explicitly. Worker-local bounded LRU caches share immutable DFA and HMM
backward tables. Forward caches are private to each request. HMM weights load once
per worker. The processor runs minimum-length EOS masking, then HMM reweighting,
then the hard reachability mask for state; vLLM applies temperature and top-k/top-p
once afterwards. Ctrl-G actions sample their terminal EOS; other actions stop at
`</action>`. The original condition-specific terminal behavior is preserved.

The original HF implementation is available only via explicit `--backend hf`,
using this same prompt format. vLLM rejects beam widths other than 1, non-unit
repetition penalties, nonzero min-p, and unsupported model generation processors
instead of changing their ordering or silently falling back. Model generation
configuration supplies top-k/top-p and EOS IDs; when `generation_config.json`
is absent, HF's own nested model-config precedence supplies them without requiring
the pinned Transformers version to implement the Qwen3.5 model class; per-phase temperature/budgets and
collection retry/execution selection are preserved. Collection retains the old
vLLM auto-server rule (non-default HF generation fields over neutral vLLM
defaults); evaluation retains HF's full generation defaults. This distinction
is explicit in sampling provenance, including the default top-k difference when
a model provides no non-default top-k. A model-imposed collection
`max_new_tokens` cap is rejected rather than silently overriding phase budgets. New serialization can change
model outputs and trajectories; it is not byte-equivalent to the former prompts.

## Setup and execution

Use a separate Linux CUDA environment. The integration pins **vLLM 0.17.1** and
its V1 worker API. This release includes Qwen3.5 and hybrid `align` prefix caching;
the [official cache flags](https://docs.vllm.ai/en/v0.17.1/configuration/engine_args/),
[worker interface](https://docs.vllm.ai/en/v0.17.1/api/vllm/v1/sample/logits_processor/interface/),
and [sampler ordering](https://github.com/vllm-project/vllm/blob/v0.17.1/vllm/v1/sample/sampler.py)
were inspected. Hybrid align caching remains experimental in this release: a flag
alone is not evidence of a cache hit. Do not replace the pin with an unchecked
minimum version. The server extra follows this release's official dependency
limits: Transformers 4.56–4.x, OpenAI SDK 2.x below 2.25, and the vLLM wheel's
Torch 2.10 CUDA stack. Use a separate environment for the HF Qwen3.5 model
reference, which needs a Transformers release with native Qwen3.5 support.

```bash
pip install -e . -e 'ctrlg-alfworld[vllm]'
export PYTHONPATH="$PWD/ctrlg-alfworld/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
MODEL=Qwen/Qwen3.5-9B
HMM=/path/to/new-format/checkpoint-112
python ctrlg-alfworld/scripts/serve_vllm.py --model "$MODEL" --hmm "$HMM" \
  --manifest out/vllm-server.json --gpu-memory-utilization 0.70 \
  --guidance-memory-gib 8
# In another shell, with the same environment:
for CONDITION in state_prompt state_mask state_ctrlg; do
  HMM_ARGS=()
  if [[ "$CONDITION" == state_ctrlg ]]; then HMM_ARGS=(--hmm "$HMM"); fi
  python ctrlg-alfworld/scripts/run_eval.py --backend vllm --model "$MODEL" \
    --condition "$CONDITION" "${HMM_ARGS[@]}" --server_manifest out/vllm-server.json \
    --out out/evaluation
 done
python ctrlg-alfworld/scripts/run_rollouts.py --model "$MODEL" --backend vllm \
  --server_manifest out/vllm-server.json --out out/new-rollouts
```

For a bounded cluster route check, run one two-step episode per arm with a
new-format checkpoint:

```bash
for CONDITION in state_prompt state_mask state_ctrlg; do
  MODEL=Qwen/Qwen3.5-9B HMM=/path/to/new-format/checkpoint-112 \
    sbatch ctrlg-alfworld/slurm/alfworld_eval.sh "$CONDITION" 1 2
done
```

The server launcher validates installed cache/processor/request APIs, uses
`--enable-prefix-caching --mamba-cache-mode align`, disables model-side sampling
defaults in the server, and enables cached-token usage details. It writes versions,
full command/configuration, available effective cache-configuration metric,
checkpoint hash, HMM size, KV utilization and guidance
reserve. Clients check the live version, reject an ignored worker extension with
a capability probe, and require a measured cache hit on a repeated warmup request.
The warmup is outside experiment metrics. A missing cache counter causes startup
verification to fail clearly. Worker requests also bind HMM guidance to the
checkpoint hash. A standalone server without this manifest cannot be advertised
as a supported experiment configuration.

`--gpu-memory-utilization` leaves memory outside vLLM's model/KV budget for HMM
weights and guidance. The launcher checks the reserve; worker construction checks
estimated lookahead/workspace plus retained tables and active requests against
that reserve, evicting idle tables or failing with an actionable error. Increase
`--guidance-memory-gib` and reduce utilization together when needed; lowering
concurrency also reduces active request memory. The default is one GPU / TP=1. Async scheduling and speculative decoding are
explicitly unsupported by this adapter; the launcher disables async scheduling
so live output-token references are current before each worker score.
`CTRLG_LOOKAHEAD_CACHE_SIZE` controls the bounded table cache (default 4).

The Slurm collection, single-evaluation and grid launchers source `start_vllm.sh`.
They start the same pinned worker server in every arm. Configure
`VLLM_GPU_MEMORY_UTILIZATION`, `CTRLG_GUIDANCE_MEMORY_GIB`, `VLLM_MAX_MODEL_LEN`,
and `VLLM_MAX_NUM_SEQS` for the hardware. An existing evaluation condition file
is refused; use a fresh output directory. Collection retains its explicit
`--resume`/`--overwrite` behavior, now with prompt/runtime compatibility checks.

## Telemetry and reproducible cache benchmark

Each generated phase records logical input tokens, server-reported cached tokens,
uncached/prefill tokens, generated tokens and request wall latency. Missing server
values are `null`, never zero. Existing `prompt_tokens` remains the logical
first-phase context length; it is not relabeled as GPU prefill. Generated-token
and latency metrics keep their previous meanings. Phase summaries expose their
availability counts and do not turn incomplete measurements into complete totals.

For the main Slurm environment, run the bounded end-to-end check with:

```bash
MODEL=Qwen/Qwen3.5-9B sbatch ctrlg-alfworld/slurm/benchmark_prefix_cache.sh
```

This prepares the fixture, starts fresh cache-on and cache-off servers, checks
reuse, and writes `comparison.json` plus raw requests, GPU memory and server logs.
The one-hour allocation is bounded and does not submit full evaluation jobs.

For manual operation, prepare one fixed teacher fixture (3 steps, at most 9 requests), then restart the
server separately for each measurement. Only preparation constructs prompts from
sampled continuations. Both measurements replay identical saved token IDs and
fixed executed actions/observations, regardless of their generated outputs.
Measured requests decode one token each by default (`--decode-tokens 1`) to
isolate prefill timing from different completion lengths. These request latency
measurements are distinct from full-turn evaluation latency.
The fixture uses synthetic repeated scene feedback (default 2048 tokens per step)
to cross hybrid checkpoint boundaries within three steps; it measures cache
behavior and is not a task-success evaluation. Reduce `--feedback-tokens` only
when the context limit requires it.

```bash
# Start cache-enabled server as above, then prepare (preparation is not timed):
python ctrlg-alfworld/scripts/benchmark_prefix_cache.py --prepare --model "$MODEL" \
  --manifest out/vllm-server.json --fixture out/cache-fixture.json --out out/unused.json
# Restart serve_vllm.py without --hmm, retaining the same model/configuration.
python ctrlg-alfworld/scripts/benchmark_prefix_cache.py --model "$MODEL" \
  --manifest out/vllm-server.json --fixture out/cache-fixture.json --out out/cache-on.json \
  --require-reuse
# Restart again, adding --disable-prefix-caching to serve_vllm.py.
python ctrlg-alfworld/scripts/benchmark_prefix_cache.py --model "$MODEL" \
  --manifest out/vllm-server.json --fixture out/cache-fixture.json --out out/cache-off.json
```

Compare matching `fixture_sha256` values, per-request cached/prefill tokens,
per-phase latency totals, and `gpu_memory` (nvidia-smi used/total MiB). The enabled
run's `--require-reuse` checks hits beyond both the canonical boundary in later
generation phases and the initial history in subsequent steps. Failure is a
failed integration check: inspect the server log's actual block/checkpoint sizes,
cache capacity, and request records. Align caching rounds down to reusable hybrid
checkpoints, so short appended turns need not produce a new reusable checkpoint
on every step. No percentage savings is an acceptance threshold.

## Validation status

CPU/reference, real-tokenizer, provenance and regression results are recorded in
the migration report below. Full target GPU execution requires a Qwen3.5 model,
new-format HMM checkpoint, and the pinned server environment. Cache hits, latency,
and model/KV/guidance peak memory for that workload must be measured using the
commands above; this implementation does not infer them from token-prefix tests.


## Validation report — 2026-12-09

Work started from clean HEAD `506c8b7fbd2d860d575414f1611e29a303efe73a` on
`codex/alfworld-vllm-migration`, created before edits. No applicable repository
`AGENTS.md` was found. The skill document and existing experiment artifacts were
not rewritten.

The final complete regression run passed **276 tests and 253 subtests** in
216.68 seconds. It used Python 3.12.3, Transformers 4.57.6, OpenAI SDK 2.24.0,
and local Torch 2.13.0+cu130 on an 8 GB RTX 4060. The isolated dependency check
used the server-compatible tokenizer/SDK versions while reusing local Torch;
it did not install or execute the vLLM CUDA wheel or Torch 2.10 server stack.
Python syntax, all Slurm shell syntax, and Git whitespace checks also passed.

Coverage includes canonical multi-step history/reset and retry isolation; Qwen3
and original Qwen3.5 tokenizer IDs in both thinking modes; exact phase
continuations and delimiter spans; all three vLLM routes; hard-mask reachability;
state/action HMM scores against the original reference; shared immutable
lookahead with independent request caches; slot swaps, moves and re-addition;
new/mixed-format dataset, checkpoint, result and resume validation; Slurm port
changes on resume; and existing conditional-HMM training/scoring regressions.
The real SDK was exercised against an in-memory HTTP transport for completion
payloads, safe capability rejection, version routing and cache-usage parsing.
Those simulated cache counters are not GPU measurements. The existing small
GPU lookahead-memory regression also passed after excluding one-time kernel/
BLAS initialization from its cache-allocation measurement.

No full target evaluation or Slurm job was submitted. The local machine had no
vLLM installation, target Qwen3.5 weights, or matching new-format HMM checkpoint.
Only tokenizer assets were fetched for these checks. The main model evaluation
and cache benchmark are intended for the Slurm cluster.

| Target runtime measurement | Result here |
|---|---|
| Real vLLM cached/prefill tokens across phases and environment steps | Unavailable |
| Qwen3.5 cache-on/off request latency | Unavailable |
| Target model/KV/HMM peak GPU memory | Unavailable |
| ALFWorld success/trajectory measurements after migration | Unavailable |

The remaining integration checks are native worker loading and batching under
the pinned vLLM/Torch CUDA stack, actual hybrid checkpoint reuse, numerical
behavior with the trained HMM, and workload memory/latency. Use the bounded
three-arm route smoke and `slurm/benchmark_prefix_cache.sh` above. A cache-on run
that lacks the required measured reuse fails rather than being reported as a
successful optimization. Size the guidance reserve for the actual HMM and DFA
workspace on the allocated GPU; the default reserve is not a measured capacity
recommendation for a 4096-state HMM.

To reproduce CPU/reference validation in the appropriate environment:

```bash
pip install pytest
export PYTHONPATH="$PWD/ctrlg-alfworld/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
# A local path or public tokenizer ID. Only tokenizer assets are needed.
CTRLG_QWEN_TOKENIZER=Qwen/Qwen3.5-9B OMP_NUM_THREADS=1 \
  python -m pytest ctrlg-alfworld/tests -q
```

Local Qwen3 smoke assets are optional; their tests skip when absent. The
Qwen3.5 override ensures that its real token-prefix checks run on the cluster.
