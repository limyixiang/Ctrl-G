# Skill2Act with native PLaID

This package adds archive-dependent exclusions to frozen PLaID completion sampling.
It never adds a skills document, state/action blocks, a chat template, or a new
token to the LLM input/output. It uses the published Qwen2.5-7B adapter and the
existing PLaID checkout's `utils.parse_fn_wyckoff` and physical evaluation scripts.

The cluster defaults match the completed baseline described in **Set up PLaID
evaluation on Slurm**: Python 3.12, 4-bit Qwen2.5-7B + `train_dpo`, temperature
1.3, top-p 0.9, batch size 16, 500 new tokens, H100 47 GiB MIG. Evaluation uses
`esen_batched`, one relaxation process, fmax 0.02, the upstream 500-step limit,
`diffcsp_mp20`, and energy above hull <= 0 eV/atom. Keep the existing working
PLaID environment, eSEN weights, MP hull file/patch, and reference data symlink.

## Arms and policies

| Arm | Generation | Acceptance |
|---|---|---|
| `native` | Original plain completion prompt, no controller logits processors | Upstream parse-and-resample; policy violations logged only |
| `mask` | Hard exclusion DFA with token-budget reachability | Complete semantic policy check; resample rejects |
| `hmm` | Same DFA plus Ctrl-G HMM lookahead, followed by the same hard mask | Same complete semantic policy check |

The default `templates/SKILLS.md` permits four candidates per native Wyckoff
sketch: (actual reduced composition, declared space group, multiset of element /
Wyckoff-label pairs). It permits known compositions and multiple polymorphs.
It encourages exploration but does not guarantee structural uniqueness/novelty.
Settings/space-group aliases can produce different sketches for equivalent
structures, and one sketch can contain genuinely different structures.

`templates/SKILLS-strict.md` excludes every training composition and retains
one candidate per new composition. This is an intentionally restrictive ablation:
it excludes novel polymorphs of known compositions. The reference CSV must be
the evaluator's MP-20 **train** split, never val/test or generated evaluation data.

Both constrained arms require exact formula/expanded-orbit count consistency,
the correct expanded `Sites` total (not the number of orbit rows), and agreement
with the reconstructed CIF's reduced composition. Native does not enforce these
extra consistency rules, so their effect is part of the method-vs-native comparison.

## What the DFA guarantees

The controller selects a bounded active archive and compiles forbidden native
text languages, complements the character FSM, and lifts it to tokenizer tokens.
The DFA adds no general syntax constraints. Composition patterns include bounded
cell multiples and element-order variants, anchored at the formula delimiter.
Sketch patterns ignore coordinates/lattice values and enumerate a bounded subset
of orbit orders. All supported spellings/record orders are checked semantically
after parsing, even if outside these proactive compilation bounds.

**This is an explicitly hybrid method.** Hard masking guarantees exclusion from
the active regular language; the complete post-parse check guarantees the policy
for retained constrained candidates. It is not an exhaustive DFA representation
of every structural equivalence class. Different initial structures can relax
to the same crystal. Official structure matching still determines final SUN.

The archive is frozen during a batch. Committing accepted candidates in output
order catches same-batch quota collisions; rejected candidates count as attempts.
Archives reset between independent runs/arms. There is no oracle relaxation or
future-evaluation feedback in the generation policy.

`active_keys`, `max_alias_orders`, and `max_dfa_states` bound compilation. Keys
are dropped from the active DFA when necessary, never from the complete checker.
`max_serialized_atoms: 80` is a compilation coverage bound, not an assertion that
every MP-20 conventional cell has 20 atoms and not an output acceptance filter.
Check `batches_with_active_dfa` and `dropped_patterns_total`: an arm with little
proactive coverage mainly performs rejection sampling. Initially the sketch
archive is empty, so both constrained arms sample normally until a quota saturates.

Ctrl-G's full-length backward cache scales with DFA states x HMM states x token
budget. `max_hmm_cache_gib` limits this cache estimate (not total GPU memory).
The backward cache is reused when the active DFA is unchanged; only per-batch
prefix evidence is reset. `hmm_cache_builds` records actual precomputations.
Start with a small pilot; lower `max_dfa_states` in the shared skill file if
needed, and keep that file identical for mask and HMM comparisons.

## Install in the existing cluster environment

From the Ctrl-G checkout, using the same venv as the successful PLaID baseline:

```bash
source ~/PLaID/.venv/bin/activate   # or ~/venvs/plaid-py312/bin/activate
python -m pip install --no-deps -e . -e ./ctrlg-plaid
python -m pip install 'interegular==0.3.3' 'pyyaml>=6'
python -m pip check
mkdir -p logs
```

The package's minimal install does not replace the existing GPU/materials stack.
The optional `generation` dependencies are for separate environments; do not use
them to upgrade a working benchmark environment. The Slurm jobs also set
PYTHONPATH to these checkouts, so no site-packages writes occur during jobs.

## Collect and distill the matched HMM

Submit from the Ctrl-G root. Override `PLAID_ROOT`, `PLAID_VENV`, `ADAPTER`,
`HF_HOME`, and SBATCH partition/GRES/account flags when necessary. Scripts default
to `gpu-long`, `gpu:h100-47:1`, and offline cached weights. They do not download
models or submit further jobs automatically.

```bash
export PLAID_ROOT="$HOME/PLaID"
export PLAID_VENV="$PLAID_ROOT/.venv"

# First use N=1000 for a pipeline smoke run; collect 50000 for a real learning curve.
N=50000 OUTPUT=results/plaid/raw_v1 sbatch ctrlg-plaid/slurm/collect.sbatch

# After collection COMPLETES:
SAMPLES=results/plaid/raw_v1/attempts.jsonl OUTPUT=results/plaid/data_v1 \
  sbatch ctrlg-plaid/slurm/build_hmm_data.sbatch

# After data/embedding construction COMPLETES:
DATA_DIR=results/plaid/data_v1 OUTPUT=results/plaid/hmm_v1 \
  sbatch ctrlg-plaid/slurm/train_hmm.sbatch
```

Collection saves **N raw attempts**, not N accepted crystals. Invalid outputs
and length-censored prefixes remain training examples. EOS is included only if
the teacher actually generated it. Padding is -2, not invented EOS. The HMM sees
output tokens only; LVD hidden states are extracted from the **adapter-enabled**
teacher under the original prompt, aligned to each target's causal predecessor.
Every collected attempt is used for HMM training, including repeated sketches
and exact duplicate outputs. There is no train/dev split or held-out likelihood
evaluation. LVD draws a seeded subset from the full collection and has an explicit
RAM budget. The EM trainer is the existing `distillation/train_hmm.py`, invoked
with `--no_validation` for PLaID; ALFWorld keeps its existing validation behavior.
Initialization uses the trainer's bounded-memory Torch K-means implementation
and does not require FAISS.

Training uses the fixed EM schedule and selects its final checkpoint, regardless
of intermediate likelihoods. The default `8,1;4,2;2,4;100,8` schedule ends at
`checkpoint-824`. Read `results/plaid/hmm_v1/checkpoint_selection.json` for the
final path and schedule, including any resume offset. The final checkpoint is
saved even when it falls outside the periodic save interval. SUN remains a
separate downstream measurement on independent generation runs.
With validation disabled, training retains only the latest saved checkpoint.
Older train/dev datasets must be rebuilt from their original collection into a
fresh output directory; training requires the all-attempts `plaid_output_hmm_v2`
data format and refuses the earlier split format.
Teacher, tokenizer, prompt, local adapter-file hashes, and data provenance must
match at HMM inference. Preserve adapter paths/revisions between stages.

After a wall-time limit, resume from an existing saved checkpoint, choosing the
remaining EM schedule explicitly. A schedule adds updates to the resume step.

```bash
DATA_DIR=results/plaid/data_v1 OUTPUT=results/plaid/hmm_v1 \
  RESUME_CHECKPOINT=112 EM_SCHEDULE='20,8' \
  sbatch ctrlg-plaid/slurm/train_hmm.sbatch
```

## Run the three arms

```bash
export HMM_CHECKPOINT="$PWD/results/plaid/hmm_v1/checkpoint-REPLACE_WITH_SELECTED_STEP"
N=100 RUN_PREFIX=pilot sbatch ctrlg-plaid/slurm/eval_grid.sbatch

# After verifying the pilot, use N=10000 for the paper-sized set:
N=10000 RUN_PREFIX=sketch sbatch ctrlg-plaid/slurm/eval_grid.sbatch

# Separate experiment with strict composition exclusion:
SKILLS="$PWD/ctrlg-plaid/templates/SKILLS-strict.md" N=10000 RUN_PREFIX=strict \
  sbatch ctrlg-plaid/slurm/eval_grid.sbatch
```

The array creates three independent single-GPU jobs: native, mask, HMM. Use the
same seed, temperature, top-p, batch size, token budget and skill file when
comparing arms. Native results need not be byte-identical to the earlier run:
parsing is sequential and seeded here; upstream used a process pool and had no
sampling seed originally. No promise of deterministic GPU kernels is made.

Each generation run writes `manifest.json`, upstream-compatible `samples.csv`,
and append-only `attempts.jsonl`. All raw token IDs, termination flags, acceptance
decisions, rejection reasons and active DFA sizes are retained. There is a finite
retry budget (default 20 x requested accepted samples). Exhaustion leaves partial
outputs marked incomplete and raises; evaluation refuses incomplete runs. Use a
fresh output directory to restart collection/generation. Only HMM training has a
resume interface in this version; never merge separate small SUN sets into a
single reported rate without rerunning matching across the entire combined set.

Evaluation copies samples to a fresh run name in the PLaID checkout and invokes
its existing eSEN/hull/novelty modules. It preserves the original sample count as
the denominator even when structures are omitted downstream. Outputs under each
arm's `evaluation/` include the package environment, official metrics, and
`summary.json` with SUN per raw attempt and single-GPU workload wall hour. Timing
includes generator loading and excludes one-time HMM training and job startup;
report the HMM training cost separately.
The upstream evaluator may delete its intermediate hull CSV as in the baseline.

For attribution beyond these three arms, a later early-rejection control using
the same archive can separate policy benefits from decoding benefits.

## Local verification

```bash
PYTHONPATH=ctrlg-plaid/src:. python -m unittest discover -s ctrlg-plaid/tests -v
```

Core tests use small fake tokenizers; the optional Torch tests use a tiny HMM and
exhaustive continuation probabilities. No released weights, GPU, VASP, or eSEN
checkpoint is required for unit tests. End-to-end physical evaluation must be
validated with the cluster pilot; it cannot be certified by local unit tests.
