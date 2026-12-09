#!/bin/bash
# Source after the job's SBATCH directives. Submit from the Ctrl-G checkout.
set -euo pipefail
CTRLG_ROOT=${CTRLG_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}
PLAID_ROOT=${PLAID_ROOT:-$HOME/PLaID}
PLAID_VENV=${PLAID_VENV:-$PLAID_ROOT/.venv}
if [[ ! -f "$PLAID_VENV/bin/activate" && -f "$HOME/venvs/plaid-py312/bin/activate" ]]; then
    PLAID_VENV="$HOME/venvs/plaid-py312"
fi
if [[ ! -f "$PLAID_VENV/bin/activate" || ! -f "$PLAID_ROOT/utils.py" || ! -d "$CTRLG_ROOT/ctrlg-plaid" ]]; then
    echo "Set CTRLG_ROOT, PLAID_ROOT and PLAID_VENV to the existing cluster checkouts/environment" >&2
    exit 2
fi
source "$PLAID_VENV/bin/activate"
cd "$CTRLG_ROOT"
export PYTHONPATH="$CTRLG_ROOT/ctrlg-plaid/src:$CTRLG_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export HF_HOME=${HF_HOME:-${SCRATCH:-$HOME}/plaid-hf-cache}
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export LOKY_MAX_CPU_COUNT=${SLURM_CPUS_PER_TASK:-8}
ADAPTER=${ADAPTER:-$PLAID_ROOT/checkpoints/PLaID/train_dpo}
SKILLS=${SKILLS:-$CTRLG_ROOT/ctrlg-plaid/templates/SKILLS.md}
SEED=${SEED:-42}
TEACHER_ARGS=(--adapter "$ADAPTER" --base-model "${BASE_MODEL:-Qwen/Qwen2.5-7B}" --seed "$SEED")
if [[ -n "${BASE_REVISION:-}" ]]; then TEACHER_ARGS+=(--base-revision "$BASE_REVISION"); fi
if [[ -n "${ADAPTER_REVISION:-}" ]]; then TEACHER_ARGS+=(--adapter-revision "$ADAPTER_REVISION"); fi
if [[ -n "${ATTENTION:-}" ]]; then TEACHER_ARGS+=(--attention "$ATTENTION"); fi
mkdir -p logs
