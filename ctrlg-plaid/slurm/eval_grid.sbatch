#!/bin/bash
#SBATCH -J plaid-grid
#SBATCH -p gpu-long
#SBATCH -t 24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --gres=gpu:h100-47:1
#SBATCH --array=0-2
#SBATCH -o logs/%x_%A_%a.out
#SBATCH -e logs/%x_%A_%a.err

source "${CTRLG_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}/ctrlg-plaid/slurm/common.sh"
ARMS=(native mask hmm)
ARM=${ARMS[${SLURM_ARRAY_TASK_ID:-0}]}
RUN=${RUN_PREFIX:-skill2act}_${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}_${ARM}
OUTPUT=${OUTPUT_ROOT:-results/plaid}/$RUN
EXTRA=()
if [[ "$ARM" == hmm ]]; then
    : "${HMM_CHECKPOINT:?Set HMM_CHECKPOINT to the selected checkpoint directory}"
    EXTRA+=(--hmm "$HMM_CHECKPOINT" --hmm-alpha "${HMM_ALPHA:-1.0}")
fi
REFERENCE=${REFERENCE:-$PLAID_ROOT/data/mp_20/train.csv}
python -m ctrlg_plaid generate "${TEACHER_ARGS[@]}" \
    --plaid-root "$PLAID_ROOT" --skills "$SKILLS" --reference-csv "$REFERENCE" \
    --arm "$ARM" "${EXTRA[@]}" --num-samples "${N:-10000}" \
    --batch-size "${BATCH_SIZE:-16}" --max-new-tokens "${MAX_NEW_TOKENS:-500}" \
    --temperature "${TEMPERATURE:-1.3}" --top-p "${TOP_P:-0.9}" --out "$OUTPUT"
python -m ctrlg_plaid evaluate --plaid-root "$PLAID_ROOT" \
    --samples "$OUTPUT/samples.csv" --run-name "$RUN" --out "$OUTPUT/evaluation"
