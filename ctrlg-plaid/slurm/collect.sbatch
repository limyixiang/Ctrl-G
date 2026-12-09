#!/bin/bash
#SBATCH -J plaid-collect
#SBATCH -p gpu-long
#SBATCH -t 24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --gres=gpu:h100-47:1
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

source "${CTRLG_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}/ctrlg-plaid/slurm/common.sh"
OUTPUT=${OUTPUT:-results/plaid/collection_${SLURM_JOB_ID}}
python -m ctrlg_plaid collect "${TEACHER_ARGS[@]}" \
    --plaid-root "$PLAID_ROOT" --skills "$SKILLS" --arm native \
    --num-samples "${N:-50000}" --batch-size "${BATCH_SIZE:-16}" \
    --temperature "${TEMPERATURE:-1.3}" --top-p "${TOP_P:-0.9}" \
    --max-new-tokens "${MAX_NEW_TOKENS:-500}" --out "$OUTPUT"
