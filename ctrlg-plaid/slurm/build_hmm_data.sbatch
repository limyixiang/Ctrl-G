#!/bin/bash
#SBATCH -J plaid-lvd-data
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
: "${SAMPLES:?Set SAMPLES to the collection attempts.jsonl}"
python -m ctrlg_plaid build-hmm-data "${TEACHER_ARGS[@]}" \
    --samples "$SAMPLES" --out "${OUTPUT:-results/plaid/hmm_data}" \
    --train-chunks "${TRAIN_CHUNKS:-8}" --lvd-samples "${LVD_SAMPLES:-1024}" \
    --embedding-budget-gib "${EMBEDDING_BUDGET_GIB:-16}"
