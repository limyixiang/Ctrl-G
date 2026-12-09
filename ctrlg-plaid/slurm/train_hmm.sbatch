#!/bin/bash
#SBATCH -J plaid-hmm
#SBATCH -p gpu-long
#SBATCH -t 72:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --gres=gpu:h100-47:1
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

source "${CTRLG_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}/ctrlg-plaid/slurm/common.sh"
# The bounded-memory LVD initializer runs Torch K-means on the CPU. Unlike the
# multi-worker physical evaluator, it should use this job's allocated CPU cores.
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
export MKL_NUM_THREADS=$OMP_NUM_THREADS OPENBLAS_NUM_THREADS=$OMP_NUM_THREADS
: "${DATA_DIR:?Set DATA_DIR to the completed build-hmm-data directory}"
python -m ctrlg_plaid train-hmm --data "$DATA_DIR" \
    --out "${OUTPUT:-results/plaid/hmm_model}" --hidden-states "${HIDDEN_STATES:-4096}" \
    --resume-checkpoint "${RESUME_CHECKPOINT:-0}" --batch-size "${BATCH_SIZE:-32}" \
    --save-per-step "${SAVE_PER_STEP:-8}" --seed "$SEED" \
    --em-schedule "${EM_SCHEDULE:-8,1;4,2;2,4;100,8}"
