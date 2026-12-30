#!/bin/bash
#SBATCH -J alfworld-experiment-j
#SBATCH -p gpu-long
#SBATCH -t 04:00:00
#SBATCH --array=0-1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --gres=gpu:h100-47:1
#SBATCH --exclude="xgpi17,xgpi18,xgpi15"
#SBATCH -o logs/%x_%A_%a.out
#SBATCH -e logs/%x_%A_%a.err
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=e1121685@u.nus.edu

# Each replica owns one GPU and runs two fresh servers in counterbalanced order.
set -euo pipefail
WORKDIR=${SLURM_SUBMIT_DIR:-$PWD}
cd "$WORKDIR"
ROOT="results/alfworld/experiment_j_9b_${SLURM_ARRAY_JOB_ID:?submit with sbatch}"
case "${SLURM_ARRAY_TASK_ID:?submit with sbatch}" in
  0) ARMS=(mask_only k8) ;;
  1) ARMS=(k8 mask_only) ;;
  *) echo 'Expected array index 0 or 1' >&2; exit 2 ;;
esac
MODEL=Qwen/Qwen3.5-9B
HMM_K8=${HMM_K8:-results/alfworld/hmm_context_model_9b_k8_v1/checkpoint-824}
[[ -r "$HMM_K8/config.json" ]] || { echo "Missing $HMM_K8/config.json" >&2; exit 2; }
# The study protocol is fixed by experiment_j.py; inherited test/transfer flags
# must not relax checkpoint compatibility or alter server guidance behavior.
unset CTRLG_HMM_PATH ALLOW_SKILLS_MISMATCH ALLOW_HMM_PROMPT_MISMATCH ALLOW_HMM_THINKING_MISMATCH
unset EPISODES MAX_STEPS EPISODE_SUBSET EXPECTED_GAMEFILES SEED THINKING SKILLS
unset STATE_HMM_ALPHA ACTION_HMM_ALPHA MAX_HMM_PREFIX_TOKENS HMM_CONTEXT_STEPS MAX_HMM_CONTEXT_TOKENS
unset TEMPERATURE TOP_P TOP_K MIN_P REPETITION_PENALTY SAMPLING_SEED HMM SERVER_HMM
export BEAM_SIZE=1
export TMPDIR=/tmp ALFWORLD_DATA="${ALFWORLD_DATA:-$WORKDIR/alfworld_data}"
export TOKENIZERS_PARALLELISM=false
export CTRLG_GUIDANCE_MEMORY_GIB=${CTRLG_GUIDANCE_MEMORY_GIB:-22}
export VLLM_GPU_MEMORY_UTILIZATION=${VLLM_GPU_MEMORY_UTILIZATION:-0.45}
export CTRLG_LOOKAHEAD_CACHE_SIZE=${CTRLG_LOOKAHEAD_CACHE_SIZE:-4}
REPLICA="$ROOT/replica_$SLURM_ARRAY_TASK_ID"
mkdir -p logs "$ROOT"
# Reserve both arm directories up front. Never append to or overwrite a replica.
mkdir "$REPLICA"
mkdir "$REPLICA/mask_only" "$REPLICA/k8"
source ctrlg-alfworld/slurm/setup_runtime.sh

ARM_PID=""
OUTPUT=""
preserve_server_log() {
  [[ -n "$OUTPUT" && ! -f "$OUTPUT/server.log" ]] || return 0
  local log="logs/vllm_${SLURM_JOB_ID:-local}_${SLURM_ARRAY_TASK_ID}.log"
  if [[ -n "${CTRLG_RUNTIME_DIR:-}" && -f "$CTRLG_RUNTIME_DIR/vllm.log" ]]; then
    log="$CTRLG_RUNTIME_DIR/vllm.log"
  fi
  [[ -f "$log" ]] || return 0
  if ! cp -- "$log" "$OUTPUT/server.log"; then
    export CTRLG_KEEP_LOCAL_RUNTIME=1
    echo "Could not archive $log; retaining local runtime" >&2
    return 1
  fi
}
cleanup_experiment_j() {
  local status=$?
  trap - EXIT INT TERM
  if [[ -n "$ARM_PID" ]]; then
    kill -TERM "$ARM_PID" 2>/dev/null || true
    wait "$ARM_PID" 2>/dev/null || true
  fi
  preserve_server_log || status=1
  if [[ -n "$OUTPUT" && -f "$OUTPUT/teardown_failed" ]]; then
    export CTRLG_KEEP_LOCAL_RUNTIME=1
    status=1
  fi
  cleanup_ctrlg_runtime || status=1
  exit "$status"
}
trap cleanup_experiment_j EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

for ARM in "${ARMS[@]}"; do
  OUTPUT="$REPLICA/$ARM"
  # Separate from the grid's 12000-15999 range and unique per replica/arm.
  ARM_INDEX=0
  if [[ "$ARM" == k8 ]]; then ARM_INDEX=1; fi
  PORT=$((20000 + 4 * (SLURM_ARRAY_JOB_ID % 1000) + 2 * SLURM_ARRAY_TASK_ID + ARM_INDEX))
  (
    # Each background command gets its own process group, separate from Slurm,
    # this arm shell, and the other server. Workers inherit their server's group.
    set -m
    cleanup_ctrlg_runtime() { :; }
    CLIENT_PID=""
    VLLM_PID=""
    group_alive() {
      # Orphaned zombies cannot use the GPU and must be reaped by their new parent.
      local members
      kill -0 -- "-$1" 2>/dev/null || return 1
      members=$(ps -axo pgid=,stat= 2>/dev/null) || return 0
      awk -v group="$1" '$1 == group && $2 !~ /^Z/ {live=1} END {exit !live}' <<< "$members"
    }
    stop_group() {
      local pid=$1 attempt
      [[ -n "$pid" ]] || return 0
      kill -TERM -- "-$pid" 2>/dev/null || true
      for ((attempt=0; attempt<20; attempt++)); do
        group_alive "$pid" || break
        sleep 0.1
      done
      if group_alive "$pid"; then
        kill -KILL -- "-$pid" 2>/dev/null || true
        for ((attempt=0; attempt<20; attempt++)); do
          group_alive "$pid" || break
          sleep 0.1
        done
      fi
      if group_alive "$pid"; then
        echo "Process group $pid survived teardown; stopping replica" >&2
        return 1
      fi
      # The group is dead, so reaping its direct child cannot block.
      wait "$pid" 2>/dev/null || true
    }
    cleanup_arm() {
      local status=$? failed=0
      builtin trap - EXIT INT TERM
      stop_group "$CLIENT_PID" || failed=1
      stop_group "$VLLM_PID" || failed=1
      if (( failed )); then
        touch "$OUTPUT/teardown_failed"
        exit 1
      fi
      VLLM_PID=""
      if declare -F cleanup_vllm >/dev/null; then
        cleanup_vllm || status=1
      fi
      exit "$status"
    }
    builtin trap cleanup_arm EXIT
    builtin trap 'exit 130' INT
    builtin trap 'exit 143' TERM
    # Retain our bounded group cleanup even when startup exits before readiness.
    # start_vllm installs its single-process cleanup with this exact EXIT trap.
    trap() {
      if [[ "$#" == 2 && "$1" == cleanup_vllm && "$2" == EXIT ]]; then return 0; fi
      builtin trap "$@"
    }
    SERVER_HMM=""
    if [[ "$ARM" == k8 ]]; then SERVER_HMM="$HMM_K8"; fi
    source ctrlg-alfworld/slurm/start_vllm.sh
    unset -f trap
    # Archive each launch without changing Slurm IDs. The parent also handles
    # the initial job/task log if startup fails before this assignment.
    SERVER_LOG_FINAL="$OUTPUT/server.log"
    if [[ "$ARM" == k8 ]]; then
      python -u ctrlg-alfworld/scripts/experiment_j.py run --arm "$ARM" --replica "$SLURM_ARRAY_TASK_ID" --base-url "http://127.0.0.1:$PORT/v1" --manifest "$SERVER_MANIFEST" --out "$OUTPUT" --hmm "$HMM_K8" &
    else
      python -u ctrlg-alfworld/scripts/experiment_j.py run --arm "$ARM" --replica "$SLURM_ARRAY_TASK_ID" --base-url "http://127.0.0.1:$PORT/v1" --manifest "$SERVER_MANIFEST" --out "$OUTPUT" &
    fi
    CLIENT_PID=$!
    wait "$CLIENT_PID"
    # Keep the reaped client PGID until cleanup, in case it left descendants.
  ) &
  ARM_PID=$!
  # Preserve errexit inside the arm: do not place its subshell in an if/|| list.
  STATUS=0
  wait "$ARM_PID" || STATUS=$?
  ARM_PID=""
  preserve_server_log
  if (( STATUS != 0 )); then exit "$STATUS"; fi
done

# From the repository root, run mkdir -p logs before submitting.
# Each array task runs both arms; allow the complete array to finish before compare.
# job=$(sbatch --parsable ctrlg-alfworld/slurm/experiment_j.sh)
# job=${job%%;*}
# HMM_K8='results/alfworld/hmm_context_model_9b_k8_v1/checkpoint-824' sbatch ctrlg-alfworld/slurm/experiment_j.sh
# run="results/alfworld/experiment_j_9b_$job"
# python3 ctrlg-alfworld/scripts/experiment_j.py compare --root "$run"
