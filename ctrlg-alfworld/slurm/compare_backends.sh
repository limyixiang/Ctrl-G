#!/bin/bash
#SBATCH -J alfworld-backend-compare
#SBATCH -p gpu-long
#SBATCH -t 12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:h100-47:1
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err
set -euo pipefail
WORKDIR=${SLURM_SUBMIT_DIR:-$PWD}
cd "$WORKDIR"
export PYTHONPATH="$WORKDIR/ctrlg-alfworld/src:$WORKDIR${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export ALFWORLD_DATA="${ALFWORLD_DATA:-$WORKDIR/alfworld_data}"
export HF_HOME="${HF_HOME:-$WORKDIR/.hf_cache}"
HF_PYTHON=${HF_PYTHON:-$WORKDIR/.venv/bin/python}
VLLM_PYTHON=${VLLM_PYTHON:-$WORKDIR/.venv-alfworld/bin/python}
MODEL=${MODEL:-Qwen/Qwen3.5-9B}
OUTPUT=${OUTPUT:-results/alfworld/backend_comparison_${SLURM_JOB_ID:-local}}
PORT=${PORT:-$((8000 + ${SLURM_JOB_ID:-0} % 1000))}
DTYPE=${DTYPE:-bfloat16}
CONFIG=${CONFIG:-ctrlg-alfworld/configs/config_tw.yaml}
SPLIT=${SPLIT:-train}
RUN_GAMES=${RUN_GAMES:-1}
[[ "$RUN_GAMES" == 0 || "$RUN_GAMES" == 1 ]] || { echo 'RUN_GAMES must be 0 or 1' >&2; exit 2; }
[[ ! -e "$OUTPUT" ]] || { echo "Choose a fresh OUTPUT: $OUTPUT" >&2; exit 2; }
[[ -x "$HF_PYTHON" && -x "$VLLM_PYTHON" ]] || { echo 'Set HF_PYTHON and VLLM_PYTHON to their separate environment interpreters' >&2; exit 2; }
if [[ -n "${FIXTURE:-}" ]]; then
  [[ -f "$FIXTURE" ]] || { echo "Missing FIXTURE: $FIXTURE" >&2; exit 2; }
else
  [[ -f "${SAMPLES:-}" ]] || { echo 'Set SAMPLES to the source samples.jsonl, or FIXTURE to a prepared fixture' >&2; exit 2; }
fi
command -v setsid >/dev/null
"$HF_PYTHON" -c 'from transformers import Qwen3_5ForConditionalGeneration; print("HF Qwen3.5 model class available")'
"$VLLM_PYTHON" -c 'import importlib.metadata; from packaging.version import Version; assert importlib.metadata.version("vllm")=="0.17.1"; assert Version("4.56") <= Version(importlib.metadata.version("transformers")) < Version("5")'
mkdir -p "$OUTPUT" logs
SCRIPT=ctrlg-alfworld/scripts/compare_backends.py
SNAPSHOT_ARGS=()
if [[ -n "${SOURCE_MODEL:-}" ]]; then SNAPSHOT_ARGS=(--source-model "$SOURCE_MODEL"); fi
"$VLLM_PYTHON" "$SCRIPT" snapshot --model "$MODEL" --revision "${MODEL_REVISION:-main}" \
  "${SNAPSHOT_ARGS[@]}" --out "$OUTPUT/model.json"
SNAPSHOT=$("$VLLM_PYTHON" -c 'import json,sys; print(json.load(open(sys.argv[1]))["model"]["snapshot"])' "$OUTPUT/model.json")
if [[ -n "${FIXTURE:-}" ]]; then
  cp -- "$FIXTURE" "$OUTPUT/fixed-prompts.json"
else
  "$VLLM_PYTHON" "$SCRIPT" prepare --samples "$SAMPLES" --tokenizer "$SNAPSHOT" \
    --temperature "${TEMPERATURE:-0.7}" --top-k "${TOP_K:--1}" --top-p "${TOP_P:-1}" \
    --seeds "${SEEDS:-42}" --max-cases "${MAX_CASES:-0}" \
    --max-model-len "${VLLM_MAX_MODEL_LEN:-16384}" \
    --out "$OUTPUT/fixed-prompts.json"
fi
# The frozen fixture owns the context limit, including when supplied externally.
MAX_MODEL_LEN=$("$VLLM_PYTHON" -c 'import json,sys; print(json.load(open(sys.argv[1]))["max_model_len"])' "$OUTPUT/fixed-prompts.json")
SERVER_PID=""
stop_server() {
  if [[ -n "$SERVER_PID" ]]; then
    # Kill only this launcher's process group, including engine/worker children.
    kill -- -"$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
    SERVER_PID=""
    for _ in $(seq 1 30); do
      if ! curl -sf "http://127.0.0.1:$PORT/v1/models" >/dev/null; then return; fi
      sleep 1
    done
    echo 'Server port did not close after shutdown' >&2
    return 1
  fi
}
trap stop_server EXIT
run_arm() {
  local arm=$1 interpreter=$2
  shift 2
  local game_args=()
  if [[ "$RUN_GAMES" == 0 ]]; then game_args=(--skip-games); fi
  "$interpreter" "$SCRIPT" run --fixture "$OUTPUT/fixed-prompts.json" \
    --snapshot-info "$OUTPUT/model.json" --arm "$arm" --dtype "$DTYPE" \
    --config "$CONFIG" --split "$SPLIT" --max-steps "${MAX_STEPS:-50}" \
    "${game_args[@]}" "$@" --out "$OUTPUT/$arm.json"
}
run_arm hf "$HF_PYTHON"
start_server() {
  local cache=$1
  local cache_args=()
  if [[ "$cache" == off ]]; then cache_args=(--disable-prefix-caching); fi
  if curl -sf "http://127.0.0.1:$PORT/v1/models" >/dev/null; then
    echo "Port $PORT is already serving; choose another PORT" >&2
    exit 2
  fi
  setsid "$VLLM_PYTHON" ctrlg-alfworld/scripts/serve_vllm.py --model "$SNAPSHOT" \
    --manifest "$OUTPUT/server_$cache.json" --port "$PORT" --dtype "$DTYPE" \
    --gpu-memory-utilization "${VLLM_GPU_MEMORY_UTILIZATION:-0.70}" \
    --guidance-memory-gib "${CTRLG_GUIDANCE_MEMORY_GIB:-8}" \
    --max-model-len "$MAX_MODEL_LEN" --max-num-seqs 1 "${cache_args[@]}" \
    >"$OUTPUT/server_$cache.log" 2>&1 &
  SERVER_PID=$!
  local seconds=0 timeout=${VLLM_STARTUP_TIMEOUT:-1800}
  until curl -sf "http://127.0.0.1:$PORT/v1/models" >/dev/null; do
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
      echo "vLLM startup failed: $OUTPUT/server_$cache.log" >&2
      exit 1
    fi
    if (( seconds >= timeout )); then
      echo "vLLM startup timed out: $OUTPUT/server_$cache.log" >&2
      exit 1
    fi
    sleep 5
    seconds=$((seconds + 5))
  done
}
for cache in off on; do
  start_server "$cache"
  run_arm "vllm_$cache" "$VLLM_PYTHON" --manifest "$OUTPUT/server_$cache.json" \
    --base-url "http://127.0.0.1:$PORT/v1"
  stop_server
done
"$VLLM_PYTHON" "$SCRIPT" summarize --hf "$OUTPUT/hf.json" \
  --vllm-off "$OUTPUT/vllm_off.json" --vllm-on "$OUTPUT/vllm_on.json" \
  --out "$OUTPUT/comparison.json"
