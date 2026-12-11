#!/bin/bash
# Source after MODEL/OUTPUT and optional SERVER_HMM are selected.
[[ "${BEAM_SIZE:-1}" == "1" ]] || { echo 'vLLM requires BEAM_SIZE=1; use explicit HF reference for beams' >&2; exit 2; }
export PYTHONPATH="$WORKDIR/ctrlg-alfworld/src:$WORKDIR${PYTHONPATH:+:$PYTHONPATH}"
PORT=${PORT:-$((8000 + ${SLURM_JOB_ID:-0} % 1000))}
SERVER_MANIFEST="$OUTPUT/server_${SLURM_JOB_ID:-local}_${SLURM_ARRAY_TASK_ID:-0}.json"
mkdir -p "$OUTPUT"
SERVER_HMM_ARGS=()
if [[ -n "${SERVER_HMM:-}" ]]; then SERVER_HMM_ARGS=(--hmm "$SERVER_HMM"); fi
# Shared with the evaluation client after this script is sourced.
HMM_PROMPT_ARGS=()
if [[ "${ALLOW_HMM_PROMPT_MISMATCH:-0}" == "1" ]]; then
  HMM_PROMPT_ARGS=(--allow-hmm-prompt-mismatch)
fi
cleanup_vllm() {
  [[ -n "${VLLM_PID:-}" ]] || return 0
  kill "$VLLM_PID" 2>/dev/null || true
  wait "$VLLM_PID" 2>/dev/null || true
}
trap cleanup_vllm EXIT
python ctrlg-alfworld/scripts/serve_vllm.py \
  --model "$MODEL" "${SERVER_HMM_ARGS[@]}" \
  "${HMM_PROMPT_ARGS[@]}" \
  --manifest "$SERVER_MANIFEST" --port "$PORT" \
  --gpu-memory-utilization "${VLLM_GPU_MEMORY_UTILIZATION:-0.70}" \
  --guidance-memory-gib "${CTRLG_GUIDANCE_MEMORY_GIB:-8}" \
  --max-model-len "${VLLM_MAX_MODEL_LEN:-16384}" \
  --max-num-seqs "${VLLM_MAX_NUM_SEQS:-8}" \
  >"logs/vllm_${SLURM_JOB_ID:-local}_${SLURM_ARRAY_TASK_ID:-0}.log" 2>&1 &
VLLM_PID=$!
for _ in $(seq 1 120); do
  if curl -sf "http://127.0.0.1:$PORT/v1/models" >/dev/null; then break; fi
  kill -0 "$VLLM_PID"
  sleep 10
done
curl -sf "http://127.0.0.1:$PORT/v1/models" >/dev/null
