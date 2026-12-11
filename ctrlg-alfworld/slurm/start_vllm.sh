#!/bin/bash
# Source after MODEL/OUTPUT and optional SERVER_HMM are selected.
VLLM_START_SECONDS=$SECONDS
log_vllm_startup() {
  printf '[ctrlg-startup %(%Y-%m-%dT%H:%M:%S%z)T job=%s host=%s +%ss] %s\n' \
    -1 "${SLURM_JOB_ID:-local}" "${HOSTNAME:-unknown}" "$((SECONDS - VLLM_START_SECONDS))" "$*" >&2
}
log_vllm_startup 'preparing vLLM launcher'
[[ "${BEAM_SIZE:-1}" == "1" ]] || { echo 'vLLM requires BEAM_SIZE=1; use explicit HF reference for beams' >&2; exit 2; }
export PYTHONPATH="$WORKDIR/ctrlg-alfworld/src:$WORKDIR${PYTHONPATH:+:$PYTHONPATH}"
PORT=${PORT:-$((8000 + ${SLURM_JOB_ID:-0} % 1000))}
SERVER_MANIFEST="$OUTPUT/server_${SLURM_JOB_ID:-local}_${SLURM_ARRAY_TASK_ID:-0}.json"
SERVER_LOG="logs/vllm_${SLURM_JOB_ID:-local}_${SLURM_ARRAY_TASK_ID:-0}.log"
mkdir -p "$OUTPUT" logs
export PYTHONUNBUFFERED=1
SERVER_PYTHON_ARGS=(-u)
if [[ "${CTRLG_PROFILE_IMPORTS:-0}" == "1" ]]; then
  SERVER_PYTHON_ARGS+=(-X importtime)
fi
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
log_vllm_startup "starting Python; import profiling=${CTRLG_PROFILE_IMPORTS:-0}; server log=$SERVER_LOG"
python "${SERVER_PYTHON_ARGS[@]}" ctrlg-alfworld/scripts/serve_vllm.py \
  --model "$MODEL" "${SERVER_HMM_ARGS[@]}" \
  "${HMM_PROMPT_ARGS[@]}" \
  --manifest "$SERVER_MANIFEST" --port "$PORT" \
  --gpu-memory-utilization "${VLLM_GPU_MEMORY_UTILIZATION:-0.70}" \
  --guidance-memory-gib "${CTRLG_GUIDANCE_MEMORY_GIB:-8}" \
  --max-model-len "${VLLM_MAX_MODEL_LEN:-16384}" \
  --max-num-seqs "${VLLM_MAX_NUM_SEQS:-8}" \
  >"$SERVER_LOG" 2>&1 &
VLLM_PID=$!
VLLM_NEXT_STATUS=$SECONDS
until curl --connect-timeout 2 --max-time 5 -sf "http://127.0.0.1:$PORT/v1/models" >/dev/null; do
  if ! kill -0 "$VLLM_PID" 2>/dev/null; then
    if wait "$VLLM_PID"; then VLLM_EXIT_CODE=0; else VLLM_EXIT_CODE=$?; fi
    log_vllm_startup "server exited before readiness (exit=$VLLM_EXIT_CODE); last server log lines:"
    tail -n 60 "$SERVER_LOG" >&2 || true
    exit 1
  fi
  if (( SECONDS - VLLM_START_SECONDS >= 1200 )); then
    log_vllm_startup "server readiness timed out after 1200s; last server log lines:"
    tail -n 60 "$SERVER_LOG" >&2 || true
    exit 1
  fi
  if (( SECONDS >= VLLM_NEXT_STATUS )); then
    log_vllm_startup "waiting for readiness; Python pid=$VLLM_PID; log=$SERVER_LOG"
    # The wait channel helps identify filesystem waits before CUDA is initialized.
    ps -p "$VLLM_PID" -o pid=,stat=,etime=,pcpu=,rss=,wchan:24= >&2 || true
    VLLM_NEXT_STATUS=$((SECONDS + 30))
  fi
  sleep 10
done
log_vllm_startup "vLLM API ready on port $PORT; manifest=$SERVER_MANIFEST"
