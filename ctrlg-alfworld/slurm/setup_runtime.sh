#!/bin/bash
# Source from the repository root after WORKDIR is selected.
log_ctrlg_runtime() {
  printf '[ctrlg-runtime %(%Y-%m-%dT%H:%M:%S%z)T] %s\n' -1 "$*" >&2
}

export HF_HOME="${HF_HOME:-$WORKDIR/.hf_cache}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-$HF_HUB_OFFLINE}"

# LVD loads the full model through Transformers. Keep the vLLM wheels out of this job.
if [[ "${1:-}" == --hf ]]; then
  if [[ ! -r "$WORKDIR/.venv-hf/bin/activate" || ! -x "$WORKDIR/.venv-hf/bin/python" ]]; then
    log_ctrlg_runtime "HMM data generation requires a working $WORKDIR/.venv-hf"
    exit 2
  fi
  log_ctrlg_runtime 'activating .venv-hf for HMM data generation'
  source "$WORKDIR/.venv-hf/bin/activate"
  return 0
fi

# An explicit empty value selects the shared venv. Only an absent default
# archive can fall back to that venv, never an explicitly requested path.
if [[ -z "${CTRLG_RUNTIME_ARCHIVE+x}" ]]; then
  CTRLG_RUNTIME_ARCHIVE=out/alfworld-runtime-wheels.tar
  if [[ ! -e "$CTRLG_RUNTIME_ARCHIVE" ]]; then
    log_ctrlg_runtime "default archive missing: $CTRLG_RUNTIME_ARCHIVE"
    CTRLG_RUNTIME_ARCHIVE=""
  fi
fi
export CTRLG_RUNTIME_ARCHIVE

CTRLG_RUNTIME_DIR=""
CTRLG_RUNTIME_PARENT=""
cleanup_ctrlg_runtime() {
  [[ -n "${CTRLG_RUNTIME_DIR:-}" ]] || return 0
  if [[ "${CTRLG_KEEP_LOCAL_RUNTIME:-0}" == "1" ]]; then
    log_ctrlg_runtime "retaining local runtime: $CTRLG_RUNTIME_DIR"
    return 0
  fi
  # Only remove the unique directory created below, never an input environment.
  if [[ "$CTRLG_RUNTIME_DIR" == "$CTRLG_RUNTIME_PARENT"/ctrlg-runtime-* &&
        -d "$CTRLG_RUNTIME_DIR" && -O "$CTRLG_RUNTIME_DIR" && ! -L "$CTRLG_RUNTIME_DIR" &&
        -f "$CTRLG_RUNTIME_DIR/.ctrlg-owned" ]]; then
    log_ctrlg_runtime "removing local runtime: $CTRLG_RUNTIME_DIR"
    rm -rf -- "$CTRLG_RUNTIME_DIR"
  else
    log_ctrlg_runtime "refusing to remove an unrecognized runtime path: $CTRLG_RUNTIME_DIR"
    return 1
  fi
}

if [[ -z "$CTRLG_RUNTIME_ARCHIVE" ]]; then
  log_ctrlg_runtime 'activating shared .venv-alfworld'
  source "$WORKDIR/.venv-alfworld/bin/activate"
  return 0
fi

[[ -r "$CTRLG_RUNTIME_ARCHIVE" ]] || {
  log_ctrlg_runtime "cannot read wheel archive: $CTRLG_RUNTIME_ARCHIVE"
  exit 2
}
CTRLG_RUNTIME_PARENT=${CTRLG_LOCAL_ROOT:-${SLURM_TMPDIR:-/tmp}}
mkdir -p "$CTRLG_RUNTIME_PARENT"
CTRLG_RUNTIME_PARENT=$(cd "$CTRLG_RUNTIME_PARENT" && pwd -P)
if command -v findmnt >/dev/null 2>&1; then
  CTRLG_RUNTIME_FSTYPE=$(findmnt -n -o FSTYPE -T "$CTRLG_RUNTIME_PARENT" || true)
  case "$CTRLG_RUNTIME_FSTYPE" in
    nfs|nfs4|cifs)
      log_ctrlg_runtime "local root is $CTRLG_RUNTIME_FSTYPE; set CTRLG_LOCAL_ROOT to node-local storage"
      exit 2
      ;;
  esac
fi
CTRLG_RUNTIME_DIR=$(mktemp -d "$CTRLG_RUNTIME_PARENT/ctrlg-runtime-${SLURM_JOB_ID:-local}-XXXXXXXX")
touch "$CTRLG_RUNTIME_DIR/.ctrlg-owned"
trap cleanup_ctrlg_runtime EXIT
mkdir -p "$CTRLG_RUNTIME_DIR/wheels"
CTRLG_STAGE_SECONDS=$SECONDS
log_ctrlg_runtime "extracting $CTRLG_RUNTIME_ARCHIVE to $CTRLG_RUNTIME_DIR/wheels"
tar -xf "$CTRLG_RUNTIME_ARCHIVE" -C "$CTRLG_RUNTIME_DIR/wheels"
[[ -s "$CTRLG_RUNTIME_DIR/wheels/requirements.txt" ]] || {
  log_ctrlg_runtime 'archive must contain requirements.txt and the dependency wheels at its root'
  exit 2
}
while IFS= read -r CTRLG_REQUIREMENT || [[ -n "$CTRLG_REQUIREMENT" ]]; do
  CTRLG_REQUIREMENT=${CTRLG_REQUIREMENT%$'\r'}
  [[ -z "$CTRLG_REQUIREMENT" || "$CTRLG_REQUIREMENT" == \#* ]] && continue
  [[ "$CTRLG_REQUIREMENT" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*==[A-Za-z0-9.+!_-]+$ ]] || {
    log_ctrlg_runtime 'requirements.txt must contain exact name==version pins, without URLs or pip options'
    exit 2
  }
done < "$CTRLG_RUNTIME_DIR/wheels/requirements.txt"

# Recreate the venv at its final path; copying an activated venv leaves old paths
# in activation/entrypoint scripts. -S avoids importing the shared site-packages.
CTRLG_BOOTSTRAP_PYTHON=${CTRLG_BOOTSTRAP_PYTHON:-$WORKDIR/.venv-alfworld/bin/python}
log_ctrlg_runtime "creating local environment with $CTRLG_BOOTSTRAP_PYTHON -I -S"
TMPDIR="$CTRLG_RUNTIME_DIR" "$CTRLG_BOOTSTRAP_PYTHON" -I -S -m venv --copies "$CTRLG_RUNTIME_DIR/venv"
log_ctrlg_runtime 'installing pinned packages from local wheels (no network)'
if ! PIP_CONFIG_FILE=/dev/null TMPDIR="$CTRLG_RUNTIME_DIR" "$CTRLG_RUNTIME_DIR/venv/bin/python" -I -m pip --isolated install \
    --disable-pip-version-check --no-index --no-deps --no-cache-dir --quiet \
    --only-binary=:all: --find-links "$CTRLG_RUNTIME_DIR/wheels" \
    -r "$CTRLG_RUNTIME_DIR/wheels/requirements.txt" \
    >"$CTRLG_RUNTIME_DIR/install.log" 2>&1; then
  log_ctrlg_runtime 'local package installation failed; last installer log lines:'
  tail -n 60 "$CTRLG_RUNTIME_DIR/install.log" >&2 || true
  exit 2
fi
source "$CTRLG_RUNTIME_DIR/venv/bin/activate"
log_ctrlg_runtime "local environment ready in $((SECONDS - CTRLG_STAGE_SECONDS))s; VIRTUAL_ENV=$VIRTUAL_ENV"
