#!/bin/bash
# Run once on the cluster, outside an evaluation allocation. No GPU is needed.
set -euo pipefail
WORKDIR=${SLURM_SUBMIT_DIR:-$PWD}
cd "$WORKDIR"
CTRLG_BUILD_PYTHON=${CTRLG_BUILD_PYTHON:-$WORKDIR/.venv-alfworld/bin/python}
CTRLG_WHEELS_DIR=${1:-out/alfworld-runtime-wheels}
CTRLG_WHEELS_ARCHIVE="${CTRLG_WHEELS_DIR}.tar"
if [[ -e "$CTRLG_WHEELS_DIR" || -e "$CTRLG_WHEELS_ARCHIVE" || -e "${CTRLG_WHEELS_ARCHIVE}.partial" ]]; then
  echo 'Runtime output already exists; select a fresh wheel directory as the first argument.' >&2
  exit 2
fi
mkdir -p "$(dirname "$CTRLG_WHEELS_DIR")"
mkdir "$CTRLG_WHEELS_DIR"
echo "Recording installed dependencies from $CTRLG_BUILD_PYTHON" >&2
"$CTRLG_BUILD_PYTHON" -m pip freeze --all --exclude-editable > "$CTRLG_WHEELS_DIR/requirements-source.txt"
# Preserve direct-source requirements while building, then install the resulting
# wheels by exact name/version offline. Repo editables are supplied by PYTHONPATH.
"$CTRLG_BUILD_PYTHON" -m pip wheel --no-deps --wheel-dir "$CTRLG_WHEELS_DIR" \
  -r "$CTRLG_WHEELS_DIR/requirements-source.txt"
"$CTRLG_BUILD_PYTHON" -m pip list --format=freeze --exclude-editable > "$CTRLG_WHEELS_DIR/requirements.txt"
echo "Creating $CTRLG_WHEELS_ARCHIVE (wheels are already compressed)" >&2
tar -cf "${CTRLG_WHEELS_ARCHIVE}.partial" -C "$CTRLG_WHEELS_DIR" .
mv -n -- "${CTRLG_WHEELS_ARCHIVE}.partial" "$CTRLG_WHEELS_ARCHIVE"
[[ ! -e "${CTRLG_WHEELS_ARCHIVE}.partial" ]] || {
  echo "Archive destination appeared during preparation: $CTRLG_WHEELS_ARCHIVE" >&2
  exit 2
}
printf 'Ready. Add CTRLG_RUNTIME_ARCHIVE=%q to the sbatch command.\n' "$CTRLG_WHEELS_ARCHIVE" >&2
