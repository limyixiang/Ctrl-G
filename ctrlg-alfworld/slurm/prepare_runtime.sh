#!/bin/bash
# Run once on the cluster, outside an evaluation allocation. No GPU is needed.
set -euo pipefail

# Find the repository relative to this script, ignoring SLURM_SUBMIT_DIR.
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
WORKDIR="$(cd -- "$SCRIPT_DIR/../.." && pwd -P)"
cd -- "$WORKDIR"

# Prefer an explicit override, then the activated venv, then the repo venv.
if [[ -z "${CTRLG_BUILD_PYTHON:-}" ]]; then
  if [[ -n "${VIRTUAL_ENV:-}" ]]; then
    CTRLG_BUILD_PYTHON="$VIRTUAL_ENV/bin/python"
  else
    CTRLG_BUILD_PYTHON="$WORKDIR/.venv-alfworld/bin/python"
  fi
fi

# Resolve bare names on PATH without dereferencing a virtualenv's Python symlink.
if ! build_python=$(type -P -- "$CTRLG_BUILD_PYTHON") || [[ ! -f "$build_python" || ! -x "$build_python" ]]; then
  printf 'Python executable not found: %s\n' "$CTRLG_BUILD_PYTHON" >&2
  echo 'Activate the intended virtual environment and retry.' >&2
  exit 2
fi
CTRLG_BUILD_PYTHON=$build_python

printf 'Repository: %s\nPython: %s\n' \
  "$WORKDIR" "$CTRLG_BUILD_PYTHON" >&2

default_wheels=out/alfworld-runtime-wheels
CTRLG_WHEELS_DIR=${1:-$default_wheels}
CTRLG_WHEELS_ARCHIVE="${CTRLG_WHEELS_DIR}.tar"
if [[ -e "$CTRLG_WHEELS_DIR" || -e "$CTRLG_WHEELS_ARCHIVE" || -e "${CTRLG_WHEELS_ARCHIVE}.partial" ]]; then
  echo 'Runtime output already exists; select a fresh wheel directory as the first argument.' >&2
  exit 2
fi

# Check the same non-editable package list used for installation, before creating
# output or building wheels. A custom destination can serve a different environment.
pins=$("$CTRLG_BUILD_PYTHON" -m pip list --format=freeze --exclude-editable --disable-pip-version-check)
archive_kind=$("$CTRLG_BUILD_PYTHON" -B -c '
import sys
from pathlib import Path

if Path(sys.argv[1]).resolve() != Path(sys.argv[2]).resolve():
    print("custom")
    sys.exit(0)

try:
    from packaging.requirements import Requirement
    if sys.version_info >= (3, 11):
        import tomllib
    else:
        try:
            import tomli as tomllib
        except ImportError:
            from pip._vendor import tomli as tomllib
except ImportError as exc:
    print(f"Cannot validate the default archive ({exc}). Activate .venv-alfworld.", file=sys.stderr)
    sys.exit(2)

with open("ctrlg-alfworld/pyproject.toml", "rb") as project:
    requirements = tomllib.load(project)["project"]["optional-dependencies"]["vllm"]
versions = {}
for line in sys.stdin:
    name, _, version = line.strip().partition("==")
    versions[name.lower()] = version
errors = []
for spec in requirements:
    requirement = Requirement(spec)
    version = versions.get(requirement.name.lower())
    # serve_vllm.py requires the exact version string, including any build suffix.
    if requirement.name == "vllm":
        compatible = str(requirement.specifier) == f"=={version}"
    else:
        compatible = version is not None and version in requirement.specifier
    if not compatible:
        found = version or "missing"
        errors.append(f"  Expected {spec}, found {found}")
if errors:
    print("Incompatible default runtime archive:", *errors, sep="\n", file=sys.stderr)
    print("Activate .venv-alfworld or set CTRLG_BUILD_PYTHON to its Python executable.", file=sys.stderr)
    sys.exit(2)
print("default")
' "$CTRLG_WHEELS_ARCHIVE" "$default_wheels.tar" <<< "$pins")
if [[ "$archive_kind" != default && "$archive_kind" != custom ]]; then
  echo "Could not validate the archive with $CTRLG_BUILD_PYTHON" >&2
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
printf '%s\n' "$pins" > "$CTRLG_WHEELS_DIR/requirements.txt"
echo "Creating $CTRLG_WHEELS_ARCHIVE (wheels are already compressed)" >&2
tar -cf "${CTRLG_WHEELS_ARCHIVE}.partial" -C "$CTRLG_WHEELS_DIR" .
mv -n -- "${CTRLG_WHEELS_ARCHIVE}.partial" "$CTRLG_WHEELS_ARCHIVE"
[[ ! -e "${CTRLG_WHEELS_ARCHIVE}.partial" ]] || {
  echo "Archive destination appeared during preparation: $CTRLG_WHEELS_ARCHIVE" >&2
  exit 2
}
if [[ "$archive_kind" == default ]]; then
  printf 'Ready. ALFWorld Slurm jobs use %q by default.\n' "$CTRLG_WHEELS_ARCHIVE" >&2
else
  printf 'Ready. Add CTRLG_RUNTIME_ARCHIVE=%q to the sbatch command.\n' "$CTRLG_WHEELS_ARCHIVE" >&2
fi
