"""Local-runtime shell integration with real tar, stubbed Python and no network."""
import io
import os
from pathlib import Path
import shutil
import subprocess
import tarfile

import pytest


BASH = shutil.which("bash")
SLURM = Path(__file__).resolve().parents[1] / "slurm"
pytestmark = pytest.mark.skipif(BASH is None, reason="Bash is required")


def run_setup(tmp_path, *, requirements="dependency==1.0\n", archive=True, install_failure=False,
              start=False, extra="", fstype="ext4"):
    shared = tmp_path / ".venv-alfworld" / "bin"
    shared.mkdir(parents=True)
    (shared / "activate").write_bytes(b'export CTRLG_TEST_SHARED=1\n')
    python_stub = tmp_path / "python-stub"
    python_stub.write_bytes(b'''#!/usr/bin/env bash
if [[ "${1:-}" == "-I" ]]; then shift; fi
if [[ "${1:-}" == "-m" && "${2:-}" == "pip" ]]; then
  printf '%s\\n' "$@" > "$RECORD/install_args"
  if [[ "$INSTALL_FAILURE" == "1" ]]; then echo 'wheel install failed' >&2; exit 7; fi
  exit 0
fi
printf '%s\\n' "$@" > "$RECORD/server_args"
echo 'local server diagnostic'
''')
    bootstrap = tmp_path / "bootstrap"
    bootstrap.write_bytes(b'''#!/usr/bin/env bash
set -eu
printf '%s\\n' "$@" > "$RECORD/bootstrap_args"
prefix=${!#}
mkdir -p "$prefix/bin"
cp "$PYTHON_STUB" "$prefix/bin/python"
chmod +x "$prefix/bin/python"
printf 'export VIRTUAL_ENV=%q\\n' "$prefix" > "$prefix/bin/activate"
printf 'export PATH="$VIRTUAL_ENV/bin:$PATH"\\n' >> "$prefix/bin/activate"
''')
    bootstrap.chmod(0o755)
    wheel_archive = tmp_path / "wheels.tar"
    with tarfile.open(wheel_archive, "w") as tar:
        data = requirements.encode()
        item = tarfile.TarInfo("requirements.txt")
        item.size = len(data)
        tar.addfile(item, io.BytesIO(data))
    env = {
        **os.environ, "WORKDIR": tmp_path.as_posix(), "RECORD": tmp_path.as_posix(),
        "SETUP": (SLURM / "setup_runtime.sh").as_posix(),
        "START": (SLURM / "start_vllm.sh").as_posix(),
        "CTRLG_RUNTIME_ARCHIVE": "wheels.tar" if archive else "",
        "CTRLG_LOCAL_ROOT": (tmp_path / "local").as_posix(),
        "CTRLG_BOOTSTRAP_PYTHON": bootstrap.as_posix(), "PYTHON_STUB": python_stub.as_posix(),
        "CTRLG_KEEP_LOCAL_RUNTIME": "0", "INSTALL_FAILURE": str(int(install_failure)),
        "TEST_FSTYPE": fstype,
        "OUTPUT": (tmp_path / "out").as_posix(), "MODEL": "test-model", "PORT": "8042",
        "SLURM_JOB_ID": "42", "SLURM_ARRAY_TASK_ID": "0", "BEAM_SIZE": "1",
        "CTRLG_PROFILE_IMPORTS": "0", "START_SERVER": str(int(start)),
    }
    script = r'''
set -euo pipefail
cd "$WORKDIR"
findmnt() { printf '%s\n' "$TEST_FSTYPE"; }
curl() { return 0; }
source "$SETUP"
printf '%s\n' "${CTRLG_RUNTIME_DIR:-}" > "$RECORD/runtime_dir"
printf '%s\n' "${CTRLG_TEST_SHARED:-0}" > "$RECORD/used_shared"
if [[ "$START_SERVER" == "1" ]]; then
  source "$START"
  wait "$VLLM_PID"
fi
'''
    return subprocess.run([BASH, "-c", script + extra], env=env, capture_output=True, text=True, timeout=15)


def native_path(value):
    # Git Bash reports /d/... for a Windows temporary directory on drive D:.
    if os.name == "nt" and len(value) > 2 and value[0] == "/" and value[2] == "/":
        value = value[1] + ":" + value[2:]
    return Path(value)


def test_shared_environment_remains_default(tmp_path):
    result = run_setup(tmp_path, archive=False)
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "used_shared").read_text().strip() == "1"
    assert not (tmp_path / "bootstrap_args").exists()


def test_local_runtime_uses_offline_wheels_and_saves_server_log_before_cleanup(tmp_path):
    result = run_setup(tmp_path, start=True)
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "used_shared").read_text().strip() == "0"
    bootstrap_args = (tmp_path / "bootstrap_args").read_text().splitlines()
    assert bootstrap_args[:-1] == ["-I", "-S", "-m", "venv", "--copies"]
    install_args = (tmp_path / "install_args").read_text().splitlines()
    assert all(flag in install_args for flag in ("--isolated", "--no-index", "--no-deps", "--only-binary=:all:"))
    assert (tmp_path / "logs/vllm_42_0.log").read_text().strip() == "local server diagnostic"
    assert "saving local server log" in result.stderr
    runtime = native_path((tmp_path / "runtime_dir").read_text().strip())
    assert not runtime.exists()
    assert (tmp_path / "wheels.tar").exists()
    assert (tmp_path / ".venv-alfworld/bin/activate").exists()


@pytest.mark.parametrize("requirements", ["dependency @ https://example.invalid/pkg.whl\n", "--index-url https://example.invalid\n"])
def test_runtime_rejects_network_requirements_and_cleans_only_staging(tmp_path, requirements):
    result = run_setup(tmp_path, requirements=requirements)
    assert result.returncode == 2
    assert "exact name==version pins" in result.stderr
    assert not (tmp_path / "bootstrap_args").exists()
    assert list((tmp_path / "local").iterdir()) == []
    assert (tmp_path / "wheels.tar").exists()


def test_failed_install_keeps_error_in_job_log_and_cleans_staging(tmp_path):
    result = run_setup(tmp_path, install_failure=True)
    assert result.returncode == 2
    assert "wheel install failed" in result.stderr
    assert list((tmp_path / "local").iterdir()) == []


def test_cleanup_refuses_a_directory_without_ownership_marker(tmp_path):
    protected = tmp_path / "ctrlg-runtime-protected"
    protected.mkdir()
    (protected / "keep").write_text("keep")
    extra = r'''
CTRLG_RUNTIME_PARENT="$WORKDIR"
CTRLG_RUNTIME_DIR="$WORKDIR/ctrlg-runtime-protected"
if cleanup_ctrlg_runtime; then exit 9; fi
'''
    result = run_setup(tmp_path, archive=False, extra=extra)
    assert result.returncode == 0, result.stderr
    assert "refusing to remove" in result.stderr
    assert (protected / "keep").read_text() == "keep"


def test_runtime_refuses_an_nfs_destination(tmp_path):
    result = run_setup(tmp_path, fstype="nfs4")
    assert result.returncode == 2
    assert "node-local storage" in result.stderr
    assert not (tmp_path / "bootstrap_args").exists()


def test_preparation_preserves_source_requirements_and_refuses_overwrite(tmp_path):
    python_stub = tmp_path / "prepare-python"
    python_stub.write_bytes(b'''#!/usr/bin/env bash
set -eu
printf '%s\\n' "$@" >> "$RECORD/prepare_args"
case "$3" in
  freeze) echo 'dependency @ file:///original-source.whl' ;;
  wheel)
    while [[ "$1" != "--wheel-dir" ]]; do shift; done
    touch "$2/dependency.whl"
    ;;
  list) echo 'dependency==1.0' ;;
  *) exit 7 ;;
esac
''')
    python_stub.chmod(0o755)
    env = {**os.environ, "RECORD": tmp_path.as_posix(),
           "SLURM_SUBMIT_DIR": tmp_path.as_posix(), "CTRLG_BUILD_PYTHON": python_stub.as_posix()}
    command = [BASH, (SLURM / "prepare_runtime.sh").as_posix(), "out/runtime"]
    result = subprocess.run(command, env=env, cwd=tmp_path, capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stderr
    archive = tmp_path / "out/runtime.tar"
    original_bytes = archive.read_bytes()
    with tarfile.open(archive) as tar:
        assert tar.extractfile("./requirements.txt").read() == b"dependency==1.0\n"
        assert tar.extractfile("./requirements-source.txt").read() == b"dependency @ file:///original-source.whl\n"
        assert "./dependency.whl" in tar.getnames()
    args = (tmp_path / "prepare_args").read_text().splitlines()
    assert "--all" in args and "--exclude-editable" in args and "--no-deps" in args
    again = subprocess.run(command, env=env, cwd=tmp_path, capture_output=True, text=True, timeout=15)
    assert again.returncode == 2
    assert archive.read_bytes() == original_bytes
