"""Local-runtime shell integration with real tar, stubbed Python and no network."""
import io
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile

import pytest


BASH = shutil.which("bash")
SLURM = Path(__file__).resolve().parents[1] / "slurm"
pytestmark = pytest.mark.skipif(BASH is None, reason="Bash is required")


def run_setup(tmp_path, *, requirements="dependency==1.0\n", archive="wheels.tar",
              default_archive=False, install_failure=False, start=False, extra="",
              fstype="ext4", overrides=None):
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
    if default_archive:
        (tmp_path / "out").mkdir()
        wheel_archive.rename(tmp_path / "out/alfworld-runtime-wheels.tar")
    env = {
        **os.environ, "WORKDIR": tmp_path.as_posix(), "RECORD": tmp_path.as_posix(),
        "SETUP": (SLURM / "setup_runtime.sh").as_posix(),
        "START": (SLURM / "start_vllm.sh").as_posix(),
        "CTRLG_LOCAL_ROOT": (tmp_path / "local").as_posix(),
        "CTRLG_BOOTSTRAP_PYTHON": bootstrap.as_posix(), "PYTHON_STUB": python_stub.as_posix(),
        "CTRLG_KEEP_LOCAL_RUNTIME": "0", "INSTALL_FAILURE": str(int(install_failure)),
        "TEST_FSTYPE": fstype,
        "OUTPUT": (tmp_path / "out").as_posix(), "MODEL": "test-model", "PORT": "8042",
        "SLURM_JOB_ID": "42", "SLURM_ARRAY_TASK_ID": "0", "BEAM_SIZE": "1",
        "CTRLG_PROFILE_IMPORTS": "0", "START_SERVER": str(int(start)),
    }
    for key in ("CTRLG_RUNTIME_ARCHIVE", "HF_HOME", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        env.pop(key, None)
    if archive is not None:
        env["CTRLG_RUNTIME_ARCHIVE"] = archive
    env.update(overrides or {})
    script = r'''
set -euo pipefail
cd "$WORKDIR"
findmnt() { printf '%s\n' "$TEST_FSTYPE"; }
curl() { return 0; }
source "$SETUP"
bash -c 'printf "%s\n" "$HF_HUB_OFFLINE" "$TRANSFORMERS_OFFLINE" "$HF_HOME"' > "$RECORD/cache_env"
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


def test_default_archive_and_offline_flags_reach_subprocesses(tmp_path):
    result = run_setup(tmp_path, archive=None, default_archive=True, start=True)
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "install_args").exists()
    assert (tmp_path / "cache_env").read_text().splitlines() == ["1", "1", (tmp_path / ".hf_cache").as_posix()]
    assert (tmp_path / "logs/vllm_42_0.log").read_text().strip() == "local server diagnostic"
    assert (tmp_path / "out/alfworld-runtime-wheels.tar").exists()
    assert list((tmp_path / "local").iterdir()) == []


def test_no_default_archive_uses_shared_environment_offline(tmp_path):
    result = run_setup(tmp_path, archive=None)
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "used_shared").read_text().strip() == "1"
    assert (tmp_path / "cache_env").read_text().splitlines()[:2] == ["1", "1"]
    assert "activating shared" in result.stderr


def test_explicit_empty_archive_and_online_overrides(tmp_path):
    result = run_setup(tmp_path, archive="", default_archive=True, overrides={
        "HF_HOME": "custom-cache", "HF_HUB_OFFLINE": "0", "TRANSFORMERS_OFFLINE": "0",
    })
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "cache_env").read_text().splitlines() == ["0", "0", "custom-cache"]
    assert (tmp_path / "used_shared").read_text().strip() == "1"
    assert not (tmp_path / "bootstrap_args").exists()


def test_missing_custom_archive_does_not_use_default(tmp_path):
    result = run_setup(tmp_path, archive="missing.tar", default_archive=True)
    assert result.returncode == 2
    assert "cannot read wheel archive: missing.tar" in result.stderr
    assert not (tmp_path / "bootstrap_args").exists()


@pytest.mark.parametrize("online", [False, True])
def test_hmm_data_build_uses_hf_venv_even_with_vllm_archive(tmp_path, online):
    (tmp_path / "ctrlg-alfworld").symlink_to(SLURM.parent, target_is_directory=True)
    env = {"PATH": os.environ["PATH"], "CTRLG_RUNTIME_ARCHIVE": "missing-vllm.tar"}
    if online:
        env.update(HF_HOME="custom-cache", HF_HUB_OFFLINE="0", TRANSFORMERS_OFFLINE="0")
    command = [BASH, str(SLURM / "build_hmm_data.sh"), "--run-batch", "9B", "4"]
    missing = subprocess.run(command, cwd=tmp_path, env=env, capture_output=True, text=True, timeout=10)
    assert missing.returncode != 0 and ".venv-hf" in missing.stderr

    hf = tmp_path / ".venv-hf/bin"
    hf.mkdir(parents=True)
    (hf / "activate").write_text('export PATH="$WORKDIR/.venv-hf/bin:$PATH"\n')
    python = hf / "python"
    python.write_text('''#!/usr/bin/env bash
set -eu
printf '%s\\n' "$HF_HOME" "$HF_HUB_OFFLINE" "$TRANSFORMERS_OFFLINE" "$@" > build_args
''')
    python.chmod(0o755)
    subprocess.run(command, cwd=tmp_path, env=env, capture_output=True, text=True, check=True, timeout=10)
    args = (tmp_path / "build_args").read_text().splitlines()
    if online:
        assert args[:3] == ["custom-cache", "0", "0"]
    else:
        assert native_path(args[0]).resolve() == (tmp_path / ".hf_cache").resolve()
        assert args[1:3] == ["1", "1"]
    assert args[3] == "ctrlg-alfworld/scripts/build_hmm_data.py"
    assert args[args.index("--hmm_context_steps") + 1] == "4"
    assert "--save_embeddings" in args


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
    result = run_setup(tmp_path, archive="", extra=extra)
    assert result.returncode == 0, result.stderr
    assert "refusing to remove" in result.stderr
    assert (protected / "keep").read_text() == "keep"


def test_runtime_refuses_an_nfs_destination(tmp_path):
    result = run_setup(tmp_path, fstype="nfs4")
    assert result.returncode == 2
    assert "node-local storage" in result.stderr
    assert not (tmp_path / "bootstrap_args").exists()


@pytest.fixture
def prepare_script(tmp_path):
    # The script discovers the repo from its own location, even outside the repo.
    script = tmp_path / "test repo/ctrlg-alfworld/slurm/prepare_runtime.sh"
    script.parent.mkdir(parents=True)
    shutil.copyfile(SLURM / script.name, script)
    shutil.copyfile(SLURM.parent / "pyproject.toml", script.parents[1] / "pyproject.toml")
    return script


@pytest.mark.parametrize("interpreter", ["missing-python", "directory", "non-executable"])
def test_preparation_checks_python_before_creating_output(tmp_path, prepare_script, interpreter):
    path = tmp_path / interpreter
    if interpreter == "directory":
        path.mkdir()
    elif interpreter == "non-executable":
        path.touch()
    env = {**os.environ, "CTRLG_BUILD_PYTHON": str(path)}
    result = subprocess.run([BASH, str(prepare_script)], env=env, cwd=tmp_path,
                            capture_output=True, text=True, timeout=15)
    assert result.returncode == 2
    assert "Python executable not found" in result.stderr
    assert not (tmp_path / "test repo/out").exists()


VALID_PINS = "vllm==0.17.1\ntransformers==4.57.6\nopenai==2.24.0\n"


def prepare_env(tmp_path, python_stub, pins=VALID_PINS):
    # Run the real compatibility check, stubbing only the network-facing pip workflow.
    python_stub.parent.mkdir(parents=True, exist_ok=True)
    python_stub.write_bytes(b'''#!/usr/bin/env bash
set -eu
if [[ "$1" != "-m" || "$2" != "pip" ]]; then exec "$REAL_PYTHON" "$@"; fi
printf '%s\\n' "$@" >> "$RECORD/prepare_args"
case "$3" in
  freeze) echo 'dependency @ file:///original-source.whl' ;;
  wheel)
    while [[ "$1" != "--wheel-dir" ]]; do shift; done
    touch "$2/dependency.whl"
    ;;
  list) printf '%s' "$PINS" ;;
  *) exit 7 ;;
esac
''')
    python_stub.chmod(0o755)
    return {**os.environ, "RECORD": tmp_path.as_posix(), "SLURM_SUBMIT_DIR": tmp_path.as_posix(),
            "REAL_PYTHON": sys.executable, "PINS": pins, "CTRLG_BUILD_PYTHON": "", "VIRTUAL_ENV": ""}


@pytest.mark.parametrize("source", ["override", "active", "repo", "path"])
def test_preparation_preserves_source_requirements_and_refuses_overwrite(tmp_path, prepare_script, source):
    repo = tmp_path / "test repo"
    python_stub = {"repo": repo / ".venv-alfworld/bin/python",
                   "active": tmp_path / "activated/bin/python"}.get(source, tmp_path / "prepare-python")
    pins = VALID_PINS
    if source == "override":
        pins = "dependency==1.0\n"  # Custom archive for another environment.
    elif source == "path":
        pins = "vllm==0.17.1\ntransformers==4.56.0\nopenai==2.0.0\n"
    env = prepare_env(tmp_path, python_stub, pins)
    if source != "repo":
        env["VIRTUAL_ENV"] = (tmp_path / "activated").as_posix()
    if source == "override":
        env["CTRLG_BUILD_PYTHON"] = python_stub.as_posix()
    elif source == "path":
        env["PATH"] = str(tmp_path) + os.pathsep + env["PATH"]
        env["CTRLG_BUILD_PYTHON"] = python_stub.name
    command = [BASH, prepare_script.as_posix()]
    if source == "override":
        command.append("out/runtime")
    result = subprocess.run(command, env=env, cwd=tmp_path, capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stderr
    assert not (tmp_path / "out").exists()
    if source == "override":
        assert "Add CTRLG_RUNTIME_ARCHIVE=out/runtime.tar" in result.stderr
        archive = repo / "out/runtime.tar"
    else:
        assert "use out/alfworld-runtime-wheels.tar by default" in result.stderr
        archive = repo / "out/alfworld-runtime-wheels.tar"
    original_bytes = archive.read_bytes()
    with tarfile.open(archive) as tar:
        assert tar.extractfile("./requirements.txt").read() == pins.encode()
        assert tar.extractfile("./requirements-source.txt").read() == b"dependency @ file:///original-source.whl\n"
        assert "./dependency.whl" in tar.getnames()
    args = (tmp_path / "prepare_args").read_text().splitlines()
    assert "--all" in args and "--exclude-editable" in args and "--no-deps" in args
    again = subprocess.run(command, env=env, cwd=tmp_path, capture_output=True, text=True, timeout=15)
    assert again.returncode == 2
    assert archive.read_bytes() == original_bytes


@pytest.mark.parametrize("pins, problems", [
    ("transformers==5.16.1\n", ["vllm", "transformers", "openai", "5.16.1", "missing"]),
    (VALID_PINS.replace("0.17.1", "0.17.0"), ["vllm", "0.17.0"]),
    (VALID_PINS.replace("0.17.1", "0.17.1+local"), ["vllm", "0.17.1+local"]),
    (VALID_PINS.replace("4.57.6", "4.55.9"), ["transformers", "4.55.9"]),
    (VALID_PINS.replace("4.57.6", "5.0.0"), ["transformers", "5.0.0"]),
    (VALID_PINS.replace("2.24.0", "2.25.0"), ["openai", "2.25.0"]),
    (VALID_PINS.replace("2.24.0", "1.99.0"), ["openai", "1.99.0"]),
])
def test_default_archive_rejects_incompatible_pins_before_build(tmp_path, prepare_script, pins, problems):
    repo = tmp_path / "test repo"
    env = prepare_env(tmp_path, repo / ".venv-hf/bin/python", pins)
    env["VIRTUAL_ENV"] = (repo / ".venv-hf").as_posix()
    for args in ([], ["./out/alfworld-runtime-wheels"], [str(repo / "out/alfworld-runtime-wheels")]):
        result = subprocess.run([BASH, str(prepare_script), *args], env=env, cwd=tmp_path,
                                capture_output=True, text=True, timeout=15)
        assert result.returncode == 2, result.stderr
        assert all(value in result.stderr for value in problems), result.stderr
        assert ".venv-alfworld" in result.stderr
        assert not (repo / "out").exists()
    calls = (tmp_path / "prepare_args").read_text().splitlines()
    assert "wheel" not in calls and "freeze" not in calls
