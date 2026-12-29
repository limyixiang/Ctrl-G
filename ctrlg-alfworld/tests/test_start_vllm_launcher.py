"""Exercise readiness and argument forwarding without a model, GPU or network."""
import os
from pathlib import Path
import shutil
import subprocess

import pytest


BASH = shutil.which("bash")
SCRIPT = Path(__file__).resolve().parents[1] / "slurm" / "start_vllm.sh"
pytestmark = pytest.mark.skipif(BASH is None, reason="Bash is required for Slurm launcher tests")


def launch(tmp_path, *, ready=True, profile=False, exit_code=0):
    env = {
        **os.environ,
        "START_SCRIPT": SCRIPT.as_posix(), "WORKDIR": tmp_path.as_posix(),
        "OUTPUT": (tmp_path / "out").as_posix(), "MODEL": "test-model",
        "SLURM_JOB_ID": "42", "SLURM_ARRAY_TASK_ID": "0", "BEAM_SIZE": "1", "PORT": "8042",
        "SERVER_HMM": "test-checkpoint", "ALLOW_HMM_PROMPT_MISMATCH": "1",
        "VLLM_GPU_MEMORY_UTILIZATION": "0.55", "CTRLG_GUIDANCE_MEMORY_GIB": "20",
        "CTRLG_PROFILE_IMPORTS": str(int(profile)),
        "FAKE_READY": str(int(ready)), "FAKE_EXIT": str(exit_code),
    }
    # Functions override every external startup action that could load a model,
    # use the network, or sleep. Waiting for the child prevents write races.
    script = r'''
set -euo pipefail
cd "$WORKDIR"
python() {
  printf '%s\n' "$@" > "$OUTPUT/python_args"
  printf 'fake server diagnostic\n' >&2
  return "$FAKE_EXIT"
}
curl() { [[ "$FAKE_READY" == "1" ]]; }
sleep() { :; }
source "$START_SCRIPT"
wait "$VLLM_PID"
'''
    return subprocess.run([BASH, "-c", script], env=env, capture_output=True, text=True, timeout=15)


@pytest.mark.parametrize("profile", [False, True])
def test_startup_preserves_memory_and_prompt_options_and_reports_ready(tmp_path, profile):
    result = launch(tmp_path, profile=profile)
    assert result.returncode == 0, result.stderr
    args = (tmp_path / "out" / "python_args").read_text().splitlines()
    assert args[:1] == ["-u"]
    assert ("importtime" in args) is profile
    for flag, value in (("--gpu-memory-utilization", "0.55"), ("--guidance-memory-gib", "20"),
                        ("--hmm", "test-checkpoint")):
        assert args[args.index(flag) + 1] == value
    assert "--allow-hmm-prompt-mismatch" in args
    assert "starting Python" in result.stderr
    assert "vLLM API ready" in result.stderr


@pytest.mark.parametrize("exit_code", [0, 7])
def test_server_exit_reports_real_exit_code_and_server_log(tmp_path, exit_code):
    result = launch(tmp_path, ready=False, exit_code=exit_code)
    assert result.returncode == 1
    assert f"server exited before readiness (exit={exit_code})" in result.stderr
    assert "fake server diagnostic" in result.stderr
    assert "No such process" not in result.stderr
