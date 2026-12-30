"""Simulate the two-server Slurm lifecycle without a GPU, scheduler or network."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import pytest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "slurm/experiment_j.sh"
BASH = shutil.which("bash")
pytestmark = pytest.mark.skipif(not BASH, reason="Requires Bash")


@pytest.fixture
def launch(tmp_path):
    slurm = tmp_path / "ctrlg-alfworld/slurm"
    slurm.mkdir(parents=True)
    shutil.copyfile(SCRIPT, slurm / SCRIPT.name)
    checkpoint = tmp_path / "checkpoint with spaces"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text("{}")
    (slurm / "setup_runtime.sh").write_text(r'''
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
CTRLG_RUNTIME_DIR="$WORKDIR/runtime"
mkdir "$CTRLG_RUNTIME_DIR"
printf 'stage\n' >> "$WORKDIR/events"
cleanup_ctrlg_runtime() {
  printf 'runtime-cleanup\n' >> "$WORKDIR/events"
  if [[ "${CTRLG_KEEP_LOCAL_RUNTIME:-0}" != 1 ]]; then rm -rf "$CTRLG_RUNTIME_DIR"; fi
}
trap cleanup_ctrlg_runtime EXIT
''')
    (slurm / "start_vllm.sh").write_text(r'''
[[ -d "$CTRLG_RUNTIME_DIR" ]]
# Reject overlap, including a server left alive by an earlier failed launch.
if [[ -f "$WORKDIR/pids" ]]; then
  while read -r old; do
    if kill -0 "$old" 2>/dev/null; then exit 88; fi
  done < "$WORKDIR/pids"
fi
printf 'start:%s\n' "$ARM" >> "$WORKDIR/events"
printf '%s\n' "$MODEL" "$SERVER_HMM" "$SLURM_JOB_ID" "$SLURM_ARRAY_TASK_ID" > "$OUTPUT/server_env"
SERVER_MANIFEST="$OUTPUT/server_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}.json"
printf '{}\n' > "$SERVER_MANIFEST"
SERVER_LOG_FINAL="logs/vllm_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}.log"
SERVER_LOG="$CTRLG_RUNTIME_DIR/vllm.log"
printf 'server:%s\n' "$ARM" > "$SERVER_LOG"
"$REAL_PYTHON" "$WORKDIR/server.py" "$OUTPUT/server_ready" &
VLLM_PID=$!
while [[ ! -f "$OUTPUT/server_ready" ]]; do sleep 0.01; done
printf '%s\n' "$VLLM_PID" >> "$WORKDIR/pids"
cleanup_vllm() {
  if [[ -n "${VLLM_PID:-}" ]]; then
    kill "$VLLM_PID" 2>/dev/null || true
    wait "$VLLM_PID" 2>/dev/null || true
  fi
  printf 'stop:%s\n' "$ARM" >> "$WORKDIR/events"
  cp "$SERVER_LOG" "$SERVER_LOG_FINAL"
  cleanup_ctrlg_runtime
}
trap cleanup_vllm EXIT
if [[ "${FAIL_TEARDOWN:-}" == "$ARM" ]]; then
  # Conservatively simulate an uninspectable/still-live server group after KILL.
  kill() {
    if [[ "$1" == -0 && "${3:-}" == "-$VLLM_PID" ]]; then return 0; fi
    builtin kill "$@"
  }
  ps() { printf '%s S\n' "$VLLM_PID"; }
fi
if [[ "${FAIL_START:-}" == "$ARM" ]]; then exit 9; fi
''')
    (tmp_path / "server.py").write_text(r'''import os, pathlib, subprocess, sys, time
ready = pathlib.Path(sys.argv[1])
if os.environ.get("SERVER_CHILDREN") == "1":
    for index in range(2):
        marker = ready.with_name(f"child_ready_{index}")
        code = "import pathlib,signal,sys,time; "
        if os.environ.get("STUBBORN_CHILD") == "1":
            code += "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        code += "pathlib.Path(sys.argv[1]).touch(); time.sleep(1000)"
        child = subprocess.Popen([sys.executable, "-c", code, str(marker)],
                                 stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        with open("descendants", "a") as f:
            f.write(f"{child.pid}\n")
        while not marker.exists():
            time.sleep(0.01)
with open("server_groups", "a") as f:
    f.write(f"{os.getpid()} {os.getpgrp()}\n")
ready.touch()
time.sleep(1000)
''')
    bindir = tmp_path / "bin"
    bindir.mkdir()
    python = bindir / "python"
    python.write_text(f"#!{sys.executable}\n" + '''import json, os, pathlib, sys
args = sys.argv[1:]
out = pathlib.Path(args[args.index('--out') + 1])
(out / 'args.json').write_text(json.dumps(args))
(out / 'env.json').write_text(json.dumps(dict(os.environ)))
with open('events', 'a') as f:
    f.write('client:' + args[args.index('--arm') + 1] + '\\n')
if os.environ.get('HOLD_CLIENT') == args[args.index('--arm') + 1]:
    import time
    time.sleep(1000)
sys.exit(7 if os.environ.get('FAIL_CLIENT') == args[args.index('--arm') + 1] else 0)
''')
    python.chmod(0o755)

    def run(replica=0, background=False, **overrides):
        env = dict(PATH=f"{bindir}:{os.environ['PATH']}", REAL_PYTHON=sys.executable, SLURM_SUBMIT_DIR=str(tmp_path),
                   SLURM_JOB_ID=str(5100 + replica), SLURM_ARRAY_JOB_ID="5000",
                   SLURM_ARRAY_TASK_ID=str(replica), HMM_K8=str(checkpoint))
        env.update(overrides)
        if background:
            return subprocess.Popen([BASH, str(slurm / SCRIPT.name)], cwd=tmp_path,
                                    env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        return subprocess.run([BASH, str(slurm / SCRIPT.name)], cwd=tmp_path,
                              env=env, text=True, capture_output=True, timeout=15)
    return run


def replica_dir(tmp_path, replica=0):
    return tmp_path / f"results/alfworld/experiment_j_9b_5000/replica_{replica}"


def assert_reaped(tmp_path):
    for pid in (tmp_path / "pids").read_text().splitlines():
        with pytest.raises(ProcessLookupError):
            os.kill(int(pid), 0)
    assert not (tmp_path / "runtime").exists()


@pytest.mark.parametrize("replica,order", [(0, ["mask_only", "k8"]), (1, ["k8", "mask_only"])])
def test_arm_order_independent_servers_and_fixed_protocol(launch, tmp_path, replica, order):
    hostile = {key: "hostile" for key in (
        "MODEL", "OUTPUT", "PORT", "SERVER_HMM", "CTRLG_HMM_PATH", "ALLOW_SKILLS_MISMATCH",
        "ALLOW_HMM_PROMPT_MISMATCH", "ALLOW_HMM_THINKING_MISMATCH", "STATE_HMM_ALPHA",
        "ACTION_HMM_ALPHA", "MAX_HMM_PREFIX_TOKENS", "EPISODES", "SEED", "THINKING",
        "SKILLS", "EPISODE_SUBSET", "EXPECTED_GAMEFILES", "TEMPERATURE", "TOP_P", "TOP_K",
        "MIN_P", "REPETITION_PENALTY", "SAMPLING_SEED", "HMM_CONTEXT_STEPS", "BEAM_SIZE")}
    result = launch(replica, **hostile)
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "events").read_text().splitlines() == [
        "stage", *(f"{event}:{arm}" for arm in order for event in ("start", "client", "stop")),
        "runtime-cleanup"]
    ports = set()
    for arm in order:
        out = replica_dir(tmp_path, replica) / arm
        args = json.loads((out / "args.json").read_text())
        assert args[:3] == ["-u", "ctrlg-alfworld/scripts/experiment_j.py", "run"]
        opts = dict(zip(args[3::2], args[4::2], strict=True))
        assert set(opts) == {"--arm", "--replica", "--base-url", "--manifest", "--out"} | ({"--hmm"} if arm == "k8" else set())
        assert opts["--arm"] == arm and opts["--replica"] == str(replica)
        assert tmp_path / opts["--out"] == out
        assert tmp_path / opts["--manifest"] == out / f"server_{5100 + replica}_{replica}.json"
        ports.add(opts["--base-url"])
        expected_port = 20000 + 2 * replica + int(arm == "k8")
        assert opts["--base-url"] == f"http://127.0.0.1:{expected_port}/v1"
        server = (out / "server_env").read_text().splitlines()
        assert server == ["Qwen/Qwen3.5-9B", str(tmp_path / "checkpoint with spaces") if arm == "k8" else "", str(5100 + replica), str(replica)]
        assert (out / "server.log").read_text() == f"server:{arm}\n"
        env = json.loads((out / "env.json").read_text())
        for key in hostile.keys() - {"MODEL", "OUTPUT", "PORT", "SERVER_HMM", "BEAM_SIZE"}:
            assert key not in env
        assert env["BEAM_SIZE"] == "1"
        assert env["HF_HUB_OFFLINE"] == env["TRANSFORMERS_OFFLINE"] == "1"
        assert env["CTRLG_GUIDANCE_MEMORY_GIB"] == "22"
        assert env["VLLM_GPU_MEMORY_UTILIZATION"] == "0.45"
    assert len(ports) == 2
    assert_reaped(tmp_path)


@pytest.mark.parametrize("setting,arm,code", [
    ("FAIL_START", "mask_only", 9), ("FAIL_START", "k8", 9),
    ("FAIL_CLIENT", "mask_only", 7), ("FAIL_CLIENT", "k8", 7),
])
def test_failure_stops_server_retains_log_and_stops_replica(launch, tmp_path, setting, arm, code):
    result = launch(**{setting: arm})
    assert result.returncode == code, result.stderr
    events = (tmp_path / "events").read_text().splitlines()
    assert events[-2:] == [f"stop:{arm}", "runtime-cleanup"]
    assert (replica_dir(tmp_path) / arm / "server.log").read_text() == f"server:{arm}\n"
    if arm == "mask_only":
        assert "start:k8" not in events
    assert_reaped(tmp_path)


def test_refuses_missing_checkpoint_before_runtime_or_output(launch, tmp_path):
    result = launch(HMM_K8="missing")
    assert result.returncode == 2
    assert "Missing missing/config.json" in result.stderr
    assert not (tmp_path / "events").exists()
    assert not replica_dir(tmp_path).exists()


def test_refuses_existing_replica_before_launch(launch, tmp_path):
    replica_dir(tmp_path).mkdir(parents=True)
    marker = replica_dir(tmp_path) / "keep"
    marker.write_text("existing data")
    result = launch()
    assert result.returncode != 0
    assert marker.read_text() == "existing data"
    assert not (tmp_path / "events").exists()


def test_rejects_invalid_replica(launch, tmp_path):
    result = launch(2)
    assert result.returncode == 2
    assert not (tmp_path / "events").exists()


def test_slurm_resources_and_usage():
    lines = SCRIPT.read_text().splitlines()
    grid = (ROOT / "slurm/eval_grid.sh").read_text().splitlines()
    for line in ("#SBATCH --array=0-1", "#SBATCH -t 04:00:00", "#SBATCH --gres=gpu:h100-47:1"):
        assert line in lines
    for prefix in ("#SBATCH -p ", "#SBATCH --mem=", "#SBATCH --exclude=", "#SBATCH -o ",
                   "#SBATCH -e ", "#SBATCH --mail-type=", "#SBATCH --mail-user="):
        assert next(line for line in lines if line.startswith(prefix)) == next(line for line in grid if line.startswith(prefix))
    assert "# job=$(sbatch --parsable ctrlg-alfworld/slurm/experiment_j.sh)" in lines
    assert '# python3 ctrlg-alfworld/scripts/experiment_j.py compare --root "$run"' in lines


def test_termination_reaps_active_arm_before_removing_runtime(launch, tmp_path):
    process = launch(background=True, HOLD_CLIENT="mask_only")
    ready = replica_dir(tmp_path) / "mask_only/env.json"
    try:
        deadline = time.monotonic() + 5
        while not ready.exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert ready.exists()
        process.terminate()
        _, stderr = process.communicate(timeout=15)
        assert process.returncode == 143, stderr
        events = (tmp_path / "events").read_text().splitlines()
        assert events == ["stage", "start:mask_only", "client:mask_only", "stop:mask_only", "runtime-cleanup"]
        assert (replica_dir(tmp_path) / "mask_only/server.log").read_text() == "server:mask_only\n"
        assert_reaped(tmp_path)
    finally:
        if process.poll() is None:
            process.kill()
            process.communicate(timeout=5)


def test_offline_runtime_allows_explicit_overrides(launch, tmp_path):
    result = launch(HF_HUB_OFFLINE="0", TRANSFORMERS_OFFLINE="0")
    assert result.returncode == 0, result.stderr
    for arm in ("mask_only", "k8"):
        env = json.loads((replica_dir(tmp_path) / arm / "env.json").read_text())
        assert env["HF_HUB_OFFLINE"] == env["TRANSFORMERS_OFFLINE"] == "0"


@pytest.mark.parametrize("failure", [False, True])
@pytest.mark.parametrize("stubborn", [False, True])
def test_server_process_group_cleans_descendants_even_on_startup_failure(launch, tmp_path, failure, stubborn):
    result = launch(SERVER_CHILDREN="1", STUBBORN_CHILD=str(int(stubborn)),
                    FAIL_START="mask_only" if failure else "")
    assert result.returncode == (9 if failure else 0), result.stderr
    for line in (tmp_path / "server_groups").read_text().splitlines():
        pid, group = map(int, line.split())
        assert pid == group
        assert group != os.getpgrp()
    descendants = (tmp_path / "descendants").read_text().splitlines()
    assert len(descendants) == (2 if failure else 4)
    for pid in descendants:
        try:
            probe = subprocess.run(["ps", "-p", pid, "-o", "stat="], capture_output=True, text=True)
        except PermissionError:
            probe = None
        if probe is None or probe.stderr:
            # The desktop sandbox may prohibit ps; a vanished PID is sufficient.
            with pytest.raises(ProcessLookupError):
                os.kill(int(pid), 0)
        else:
            state = probe.stdout.strip()
            assert not state or state.startswith("Z"), f"worker {pid} survived: {state}"
    assert_reaped(tmp_path)
    events = (tmp_path / "events").read_text()
    if failure:
        assert "start:k8" not in events
    assert (replica_dir(tmp_path) / "mask_only/server.log").read_text() == "server:mask_only\n"


def test_teardown_failure_stops_next_arm_and_retains_runtime(launch, tmp_path):
    result = launch(FAIL_TEARDOWN="mask_only")
    assert result.returncode == 1, result.stderr
    assert "survived teardown" in result.stderr
    assert "start:k8" not in (tmp_path / "events").read_text()
    assert (replica_dir(tmp_path) / "mask_only/teardown_failed").exists()
    assert (tmp_path / "runtime").is_dir()
    for pid in (tmp_path / "pids").read_text().splitlines():
        with pytest.raises(ProcessLookupError):
            os.kill(int(pid), 0)
