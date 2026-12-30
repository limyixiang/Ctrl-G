"""Verify first-turn replay and paired diagnostics without a cluster or model."""

import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from ctrlg_alfworld.backends import GenConfig, VLLMBackend
from ctrlg_alfworld.skills import SkillSet
from ctrlg_alfworld.vllm_guidance import WIRE_KEY
from test_backend_integration import CharacterTokenizer, STATE

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/experiment_j.py"
SPEC = importlib.util.spec_from_file_location("experiment_j", SCRIPT)
probe = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(probe)


@pytest.mark.parametrize("prefix", ["", "MIG-"])
def test_hardware_reports_assigned_slice_not_first_in_inventory(monkeypatch, capsys, prefix):
    import torch

    uuid = "def01234-1234-4321-8888-0123456789ab"
    inventory = ("GPU 0: NVIDIA H100 NVL (UUID: GPU-abc)\n"
                 "  MIG 3g.47gb  Device  0: (UUID: MIG-other)\n"
                 f"  MIG 4g.47gb  Device  1: (UUID: MIG-{uuid})\n")
    device = SimpleNamespace(name="NVIDIA H100 NVL", uuid=prefix + uuid, multi_processor_count=64,
                             total_memory=47 * 1024**3, major=9, minor=0)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda index: [device][index])
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setattr(probe.subprocess, "check_output", lambda cmd, **kwargs:
                        inventory if cmd == ["nvidia-smi", "-L"] else "570.0\n")
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), "hardware"])
    probe.main()
    info = json.loads(capsys.readouterr().out)
    assert info["nvidia_smi_L"] == inventory.splitlines()
    assert info["gpu"]["multi_processor_count"] == 64
    assert info["gpu"]["mig_profile"] == "4g.47gb"
    assert info["gpu"]["driver"] == "570.0"
    assert info["gpu"]["visible"] == "0"
    assert probe.mig_profile("other-id", device.name, inventory.splitlines()) is None


@pytest.mark.parametrize("error", [FileNotFoundError(), subprocess.TimeoutExpired("nvidia-smi", 10)])
def test_hardware_handles_unavailable_inventory(monkeypatch, error):
    import torch

    def unavailable(*args, **kwargs):
        raise error

    device = SimpleNamespace(name="NVIDIA H100 NVL MIG 3g.47gb", multi_processor_count=48,
                             total_memory=47 * 1024**3, major=9, minor=0)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda index: device)
    monkeypatch.setattr(probe.subprocess, "check_output", unavailable)
    info = probe.hardware_info()
    assert info["nvidia_smi_L"] == []
    assert info["gpu"]["driver"] is None
    assert info["gpu"]["mig_profile"] == "3g.47gb"
    assert info["gpu"]["multi_processor_count"] == 48


def test_frozen_games_cover_experiment_i_matches_and_misses():
    fixture = probe.load_fixture()
    skills = SkillSet.from_file(ROOT / "templates/SKILLS.md")
    assert fixture["skills_sha256"] == skills.content_sha256
    assert fixture["model"] == "Qwen/Qwen3.5-9B"
    assert [g["episode"] for g in fixture["games"]] == [1, 2, 3, 4, 8, 12, 38, 44, 56, 71, 82, 132]
    assert [g["episode"] for g in fixture["games"]
            if g["mask_only"]["thought_sha256"] == g["k8"]["thought_sha256"]] == [3, 4, 8, 56]


class Tokenizer(CharacterTokenizer):
    def apply_chat_template(self, messages, *, add_generation_prompt, **kwargs):
        return messages[-1]["content"] + ("<think>" if add_generation_prompt else "")

    def decode(self, ids, **kwargs):
        return "".join(map(chr, ids))


@pytest.mark.parametrize("arm", ["mask_only", "k8"])
def test_replay_captures_raw_response_and_applies_only_requested_guidance(arm):
    import httpx
    import openai

    backend = object.__new__(VLLMBackend)
    backend.model, backend.tokenizer, backend.cfg = "m", Tokenizer(), GenConfig()
    backend.vocab_size, backend.device = 128, "cpu"
    backend.hmm_model = object() if arm == "k8" else None
    backend.runtime_info = {"hmm_sha256": "hash"}
    requests = []

    def serve(request):
        body = json.loads(request.content)
        requests.append(body)
        if body["stop"] == ["</think>"]:
            assert "vllm_xargs" not in body
            text = "test</think>extra"
        elif body["stop"] == ["</state>"]:
            text = STATE + "</state>"
        else:
            text = "inventory</action>" + ("" if body["stop"] else "\x00")
        return httpx.Response(200, json=dict(
            id="j", object="text_completion", created=0, model="m",
            choices=[dict(index=0, text=text, token_ids=backend.tokenizer.encode(text),
                          finish_reason="stop")],
            usage=dict(prompt_tokens=len(body["prompt"]), completion_tokens=len(text),
                       total_tokens=len(text) + len(body["prompt"]))))

    skills = SkillSet.from_file(ROOT / "templates/SKILLS.md")
    game = probe.load_fixture()["games"][5]  # put
    with openai.OpenAI(base_url="http://local.test/v1", api_key="EMPTY", max_retries=0,
                       http_client=httpx.Client(transport=httpx.MockTransport(serve))) as client:
        backend.client = client
        rows = list(probe.replay(backend, skills, [game], arm))
    assert [r["trial"] for r in rows] == list(probe.passes(arm))
    assert len(requests) == len(rows) * 3
    for i, row in enumerate(rows):
        thought, state, action = requests[3 * i:3 * i + 3]
        assert row["prompt_token_ids"] == thought["prompt"] == requests[0]["prompt"]
        assert row["thought_token_ids"] == backend.tokenizer.encode("test</think>extra")
        assert row["parsed_thought_sha256"] == probe.sha("test")
        assert row["request"]["temperature"] == 0 and row["request"]["extra_body"]["seed"] == 42
        assert row["action"] == "inventory"
        assert row["telemetry"]["thought"]["cached_input_tokens"] is None
        for phase, request in (("state", state), ("action", action)):
            spec = json.loads(request["vllm_xargs"][WIRE_KEY])
            if arm == "k8" and i < 2:
                assert spec[phase + "_hmm_alpha"] == 0.5
                assert spec["hmm_prefix"]
            else:
                assert "hmm_prefix" not in spec


@pytest.fixture
def grid(tmp_path):
    fixture = probe.load_fixture()
    for replica in (0, 1):
        for arm in probe.ARMS:
            path = tmp_path / f"replica_{replica}" / arm
            path.mkdir(parents=True)
            meta = dict(arm=arm, replica=replica, job=str(replica), array="1000",
                        fixture_sha256=probe.sha(probe.FIXTURE.read_text()), gpu={}, host="test",
                        server=dict(model=fixture["model"],
                                    hmm_sha256=fixture["hmm_sha256"] if arm == "k8" else None),
                        git_revision="rev", source_sha256="source", runtime={}, config={})
            (path / "runtime.json").write_text(json.dumps(meta))
            with (path / "turns.jsonl").open("w") as out:
                for trial in probe.passes(arm):
                    for g in fixture["games"]:
                        record = dict(episode=g["episode"], gamefile=g["gamefile"], trial=trial,
                                      use_hmm=arm == "k8" and trial != "mask_control",
                                      prompt_token_ids=[1, 2], request={"temperature": 0},
                                      thought_token_ids=[3, 4], parsed_thought_sha256=g[arm]["thought_sha256"],
                                      thought_truncated=False, action="look", state_token_ids=[5])
                        if replica == 1 and arm == "k8" and trial == "repeat":
                            if g["episode"] == 1:
                                record["prompt_token_ids"] = [1, 7]
                            if g["episode"] == 2:
                                record["thought_token_ids"].append(9)
                            if g["episode"] == 3:
                                record["request"]["temperature"] = 0.7
                        print(json.dumps(record), file=out)
    return tmp_path


def test_compare_from_login_node_without_ml_packages(grid):
    for arm in probe.ARMS:
        path = grid / "replica_0" / arm / "runtime.json"
        meta = json.loads(path.read_text())
        meta["gpu"] = dict(name="H100", uuid="assigned", multi_processor_count=64, mig_profile="4g.47gb")
        meta["nvidia_smi_L"] = [f"other visible devices at {arm} launch"]
        path.write_text(json.dumps(meta))
    result = subprocess.run([sys.executable, "-IS", str(SCRIPT), "compare", "--root", str(grid)],
                            capture_output=True, text=True, check=True, timeout=10)
    report = json.loads((grid / "summary.json").read_text())
    assert "0/k8 test H100 MIG 4g.47gb SMs 64 UUID assigned" in result.stdout
    assert report["launches"]["0/k8"]["gpu"]["multi_processor_count"] == 64
    assert not any("different jobs, hosts or GPUs" in warning for warning in report["warnings"])
    assert len(report["comparisons"]) == 17
    pair = report["comparisons"]["1/k8/first vs 1/k8/repeat"]
    assert pair["identical_inputs"] == 10
    assert pair["identical_thought_ids_on_identical_inputs"] == 9
    assert pair["details"][0]["first_prompt_difference"] == 1
    assert pair["details"][1]["first_thought_difference"] == 2
    assert pair["details"][2]["same_settings"] is False
    assert report["experiment_i_thought_text_matches"]["0/k8/first"]["mask_only"] == [3, 4, 8, 56]


@pytest.mark.parametrize("defect", ["partial", "duplicate", "wrong_hmm", "guidance"])
def test_compare_rejects_incomplete_or_mixed_runs(grid, defect):
    path = grid / "replica_1/k8"
    rows = (path / "turns.jsonl").read_text().splitlines()
    if defect == "partial":
        rows.pop()
    elif defect == "duplicate":
        rows[0] = rows[1]
    elif defect == "wrong_hmm":
        data = json.loads((path / "runtime.json").read_text())
        data["server"]["hmm_sha256"] = "wrong"
        (path / "runtime.json").write_text(json.dumps(data))
    else:
        rows[0] = json.dumps(dict(json.loads(rows[0]), use_hmm=False))
    (path / "turns.jsonl").write_text("\n".join(rows))
    with pytest.raises(ValueError):
        probe.compare(grid, probe.load_fixture())
