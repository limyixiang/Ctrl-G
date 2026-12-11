"""Launcher contract tests; no installed vLLM, Torch, model or GPU is needed."""
import builtins
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import runpy
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "serve_vllm.py"
PROMPT_FORMAT = "canonical_action_observation_v2"
PROCESSOR = "ctrlg_alfworld.vllm_guidance:CtrlGLogitsProcessor"
GIB = 1024**3


@pytest.fixture
def launcher(monkeypatch):
    # The launcher adds its src directory for worker imports. Isolate that change.
    monkeypatch.setattr(sys, "path", sys.path.copy())
    spec = importlib.util.spec_from_file_location("serve_vllm_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def runtime(monkeypatch, tmp_path):
    modules = {}

    def install(name, **attrs):
        parts = name.split(".")
        for index in range(1, len(parts) + 1):
            fullname = ".".join(parts[:index])
            if fullname not in modules:
                module = ModuleType(fullname)
                module.__path__ = []
                modules[fullname] = module
                monkeypatch.setitem(sys.modules, fullname, module)
                if index > 1:
                    setattr(modules[".".join(parts[:index - 1])], parts[index - 1], module)
        modules[name].__dict__.update(attrs)

    class CacheConfig:
        def __init__(self, enable_prefix_caching=True, mamba_cache_mode="none"):
            pass

    class LogitsProcessor:
        def __init__(self, vllm_config, device, is_pin_memory):
            pass

    def sampling_params(extra_args=None):
        pass

    state = SimpleNamespace(modules=modules, version="0.17.1", calls=[], imports=[],
                            manifest=tmp_path / "nested" / "server.json",
                            cuda_initialized=False, result=object())

    def properties(device):
        assert device == 0
        state.cuda_initialized = True
        return SimpleNamespace(total_memory=48 * GIB)

    state.cuda = SimpleNamespace(is_available=Mock(return_value=True),
                                 get_device_properties=Mock(side_effect=properties))
    state.digest = Mock(return_value="checkpoint-hash")
    install("torch", cuda=state.cuda)
    install("vllm", SamplingParams=sampling_params)
    install("vllm.config", CacheConfig=CacheConfig)
    install("vllm.v1.sample.logits_processor.interface", LogitsProcessor=LogitsProcessor,
            BatchUpdate=SimpleNamespace(__dataclass_fields__=dict.fromkeys(("removed", "added", "moved"))))
    install("vllm.entrypoints.openai.completion.protocol",
            CompletionRequest=SimpleNamespace(model_fields={"vllm_xargs": object()}))
    install("ctrlg_alfworld.prompts", PROMPT_FORMAT=PROMPT_FORMAT)
    install("ctrlg_alfworld.provenance", artifact_sha256=state.digest,
            runtime_versions=lambda: {"torch": "mock-torch", "python": "mock-python"})
    install("ctrlg_alfworld.vllm_guidance", VLLM_VERSION="0.17.1")

    def cli_main():
        # Validation and manifest writing must finish before serving begins.
        assert state.cuda_initialized
        assert os.environ["VLLM_WORKER_MULTIPROC_METHOD"] == "spawn"
        state.calls.append(SimpleNamespace(argv=sys.argv.copy(), env=dict(os.environ),
                                          pid=os.getpid(), torch=sys.modules["torch"],
                                          manifest=json.loads(state.manifest.read_text())))
        return state.result

    state.cli_main = Mock(side_effect=cli_main)
    install("vllm.entrypoints.cli.main", main=state.cli_main)
    monkeypatch.setattr(importlib.metadata, "version", lambda name: state.version)
    monkeypatch.setattr(os, "execv", Mock(side_effect=AssertionError("launcher restarted Python")))
    # Exercise overriding unsafe/stale inherited configuration and isolate writes.
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "fork")
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "1")
    monkeypatch.setenv("CTRLG_HMM_PATH", "stale-checkpoint")
    monkeypatch.delenv("CTRLG_GUIDANCE_MEMORY_BYTES", raising=False)
    monkeypatch.setenv("CTRLG_LOOKAHEAD_CACHE_SIZE", "7")

    original_import = builtins.__import__

    def check_import(name, *args, **kwargs):
        if name == "torch" or name.startswith(("vllm", "ctrlg_alfworld")):
            # vLLM can read environment values while importing modules.
            assert os.environ["VLLM_USE_V2_MODEL_RUNNER"] == "0"
            assert os.environ["VLLM_WORKER_MULTIPROC_METHOD"] == "spawn"
            state.imports.append(name)
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", check_import)
    state.argv = [str(SCRIPT), "--model", "model with spaces", "--manifest", str(state.manifest)]
    monkeypatch.setattr(sys, "argv", state.argv)
    return state


@pytest.mark.parametrize("name", ["launcher_import", "__mp_main__"])
def test_import_and_spawn_reimport_do_not_load_heavy_dependencies(monkeypatch, name):
    original_import = builtins.__import__

    def check_import(module, *args, **kwargs):
        assert not module.startswith(("torch", "vllm", "ctrlg_alfworld"))
        return original_import(module, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", check_import)
    before_env, before_path = dict(os.environ), sys.path.copy()
    runpy.run_path(str(SCRIPT), run_name=name)
    assert dict(os.environ) == before_env
    assert sys.path == before_path


def test_help_does_not_load_server_dependencies(launcher, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), "--help"])
    original_import = builtins.__import__

    def check_import(module, *args, **kwargs):
        assert not module.startswith(("torch", "vllm", "ctrlg_alfworld"))
        return original_import(module, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", check_import)
    with pytest.raises(SystemExit) as error:
        launcher.main()
    assert error.value.code == 0
    assert "--guidance-memory-gib" in capsys.readouterr().out


@pytest.mark.parametrize("enabled", [True, False])
def test_cli_dispatch_reuses_interpreter_and_preserves_arguments_and_manifest(launcher, runtime, enabled):
    if not enabled:
        runtime.argv.append("--disable-prefix-caching")
    pid, torch_module = os.getpid(), sys.modules["torch"]
    assert launcher.main() is runtime.result
    runtime.cli_main.assert_called_once_with()
    call, = runtime.calls
    expected_args = ["serve", "model with spaces", "--host", "127.0.0.1", "--port", "8000",
                     "--language-model-only",
                     "--tensor-parallel-size", "1", "--max-num-seqs", "8",
                     "--max-model-len", "16384", "--gpu-memory-utilization", "0.7",
                     "--enable-prefix-caching" if enabled else "--no-enable-prefix-caching",
                     "--mamba-cache-mode", "align" if enabled else "none", "--generation-config", "vllm",
                     "--logits-processors", PROCESSOR, "--enable-prompt-tokens-details", "--no-async-scheduling"]
    assert call.argv == ["vllm.entrypoints.cli.main", *expected_args]
    assert call.pid == pid
    assert call.torch is torch_module
    assert sys.argv is runtime.argv
    assert runtime.imports[0] == "vllm"  # env_override must precede Torch via provenance.
    assert call.env["VLLM_USE_V2_MODEL_RUNNER"] == "0"
    assert call.env["CTRLG_GUIDANCE_MEMORY_BYTES"] == str(8 * GIB)
    assert "CTRLG_HMM_PATH" not in call.env
    assert str(SCRIPT.parents[1] / "src") in sys.path
    assert call.manifest == dict(prompt_format=PROMPT_FORMAT, vllm_version="0.17.1",
        allow_hmm_prompt_mismatch=False,
        runtime={"torch": "mock-torch", "python": "mock-python"}, enable_prefix_caching=enabled,
        language_model_only=True,
        mamba_cache_mode="align" if enabled else "none", gpu_memory_utilization=0.7,
        guidance_memory_bytes=8 * GIB, max_model_len=16384, max_num_seqs=8,
        tensor_parallel_size=1, async_scheduling=False, speculative_decoding=False,
        model="model with spaces", command=[sys.executable, "-m", "vllm.entrypoints.cli.main", *expected_args],
        processor=PROCESSOR, lookahead_cache_size=7)
    runtime.digest.assert_not_called()


def test_startup_marker_is_flushed_before_heavy_import(launcher, runtime, monkeypatch, capsys):
    original_import = builtins.__import__

    def check_import(name, *args, **kwargs):
        if name == "vllm":
            assert "begin import vLLM SamplingParams" in capsys.readouterr().err
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", check_import)
    launcher.main()
    stderr = capsys.readouterr().err
    assert "end import vLLM SamplingParams; duration=" in stderr
    assert "end initialize CUDA and validate memory reserve; duration=" in stderr
    assert "enter vLLM engine startup" in stderr


@pytest.mark.parametrize("metadata_in_parent", [False, True])
def test_custom_options_and_hmm_provenance_reach_server(launcher, runtime, tmp_path, metadata_in_parent):
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    metadata_dir = tmp_path if metadata_in_parent else checkpoint
    (metadata_dir / "training_data_metadata.json").write_text(json.dumps({"prompt_format": PROMPT_FORMAT}))
    (checkpoint / "config.json").write_text(json.dumps(dict(hidden_states=4, vocab_size=32, eos_token_id=2)))
    runtime.argv += ["--hmm", str(checkpoint), "--port", "9012", "--max-model-len", "4096",
                     "--max-num-seqs", "1", "--guidance-memory-gib", "6", "--gpu-memory-utilization", "0.65"]
    launcher.main()
    call, = runtime.calls
    assert call.env["CTRLG_HMM_PATH"] == str(checkpoint.resolve())
    assert call.env["CTRLG_GUIDANCE_MEMORY_BYTES"] == str(6 * GIB)
    runtime.digest.assert_called_once_with(str(checkpoint))
    for flag, value in (("--port", "9012"), ("--max-model-len", "4096"),
                        ("--max-num-seqs", "1"), ("--gpu-memory-utilization", "0.65")):
        assert call.argv[call.argv.index(flag) + 1] == value
    for field, value in dict(hmm_sha256="checkpoint-hash", hmm_vocab_size=32, hmm_eos_token_id=2,
                             hmm_prompt_format=PROMPT_FORMAT,
                             hmm_weight_bytes=592, guidance_memory_bytes=6 * GIB,
                             gpu_memory_utilization=0.65, max_num_seqs=1, max_model_len=4096).items():
        assert call.manifest[field] == value


@pytest.mark.parametrize("metadata_in_parent", [False, True])
def test_prompt_override_preserves_training_format(launcher, runtime, tmp_path, capsys, metadata_in_parent):
    checkpoint = tmp_path / "hmm"
    checkpoint.mkdir()
    metadata_dir = tmp_path if metadata_in_parent else checkpoint
    metadata_path = metadata_dir / "training_data_metadata.json"
    metadata_path.write_text(json.dumps({"prompt_format": "decision_with_persistent_history_no_oracle_v1"}))
    original_bytes = metadata_path.read_bytes()
    (checkpoint / "config.json").write_text(json.dumps(dict(hidden_states=4, vocab_size=32, eos_token_id=2)))
    runtime.argv += ["--hmm", str(checkpoint), "--allow-hmm-prompt-mismatch"]
    launcher.main()
    call, = runtime.calls
    assert call.manifest["prompt_format"] == PROMPT_FORMAT
    assert call.manifest["hmm_prompt_format"] == "decision_with_persistent_history_no_oracle_v1"
    assert call.manifest["allow_hmm_prompt_mismatch"] is True
    assert call.env["CTRLG_HMM_PATH"] == str(checkpoint.resolve())
    assert metadata_path.read_bytes() == original_bytes
    assert "Warning: using HMM training prompt_format=" in capsys.readouterr().err


@pytest.mark.parametrize("missing_metadata", [False, True])
def test_prompt_override_keeps_metadata_and_memory_checks(launcher, runtime, tmp_path, capsys, missing_metadata):
    checkpoint = tmp_path / "hmm"
    checkpoint.mkdir()
    if not missing_metadata:
        (checkpoint / "training_data_metadata.json").write_text(json.dumps({"prompt_format": "old-format"}))
    (checkpoint / "config.json").write_text(json.dumps(dict(hidden_states=100000, vocab_size=32, eos_token_id=2)))
    runtime.argv += ["--hmm", str(checkpoint), "--allow-hmm-prompt-mismatch"]
    with pytest.raises(SystemExit) as error:
        launcher.main()
    assert error.value.code == 2
    message = "training_data_metadata.json" if missing_metadata else "reserve cannot hold HMM weights"
    assert message in capsys.readouterr().err
    runtime.cli_main.assert_not_called()
    assert not runtime.manifest.exists()


def test_cli_failure_propagates_and_restores_launcher_arguments(launcher, runtime):
    runtime.cli_main.side_effect = SystemExit(9)
    with pytest.raises(SystemExit) as error:
        launcher.main()
    assert error.value.code == 9
    assert sys.argv is runtime.argv
    assert runtime.manifest.is_file()


@pytest.mark.parametrize("failure,message", [
    ("version", "Install vllm==0.17.1"),
    ("cache", "hybrid caching API"),
    ("slots", "request-slot API"),
    ("request", "cannot transport worker guidance"),
    ("sampling", "cannot transport worker guidance"),
    ("processor", "logits-processor API"),
    ("cuda", "CUDA is required"),
    ("reserve", "reduce --gpu-memory-utilization"),
    ("allocation", "reduce --gpu-memory-utilization"),
])
def test_validation_failure_prevents_dispatch(launcher, runtime, capsys, failure, message):
    if failure == "version":
        runtime.version = "0.17.0"
    elif failure == "cache":
        runtime.modules["vllm.config"].CacheConfig = lambda: None
    elif failure == "slots":
        runtime.modules["vllm.v1.sample.logits_processor.interface"].BatchUpdate.__dataclass_fields__.pop("moved")
    elif failure == "request":
        runtime.modules["vllm.entrypoints.openai.completion.protocol"].CompletionRequest.model_fields.clear()
    elif failure == "sampling":
        runtime.modules["vllm"].SamplingParams = lambda: None
    elif failure == "processor":
        runtime.modules["vllm.v1.sample.logits_processor.interface"].LogitsProcessor = type("WrongProcessor", (), {})
    elif failure == "cuda":
        runtime.cuda.is_available.return_value = False
    elif failure == "reserve":
        runtime.argv += ["--guidance-memory-gib", "0"]
    elif failure == "allocation":
        runtime.argv += ["--gpu-memory-utilization", "0.9"]
    with pytest.raises(SystemExit) as error:
        launcher.main()
    assert error.value.code == 2
    assert message in capsys.readouterr().err
    runtime.cli_main.assert_not_called()
    assert not runtime.manifest.exists()


@pytest.mark.parametrize("failure,message", [
    ("missing_metadata", "HMM requires matching new-format"),
    ("old_metadata", "HMM requires matching new-format"),
    ("weights", "reserve cannot hold HMM weights plus workspace"),
])
def test_hmm_validation_prevents_dispatch(launcher, runtime, tmp_path, capsys, failure, message):
    checkpoint = tmp_path / "hmm"
    checkpoint.mkdir()
    if failure != "missing_metadata":
        prompt_format = "old-format" if failure == "old_metadata" else PROMPT_FORMAT
        (checkpoint / "training_data_metadata.json").write_text(json.dumps({"prompt_format": prompt_format}))
    (checkpoint / "config.json").write_text(json.dumps(dict(hidden_states=100000, vocab_size=32, eos_token_id=2)))
    runtime.argv += ["--hmm", str(checkpoint)]
    with pytest.raises(SystemExit) as error:
        launcher.main()
    assert error.value.code == 2
    assert message in capsys.readouterr().err
    runtime.cli_main.assert_not_called()
    runtime.digest.assert_not_called()
    assert not runtime.manifest.exists()
