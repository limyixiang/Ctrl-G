"""Start the pinned completion server and write its reproducibility manifest."""
import argparse
from contextlib import contextmanager
import importlib.metadata
import inspect
import json
import os
from pathlib import Path
import sys
import time


class StartupTimer:
    """Flush stage boundaries before work that can stall on a cluster filesystem."""

    def __init__(self):
        self.started = time.perf_counter()

    def log(self, message):
        timestamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        elapsed = time.perf_counter() - self.started
        print(f"[ctrlg-startup {timestamp} pid={os.getpid()} +{elapsed:.3f}s] {message}",
              file=sys.stderr, flush=True)

    @contextmanager
    def stage(self, name):
        started = time.perf_counter()
        self.log(f"begin {name}")
        try:
            yield
        except BaseException:
            self.log(f"failed {name} after {time.perf_counter() - started:.3f}s")
            raise
        else:
            self.log(f"end {name}; duration={time.perf_counter() - started:.3f}s")


def main():
    startup = StartupTimer()
    startup.log(f"Python launcher entered; executable={sys.executable}")
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--hmm")
    parser.add_argument("--allow-hmm-prompt-mismatch", action="store_true",
                        help="Allow a frozen HMM collected with a different LLM prompt format; keep its original provenance")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--guidance-memory-gib", type=float, default=8)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.70)
    parser.add_argument("--max-model-len", type=int, default=16384)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--max-num-seqs", type=int, default=8)
    parser.add_argument("--disable-prefix-caching", action="store_true",
                        help="Benchmark control only; production clients reject this manifest")
    args = parser.parse_args()
    startup.log(f"model={args.model}; HF_HOME={os.environ.get('HF_HOME', '(default)')}; "
                f"HF_HUB_OFFLINE={os.environ.get('HF_HUB_OFFLINE', '0')}; "
                f"VLLM_CACHE_ROOT={os.environ.get('VLLM_CACHE_ROOT', '(default)')}")
    # Set these before importing vLLM or modules that import it transitively.
    # CUDA validation below initializes CUDA in this process, so workers must
    # spawn rather than fork it (also the pinned vLLM CLI's default).
    os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "0"
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    # Import vLLM first so its env_override runs before provenance imports Torch.
    # Keep heavy imports inside main: multiprocessing spawn reimports this script.
    with startup.stage("import vLLM SamplingParams"):
        from vllm import SamplingParams
    with startup.stage("import Ctrl-G and provenance"):
        from ctrlg_alfworld.prompts import PROMPT_FORMAT
        from ctrlg_alfworld.provenance import artifact_sha256, runtime_versions
        from ctrlg_alfworld.vllm_guidance import VLLM_VERSION

    with startup.stage("import and validate vLLM APIs"):
        version = importlib.metadata.version("vllm")
        if version != VLLM_VERSION:
            parser.error(f"Install vllm=={VLLM_VERSION}; found {version}")
        from vllm.config import CacheConfig
        from vllm.v1.sample.logits_processor.interface import LogitsProcessor, BatchUpdate
        from vllm.entrypoints.openai.completion.protocol import CompletionRequest
        required = {"enable_prefix_caching", "mamba_cache_mode"}
        if not required <= set(inspect.signature(CacheConfig).parameters):
            parser.error("installed CacheConfig lacks the pinned hybrid caching API")
        if not {"removed", "added", "moved"} <= BatchUpdate.__dataclass_fields__.keys():
            parser.error("installed worker request-slot API differs from pinned API")
        if "vllm_xargs" not in CompletionRequest.model_fields or "extra_args" not in inspect.signature(SamplingParams).parameters:
            parser.error("installed API cannot transport worker guidance")
        if tuple(inspect.signature(LogitsProcessor.__init__).parameters) != ("self", "vllm_config", "device", "is_pin_memory"):
            parser.error("installed worker logits-processor API differs from pinned API")
    with startup.stage("initialize CUDA and validate memory reserve"):
        import torch
        if not torch.cuda.is_available():
            parser.error("CUDA is required by this server launcher")
        reserve = int(args.guidance_memory_gib * 1024**3)
        total = torch.cuda.get_device_properties(0).total_memory
        if reserve <= 0 or total * (1 - args.gpu_memory_utilization) < reserve:
            parser.error("reduce --gpu-memory-utilization to reserve --guidance-memory-gib outside the KV/model allocation")
    hmm = None
    if args.hmm:
        startup.log(f"read HMM metadata and config: {args.hmm}")
        checkpoint = Path(args.hmm)
        metadata_path = next((path for path in
            (checkpoint/"training_data_metadata.json", checkpoint.parent/"training_data_metadata.json")
            if path.is_file()), None)
        if metadata_path is None:
            parser.error("HMM requires matching new-format training_data_metadata.json; recollect/retrain old checkpoints")
        metadata = json.loads(metadata_path.read_text())
        if metadata.get("prompt_format") != PROMPT_FORMAT:
            if not args.allow_hmm_prompt_mismatch:
                parser.error("HMM requires matching new-format training_data_metadata.json; use --allow-hmm-prompt-mismatch for a frozen-HMM experiment")
            print(f"Warning: using HMM training prompt_format={metadata.get('prompt_format')!r} "
                  f"with evaluation prompt_format={PROMPT_FORMAT!r}", file=sys.stderr)
        config = json.loads((Path(args.hmm) / "config.json").read_text())
        weight_bytes = 4 * (config["hidden_states"]**2 + config["hidden_states"] * (config["vocab_size"] + 1))
        if 2 * weight_bytes > reserve:
            parser.error("guidance memory reserve cannot hold HMM weights plus workspace; increase it")
        with startup.stage("hash HMM checkpoint"):
            hmm_sha256 = artifact_sha256(args.hmm)
        hmm = dict(hmm_prompt_format=metadata.get("prompt_format"),
                   hmm_sha256=hmm_sha256, hmm_vocab_size=config["vocab_size"],
                   hmm_eos_token_id=config["eos_token_id"], hmm_weight_bytes=weight_bytes)
        os.environ["CTRLG_HMM_PATH"] = str(Path(args.hmm).resolve())
    else:
        os.environ.pop("CTRLG_HMM_PATH", None)
    os.environ["CTRLG_GUIDANCE_MEMORY_BYTES"] = str(reserve)
    enabled = not args.disable_prefix_caching
    mode = "align" if enabled else "none"
    command = [sys.executable, "-m", "vllm.entrypoints.cli.main", "serve", args.model,
        "--host", "127.0.0.1", "--port", str(args.port),
        "--language-model-only",
        "--tensor-parallel-size", "1", "--max-num-seqs", str(args.max_num_seqs),
        "--max-model-len", str(args.max_model_len),
        "--gpu-memory-utilization", str(args.gpu_memory_utilization),
        "--enable-prefix-caching" if enabled else "--no-enable-prefix-caching",
        "--mamba-cache-mode", mode, "--generation-config", "vllm",
        "--logits-processors", "ctrlg_alfworld.vllm_guidance:CtrlGLogitsProcessor",
        "--enable-prompt-tokens-details", "--no-async-scheduling"]
    with startup.stage("collect runtime versions"):
        runtime = runtime_versions()
    manifest = dict(prompt_format=PROMPT_FORMAT, vllm_version=version,
        allow_hmm_prompt_mismatch=args.allow_hmm_prompt_mismatch,
        runtime=runtime, enable_prefix_caching=enabled,
        language_model_only=True,
        mamba_cache_mode=mode, gpu_memory_utilization=args.gpu_memory_utilization,
        guidance_memory_bytes=reserve, max_model_len=args.max_model_len,
        max_num_seqs=args.max_num_seqs, tensor_parallel_size=1,
        async_scheduling=False, speculative_decoding=False,
        model=args.model, command=command,
        processor="ctrlg_alfworld.vllm_guidance:CtrlGLogitsProcessor",
        lookahead_cache_size=int(os.environ.get("CTRLG_LOOKAHEAD_CACHE_SIZE", "4")),
        **(hmm or {}))
    with startup.stage("write server manifest"):
        destination = Path(args.manifest)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(manifest, indent=2))
    # The pinned CLI main reads sys.argv and performs the normal CLI environment
    # setup, argument validation and server dispatch. Reuse this interpreter's
    # imports; vLLM still owns its necessary engine/worker processes.
    with startup.stage("import vLLM CLI"):
        from vllm.entrypoints.cli.main import main as vllm_main
    launcher_argv = sys.argv
    sys.argv = [command[2], *command[3:]]
    try:
        startup.log("enter vLLM engine startup; model loading, compilation and warmup follow")
        return vllm_main()
    finally:
        sys.argv = launcher_argv


if __name__ == "__main__":
    main()
