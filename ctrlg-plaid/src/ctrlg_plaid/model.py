"""PLaID loading follows the upstream sampler's quantization and tokenizer setup."""

from pathlib import Path
import importlib.util
import hashlib
import sys


def prepare_embeddings(model, tokenizer):
    """Match upstream even when the tokenizer needs no newly added tokens."""
    import torch
    replacements = {"pad_token": "[PAD]", "eos_token": "</s>",
                    "bos_token": "<s>", "unk_token": "<unk>"}
    count = tokenizer.add_special_tokens({key: value for key, value in replacements.items()
                                          if getattr(tokenizer, key) is None})
    # Qwen has padded embedding/output rows beyond len(tokenizer). The original
    # sampler shrinks those rows even if all special tokens already exist.
    model.resize_token_embeddings(len(tokenizer))
    if count:
        with torch.no_grad():
            for embedding in (model.get_input_embeddings(), model.get_output_embeddings()):
                embedding.weight[-count:] = embedding.weight[:-count].mean(dim=0, keepdim=True)


def load_model(base_model, adapter, revision=None, adapter_revision=None, attention=None, quantize=True):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import PeftModel
    tokenizer = AutoTokenizer.from_pretrained(base_model, revision=revision, use_fast=False,
                                              padding_side="right", model_max_length=2048)
    kwargs = dict(revision=revision, device_map="auto", torch_dtype=torch.bfloat16)
    if quantize:
        kwargs["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True)
    if attention:
        kwargs["attn_implementation"] = attention
    model = AutoModelForCausalLM.from_pretrained(base_model, **kwargs)
    prepare_embeddings(model, tokenizer)
    model = PeftModel.from_pretrained(model, adapter, revision=adapter_revision, device_map="auto")
    model.eval()
    return model, tokenizer


def native_parser(plaid_root):
    root = Path(plaid_root).resolve()
    path = root / "utils.py"
    if not path.is_file():
        raise FileNotFoundError(f"PLaID checkout missing {path}")
    # Avoid importing upstream llm_sample/llm_finetune and their training dependencies.
    spec = importlib.util.spec_from_file_location("_skill2act_plaid_utils", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.parse_fn_wyckoff, hashlib.sha256(path.read_bytes()).hexdigest()


def tokenizer_fingerprint(tokenizer):
    import json
    value = {"vocabulary": sorted(tokenizer.get_vocab().items()),
             "special_tokens": tokenizer.special_tokens_map, "eos": tokenizer.eos_token_id}
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()
