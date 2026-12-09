"""Strict parsing of the supported controller-only SKILLS.md contract."""

from dataclasses import dataclass, asdict
from pathlib import Path
import hashlib
import math
import re


@dataclass(frozen=True)
class Skills:
    version: int = 1
    policy: str = "sketch_quota"
    quota: int = 4
    active_keys: int = 8
    max_dfa_states: int = 256
    max_serialized_atoms: int = 80
    max_alias_orders: int = 6
    max_hmm_cache_gib: float = 2.0

    def __post_init__(self):
        if type(self.version) is not int or self.version != 1 or self.policy not in {"sketch_quota", "strict_composition"}:
            raise ValueError("unsupported skills version or policy")
        for name in ("quota", "active_keys", "max_dfa_states", "max_serialized_atoms", "max_alias_orders"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if (type(self.max_hmm_cache_gib) not in {int, float} or
                not math.isfinite(self.max_hmm_cache_gib) or self.max_hmm_cache_gib <= 0):
            raise ValueError("max_hmm_cache_gib must be positive")
        if self.policy == "strict_composition" and self.quota != 1:
            raise ValueError("strict_composition requires quota: 1")

    def to_dict(self):
        return asdict(self)


def load_skills(path):
    import yaml
    raw = Path(path).read_bytes()
    blocks = re.findall(r"```plaid-skill\s*\n(.*?)```", raw.decode("utf-8"), re.S)
    if len(blocks) != 1:
        raise ValueError("SKILLS.md must contain exactly one plaid-skill block")
    # safe_load silently overwrites duplicate keys; reject them instead.
    class UniqueLoader(yaml.SafeLoader):
        pass
    def mapping(loader, node):
        result = {}
        for key_node, value_node in node.value:
            key = loader.construct_object(key_node)
            if key in result:
                raise ValueError(f"duplicate skills key: {key}")
            result[key] = loader.construct_object(value_node)
        return result
    UniqueLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, mapping)
    value = yaml.load(blocks[0], Loader=UniqueLoader)
    if not isinstance(value, dict):
        raise ValueError("skills block must be a mapping")
    return Skills(**value), hashlib.sha256(raw).hexdigest()
