"""Per-run archive. Native generation records policy violations without filtering."""

from collections import Counter
from dataclasses import dataclass, field, replace
import itertools

from .native import consistency_error, composition_exclusion_pattern, sketch_exclusion_pattern


@dataclass
class Archive:
    skills: object
    training: Counter = field(default_factory=Counter)
    compositions: Counter = field(default_factory=Counter)
    sketches: Counter = field(default_factory=Counter)
    examples: dict = field(default_factory=dict)

    def __post_init__(self):
        self.training = Counter(self.training)

    def violation(self, crystal):
        if reason := consistency_error(crystal):
            return reason
        if self.skills.policy == "strict_composition":
            if crystal.composition in self.training:
                return "training_composition"
            if self.compositions[crystal.composition] >= self.skills.quota:
                return "composition_quota"
        elif self.sketches[crystal.sketch] >= self.skills.quota:
            return "sketch_quota"
        return None

    def commit(self, crystal):
        self.compositions[crystal.composition] += 1
        self.sketches[crystal.sketch] += 1
        self.examples[crystal.sketch] = crystal

    def patterns(self):
        s = self.skills
        if s.policy == "strict_composition":
            # Alternate static high-frequency reference keys and recent saturated keys.
            known = [key for key, _ in self.training.most_common()]
            recent = list(reversed([k for k, n in self.compositions.items() if n >= s.quota]))
            ordered = []
            for i in range(max(len(known), len(recent))):
                for keys in (recent, known):
                    if i < len(keys) and keys[i] not in ordered:
                        ordered.append(keys[i])
                if len(ordered) >= s.active_keys:
                    break
            result = []
            for alias in range(s.max_alias_orders):
                for key in ordered[:s.active_keys]:
                    order = next(itertools.islice(itertools.permutations(key), alias, None), None)
                    if order is None:
                        continue
                    try:
                        result.append(composition_exclusion_pattern(order, s.max_serialized_atoms, 1))
                    except ValueError:
                        continue  # Complete semantic verification still checks this key.
            return result
        saturated = [k for k, n in self.sketches.items() if n >= s.quota]
        result = []
        for alias in range(s.max_alias_orders):
            for key in reversed(saturated[-s.active_keys:]):
                example = self.examples[key]
                order = next(itertools.islice(itertools.permutations(example.orbits), alias, None), None)
                if order is not None:
                    pattern = sketch_exclusion_pattern(replace(example, orbits=order), 1)
                    if pattern not in result:
                        result.append(pattern)
        return result
