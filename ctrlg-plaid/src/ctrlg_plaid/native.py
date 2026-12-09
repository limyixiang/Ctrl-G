"""Dependency-light parsing of the native representation; no output rewriting."""

from __future__ import annotations

import itertools
import math
import re
from collections import Counter
from dataclasses import dataclass

PROMPT = (
    "Below is a description of a bulk material. "
    "Generate a description of the lengths and angles of the lattice vectors "
    "and then the element type and coordinates for each atom within the lattice:\n"
)
ELEMENTS = frozenset("H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og".split())
FORMULA_PART = re.compile(r"([A-Z][a-z]?)([1-9][0-9]*)?")
NUMBER = r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?"
CompositionKey = tuple[tuple[str, int], ...]


def reduce_counts(counts) -> CompositionKey:
    if not counts or any(type(n) is not int or n <= 0 for n in counts.values()):
        raise ValueError("composition must have positive integer counts")
    if any(e not in ELEMENTS for e in counts):
        raise ValueError("unknown element")
    divisor = math.gcd(*counts.values())
    return tuple(sorted((e, n // divisor) for e, n in counts.items()))


def formula_counts(text: str) -> Counter:
    compact = re.sub(r"[ \t]", "", text)
    counts, end = Counter(), 0
    for match in FORMULA_PART.finditer(compact):
        if match.start() != end:
            raise ValueError("unsupported native formula")
        counts[match[1]] += int(match[2] or 1)
        end = match.end()
    if end != len(compact):
        raise ValueError("unsupported native formula")
    reduce_counts(counts)
    return counts


def formula_key(text: str) -> CompositionKey:
    return reduce_counts(formula_counts(text))


def key_string(key) -> str:
    return "".join(f"{element}{count}" for element, count in key)


@dataclass(frozen=True)
class NativeCrystal:
    formula: str
    space_group: str
    declared_sites: int
    orbits: tuple[tuple[str, str], ...]
    composition: CompositionKey
    counts: tuple[tuple[str, int], ...]

    @property
    def sketch(self):
        # A native-setting exploration key, not a canonical crystal identity.
        return self.composition, self.space_group, tuple(sorted(self.orbits))


def parse_native(text: str) -> NativeCrystal:
    text = text.strip()
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if len(lines) < 6 or not lines[1].startswith("Spacegroup:"):
        raise ValueError("not a native Wyckoff record")
    for prefix, line in zip(("abc:", "angles:"), lines[2:4]):
        if not line.startswith(prefix) or len(line[len(prefix):].split()) != 3:
            raise ValueError("invalid lattice record")
        values = [float(v) for v in line[len(prefix):].split()]
        if not all(math.isfinite(v) for v in values):
            raise ValueError("non-finite lattice value")
    match = re.fullmatch(r"Sites\s*\(([1-9][0-9]*)\)", lines[4])
    if match is None:
        raise ValueError("invalid Sites header")
    counts, orbits = Counter(), []
    for line in lines[5:]:
        parts = line.split()
        if len(parts) != 5 or parts[0] not in ELEMENTS:
            raise ValueError("invalid orbit row")
        if not all(math.isfinite(float(x)) for x in parts[1:4]):
            raise ValueError("non-finite coordinate")
        label = re.fullmatch(r"([1-9][0-9]*)([a-zA-Z])", parts[4])
        if label is None:
            raise ValueError("invalid Wyckoff label")
        counts[parts[0]] += int(label[1])
        orbits.append((parts[0], parts[4]))
    return NativeCrystal(lines[0], lines[1].split(":", 1)[1].strip(), int(match[1]),
                         tuple(orbits), reduce_counts(counts), tuple(sorted(counts.items())))


def consistency_error(crystal: NativeCrystal) -> str | None:
    try:
        if formula_counts(crystal.formula) != dict(crystal.counts):
            return "header_body_composition_mismatch"
    except ValueError:
        return "unsupported_formula"
    if crystal.declared_sites != sum(n for _, n in crystal.counts):
        return "header_body_site_count_mismatch"
    return None


def formula_pattern(key: CompositionKey, max_atoms: int, max_orders: int) -> str:
    """Finite native aliases. Uncompiled orders/scales are covered by the verifier."""
    pieces = []
    for order in itertools.islice(itertools.permutations(key), max_orders):
        for scale in range(1, max_atoms // sum(n for _, n in key) + 1):
            fields = []
            for element, count in order:
                number = count * scale
                fields.append(element + (r"(?:1)?" if number == 1 else str(number)))
            pieces.append(r"[ \t]*".join(fields))
    if not pieces:
        raise ValueError("composition exceeds compilation bounds")
    return r"[ \t]*(?:" + "|".join(pieces) + r")[ \t]*\r?\n"


def composition_exclusion_pattern(key, max_atoms=80, max_orders=6):
    return formula_pattern(key, max_atoms, max_orders) + r"[\s\S]*"


def sketch_exclusion_pattern(crystal: NativeCrystal, max_orders=6):
    rows = []
    # Bound enumeration; the semantic checker is order-invariant and exhaustive.
    for order in itertools.islice(itertools.permutations(crystal.orbits), max_orders):
        fields = []
        for element, label in order:
            fields.append(re.escape(element) + r"[ \t]+" +
                          r"[ \t]+".join([NUMBER] * 3) + r"[ \t]+" + re.escape(label))
        rows.append(r"\r?\n".join(fields))
    header = (r"[^\n]+\r?\nSpacegroup:[ \t]*" +
              re.escape(crystal.space_group) + r"[ \t]*\r?\n" +
              r"abc:[^\n]+\r?\nangles:[^\n]+\r?\nSites[^\n]+\r?\n")
    return header + "(?:" + "|".join(rows) + r")[ \t\r\n]*"
