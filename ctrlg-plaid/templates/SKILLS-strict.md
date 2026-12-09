# Strict composition novelty ablation

Exclude every reduced composition in the MP-20 training reference and retain
one candidate per new composition. This deliberately excludes polymorphs of
known compositions. Novelty is relative to the reference, not a discovery claim.

```plaid-skill
version: 1
policy: strict_composition
quota: 1
active_keys: 8
max_dfa_states: 256
max_serialized_atoms: 80
max_alias_orders: 6
max_hmm_cache_gib: 2.0
```

Supply --reference-csv using the same MP-20 train.csv used by the evaluator.
Training compositions are computed from its CIFs. Native output spellings,
cell multiples, and row orders cannot evade the complete semantic check.
Compilation bounds limit proactive coverage, not which candidates the verifier checks.
Use this as an ablation alongside the default polymorph-preserving sketch policy.
