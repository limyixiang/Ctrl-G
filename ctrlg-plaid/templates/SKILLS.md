# Native PLaID discovery skills

This document configures the external controller. Its text and YAML are never
inserted into the LLM prompt. Generate the original Wyckoff crystal format.

Permit multiple structures with the same composition. Limit repeated native
Wyckoff sketches, counting element/orbit pairs without depending on row order.
Sketches are exploration keys; they do not certify structural identity or novelty.

```plaid-skill
version: 1
policy: sketch_quota
quota: 4
active_keys: 8
max_dfa_states: 256
max_serialized_atoms: 80
max_alias_orders: 6
max_hmm_cache_gib: 2.0
```

The DFA proactively excludes a bounded subset of saturated sketches. A complete
semantic check enforces the quota on every accepted constrained candidate,
including aliases and same-batch collisions outside the active DFA.

Native PLaID logs violations but does not reject candidates for violating these
skills. Both constrained arms also require consistent formula and Sites headers,
and agreement with the reconstructed CIF composition.

All actual tokens, parse failures, policy rejections, and truncations are logged.
Count retries when reporting discovery cost. Use PLaID's structure matcher and
relaxation pipeline for final SUN evaluation; no DFA claims thermodynamic stability.
