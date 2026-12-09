"""Bounded exclusion DFAs, lifted from characters to native tokenizer tokens.

The DFA complement accepts all strings outside the selected forbidden languages.
It adds no output schema. The complete semantic verifier covers uncompiled aliases.
"""

from __future__ import annotations

from collections import defaultdict, deque
import hashlib

import numpy as np


class ExclusionCompiler:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.size = len(tokenizer)
        self.specials = set(tokenizer.all_special_ids)
        ids = [i for i in range(self.size) if i not in self.specials]
        self.texts = {}
        for start in range(0, len(ids), 4096):
            chunk = ids[start:start + 4096]
            texts = tokenizer.batch_decode([[i] for i in chunk], skip_special_tokens=False,
                                           clean_up_tokenization_spaces=False)
            self.texts.update((i, text) for i, text in zip(chunk, texts) if text)
        self.by_first = defaultdict(list)
        for token, text in self.texts.items():
            self.by_first[text[0]].append(token)
        self.cached = None

    def compile(self, patterns, max_states):
        """Drop low-priority patterns to fit a shared, explicit DFA state budget."""
        import interegular
        patterns = tuple(patterns)
        cache_key = (patterns, max_states)
        if self.cached is not None and self.cached[0] == cache_key:
            return self.cached[1]
        requested = len(patterns)
        while patterns:
            fsm = interegular.parse_pattern("(?:" + "|".join(patterns) + ")").to_fsm().reduce()
            if len(fsm.states) + 1 <= max_states:
                graph = self._lift_complement(fsm)
                if graph["num_states"] <= max_states:
                    break
            patterns = patterns[:-1]
        else:
            graph = self._trivial()
        graph.update(active_patterns=len(patterns), requested_patterns=requested,
                     pattern_sha256=hashlib.sha256("\n".join(patterns).encode()).hexdigest())
        # Cache just one graph: do not retain vocabulary-sized graphs per archive version.
        self.cached = cache_key, graph
        return graph

    def _trivial(self):
        return {"edges": [(0, 0, np.ones(self.size, dtype=bool))],
                "initial_state": 0, "accept_states": {0}, "vocab_size": self.size,
                "num_states": 1, "table": [np.zeros(self.size, dtype=np.int32)],
                "distances": np.zeros(1, dtype=np.int32)}

    def _lift_complement(self, fsm):
        # -1 is the original matcher's dead state: a safe accepting sink in its complement.
        states, pending, rows = {fsm.initial: 0}, deque([fsm.initial]), []
        while pending:
            char_state = pending.popleft()
            source = states[char_state]
            while len(rows) <= source:
                rows.append(None)
            row = np.full(self.size, -1, dtype=np.int32)
            outgoing = fsm.map.get(char_state, {})
            # Once all characters loop, all non-special tokens loop without individual scans.
            universal_loop = (len(outgoing) == len(set(fsm.alphabet.values())) and
                              set(outgoing.values()) == {char_state})
            if universal_loop:
                row[:] = source
            else:
                candidates = set()
                from interegular.fsm import anything_else
                for transition in outgoing:
                    for symbol in fsm.alphabet.by_transition[transition]:
                        if symbol is anything_else:
                            candidates.update(self.texts)
                        else:
                            candidates.update(self.by_first.get(symbol, ()))
                for token in candidates:
                    state = char_state
                    for char in self.texts[token]:
                        state = fsm.map.get(state, {}).get(fsm.alphabet[char])
                        if state is None:
                            break
                    if state is not None:
                        if state not in states:
                            states[state] = len(states)
                            pending.append(state)
                        row[token] = states[state]
            # Specials are managed separately; they cannot escape an exclusion.
            row[list(self.specials)] = -2
            rows[source] = row
        safe, dead = len(rows), len(rows) + 1
        for row in rows:
            row[row == -1] = safe
            row[row == -2] = dead
        rows += [np.full(self.size, safe, np.int32), np.full(self.size, dead, np.int32)]
        rows[safe][list(self.specials)] = dead
        accepting = {index for state, index in states.items() if state not in fsm.finals} | {safe}
        edges = []
        for source, row in enumerate(rows):
            for target in np.unique(row):
                edges.append((source, int(target), row == target))
        reverse = defaultdict(set)
        for source, target, labels in edges:
            if labels.any():
                reverse[target].add(source)
        distances = np.full(len(rows), 10**9, np.int32)
        queue = deque(accepting)
        for state in accepting:
            distances[state] = 0
        while queue:
            state = queue.popleft()
            for parent in reverse[state]:
                if distances[parent] > distances[state] + 1:
                    distances[parent] = distances[state] + 1
                    queue.append(parent)
        return {"edges": edges, "initial_state": 0, "accept_states": accepting,
                "vocab_size": self.size, "num_states": len(rows), "table": rows,
                "distances": distances}


def accepts(graph, tokens):
    state = graph["initial_state"]
    for token in tokens:
        state = int(graph["table"][state][token])
    return state in graph["accept_states"]


class HardExclusionProcessor:
    """Same finite language and token-budget reachability for mask and HMM arms."""
    def __init__(self, graph, prompt_length, max_new_tokens, eos_token_id, special_ids=()):
        self.graph, self.prompt_length = graph, prompt_length
        self.max_new_tokens, self.eos = max_new_tokens, eos_token_id
        self.special_ids = tuple(special_ids)

    def __call__(self, input_ids, scores):
        import torch
        result = torch.full_like(scores, -torch.inf)
        for index, sequence in enumerate(input_ids):
            generated = sequence[self.prompt_length:].tolist()
            if self.eos in generated:
                result[index, self.eos] = 0
                continue
            state = self.graph["initial_state"]
            for token in generated:
                state = int(self.graph["table"][state][token])
            remaining = self.max_new_tokens - len(generated) - 1
            # Reserve one token for EOS. Acceptance does not force early stopping.
            if remaining > 0:
                allowed = self.graph["distances"][self.graph["table"][state]] <= remaining - 1
                result[index, :self.graph["vocab_size"]] = scores[index, :self.graph["vocab_size"]].masked_fill(
                    ~torch.as_tensor(allowed, device=scores.device), -torch.inf)
                result[index, list(self.special_ids)] = -torch.inf
            if state in self.graph["accept_states"]:
                result[index, self.eos] = scores[index, self.eos]
            if not torch.isfinite(result[index]).any():
                raise RuntimeError("exclusion DFA has no accepting continuation within token budget")
        return result
