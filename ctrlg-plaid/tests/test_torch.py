"""Meaningful scoring/budget checks using a tiny HMM, with no remote weights."""

import itertools
import unittest
import importlib.util
from unittest.mock import patch

try:
    import torch
except (ImportError, OSError):
    torch = None

from ctrlg_plaid.constraints import ExclusionCompiler, HardExclusionProcessor, accepts
from test_core import Tokenizer


@unittest.skipIf(torch is None, "working PyTorch is required")
class ScoringTests(unittest.TestCase):
    def setUp(self):
        # CPU correctness tests do not require a platform C++ compiler.
        eager = patch("torch._dynamo.config.disable", True)
        eager.start()
        self.addCleanup(eager.stop)
        self.tok = Tokenizer()
        self.graph = ExclusionCompiler(self.tok).compile([r"AB[\s\S]*"], 100)

    def test_mask_allows_continuation_from_accepting_state(self):
        mask = HardExclusionProcessor(self.graph, 0, 4, 128, self.tok.all_special_ids)
        scores = torch.zeros(1, len(self.tok))
        output = mask(torch.tensor([[ord("A")]]), scores)
        self.assertTrue(torch.isfinite(output[0, ord("C")]))
        self.assertTrue(torch.isfinite(output[0, 128]))
        self.assertTrue(torch.isneginf(output[0, ord("B")]))
        self.assertTrue(torch.isneginf(output[0, 129]))

    def test_last_token_is_reserved_for_eos(self):
        mask = HardExclusionProcessor(self.graph, 0, 2, 128, self.tok.all_special_ids)
        output = mask(torch.tensor([[ord("A")]]), torch.zeros(1, len(self.tok)))
        self.assertEqual(torch.isfinite(output[0]).nonzero().flatten().tolist(), [128])

    def test_exact_hmm_guidance_matches_exhaustive_futures(self):
        from ctrlg import HMM, DFAModel, ConstraintLogitsProcessor
        vocab, hidden = len(self.tok), 2
        hmm = HMM(hidden, vocab, 128)
        transition = torch.tensor([[0.3, 0.7], [0.4, 0.6]])
        emission = torch.full((hidden, vocab), 1e-12)
        for index, row in enumerate(([0.4, 0.2, 0.2, 0.2], [0.1, 0.6, 0.1, 0.2])):
            emission[index, [ord("A"), ord("B"), ord("C"), 128]] = torch.tensor(row)
        emission /= emission.sum(dim=1, keepdim=True)
        gamma = torch.tensor([0.7, 0.3])
        hmm.update_params(transition, emission.log(), gamma.log())
        dfa = DFAModel(self.graph, vocab, dense_token_mask=False)
        processor = ConstraintLogitsProcessor(hmm, dfa, 0, 2, [], suffix_ids=[128])
        constrained, plain = processor.compute_logits([()], [(0, 2)], 1)
        def probability(ids):
            state = gamma.clone()
            for i, token in enumerate(ids):
                state *= emission[:, token]
                if i < len(ids) - 1:
                    state = state @ transition
            return state.sum()
        for first in (ord("A"), ord("B"), ord("C")):
            expected = torch.zeros(())
            for count in range(2):
                for tail in itertools.product(range(vocab), repeat=count):
                    middle = (first,) + tail
                    if accepts(self.graph, middle):
                        expected += probability(middle + (128,))
            torch.testing.assert_close(constrained[0, first].exp(), expected, atol=1e-6, rtol=1e-5)
            torch.testing.assert_close(plain[0, first].exp(), probability([first]), atol=1e-6, rtol=1e-5)
        self.assertLess(float(constrained[0, ord("A")] - plain[0, ord("A")]),
                        float(constrained[0, ord("C")] - plain[0, ord("C")]))

    def test_hf_generation_honors_the_exclusion_and_token_budget(self):
        from transformers import GPT2Config, GPT2LMHeadModel, LogitsProcessorList
        model = GPT2LMHeadModel(GPT2Config(vocab_size=len(self.tok), n_positions=16,
                                         n_embd=8, n_layer=1, n_head=1,
                                         eos_token_id=128, pad_token_id=129)).eval()
        class Scripted:
            def __call__(self, ids, scores):
                values = torch.full_like(scores, -100)
                step = ids.shape[1] - 1
                if step == 0:
                    values[:, ord("A")] = 0
                elif step == 1:
                    values[:, ord("B")] = 0
                    values[:, ord("C")] = -1
                else:
                    values[:, 128] = 0
                return values
        mask = HardExclusionProcessor(self.graph, 1, 3, 128, self.tok.all_special_ids)
        with torch.inference_mode():
            output = model.generate(torch.tensor([[ord("P")]]), max_new_tokens=3,
                                    do_sample=False, logits_processor=LogitsProcessorList([Scripted(), mask]))
        self.assertEqual(output[0, 1:].tolist(), [ord("A"), ord("C"), 128])

    def test_padded_output_vocabulary_is_resized_even_without_new_tokens(self):
        from transformers import GPT2Config, GPT2LMHeadModel
        from ctrlg_plaid.model import prepare_embeddings
        model = GPT2LMHeadModel(GPT2Config(vocab_size=144, n_positions=16,
                                         n_embd=8, n_layer=1, n_head=1))
        class CompleteTokenizer:
            pad_token, eos_token, bos_token, unk_token = "pad", "eos", "bos", "unk"
            def __len__(self):
                return 131
            def add_special_tokens(self, mapping):
                return 0
        before = model.get_input_embeddings().weight[:131].detach().clone()
        prepare_embeddings(model, CompleteTokenizer())
        self.assertEqual(model.get_output_embeddings().weight.shape[0], 131)
        torch.testing.assert_close(model.get_input_embeddings().weight, before)


if __name__ == "__main__":
    unittest.main()
