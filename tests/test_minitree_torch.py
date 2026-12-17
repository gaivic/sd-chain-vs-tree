import importlib.util
import unittest

from slo_spark.minitree import Candidate, Config, Node, Scores, Tree, build, select

HAS_TORCH = importlib.util.find_spec('torch') is not None
HAS_HF = importlib.util.find_spec('transformers') is not None


@unittest.skipUnless(HAS_TORCH and HAS_HF, 'install .[minitree] for tensor integration tests')
class TensorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from transformers import Qwen3Config, Qwen3ForCausalLM
        torch.set_num_threads(1)
        torch.manual_seed(1234)
        cls.torch = torch
        cls.model = Qwen3ForCausalLM(Qwen3Config(
            vocab_size=31, hidden_size=32, intermediate_size=64,
            num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
            head_dim=8, max_position_embeddings=256, attention_dropout=0,
            use_sliding_window=False)).eval()
        cls.model.set_attn_implementation('eager')

    def test_actual_attention_cache_compaction_and_continuation(self):
        from slo_spark.minitree.torch_adapter import verify_qwen3, compact_cache
        torch, model = self.torch, self.model
        # Force target traversal down the second branch; avoid accidental equal siblings.
        with torch.inference_mode():
            prefix = torch.tensor([[1, 3, 5]])
            root = 7
            full = torch.cat([prefix, torch.tensor([[root]])], dim=1)
            a = int(model(full).logits[0, -1].argmax())
            b = int(model(torch.cat([full, torch.tensor([[a]])], 1)).logits[0, -1].argmax())
            tree = Tree((Node(root, -1, 0, 0), Node((a + 1) % 31, 0, 1, -0.5),
                         Node(a, 0, 1, -1), Node(b, 2, 2, -2)))
            for backend in ('eager', 'sdpa'):
                model.set_attn_implementation(backend)
                prefix_cache = model(prefix, use_cache=True).past_key_values
                logits, temp = verify_qwen3(model, tree, prefix_cache)
                self.assertEqual(prefix_cache.get_seq_length(), 3)
                for i in range(len(tree.nodes)):
                    path = torch.tensor([[tree.nodes[j].token for j in tree.path(i)]])
                    expected = model(torch.cat([prefix, path], 1)).logits[0, -1]
                    torch.testing.assert_close(logits[i], expected, atol=2e-6, rtol=2e-5)
                result = select(tree, logits.argmax(-1).tolist(), max_new_tokens=8)
                self.assertEqual(result.cache_nodes, (0, 2, 3))
                committed = compact_cache(temp, tree, result, 3)
                path_tokens = torch.tensor([[root, a, b]])
                full = torch.cat([prefix, path_tokens], 1)
                reference_cache = model(full, use_cache=True).past_key_values
                for actual, expected in zip(committed.to_legacy_cache(), reference_cache.to_legacy_cache()):
                    for x, y in zip(actual, expected):
                        torch.testing.assert_close(x, y, atol=2e-6, rtol=2e-5)
                bonus = torch.tensor([[result.bonus_token]])
                next_cached = model(bonus, past_key_values=committed, use_cache=True).logits[0, -1]
                next_full = model(torch.cat([full, bonus], 1)).logits[0, -1]
                torch.testing.assert_close(next_cached, next_full, atol=2e-6, rtol=2e-5)
                # Reset for the next backend's independent reference.
                full = torch.cat([prefix, torch.tensor([[root]])], dim=1)

    def test_stateless_dspark_adapter_chain_matches_direct_markov(self):
        from slo_spark.minitree.torch_adapter import DSparkScorer
        torch = self.torch
        class FakeDSpark(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.markov_embed = torch.nn.Embedding(31, 4)
                self.markov_bias = torch.nn.Linear(4, 31, bias=False)
            def compute_confidence(self, h, e):
                return torch.full((len(e),), 0.1)
        torch.manual_seed(11)
        model = FakeDSpark().eval()
        base, hidden = torch.randn(7, 31), torch.randn(7, 8)
        scorer = DSparkScorer(model, base, hidden, confidence_head=True)
        tree = build(4, scorer, Config(branch=False))
        previous, chain = 4, [4]
        with torch.inference_mode():
            for d in range(7):
                previous = int((base[d] + model.markov_bias(model.markov_embed(torch.tensor(previous)))).argmax())
                chain.append(previous)
        self.assertEqual([n.token for n in tree.nodes], chain)
        rows = scorer(2, [3, 7])
        for parent, row in zip([3, 7], rows):
            direct = (base[1] + model.markov_bias(model.markov_embed(torch.tensor(parent)))).log_softmax(-1)
            self.assertEqual(row.candidates[0].token, int(direct.argmax()))
            self.assertAlmostEqual(row.candidates[0].logprob, float(direct.max().detach()), places=5)
        model.has_recurrent_markov_head = True
        with self.assertRaises(NotImplementedError):
            DSparkScorer(model, base, hidden)


if __name__ == '__main__':
    unittest.main()
