import importlib.util
import math
import unittest

from slo_spark.minitree.core import Candidate, Scores, select
from slo_spark.pctree import build_pctree


@unittest.skipUnless(importlib.util.find_spec('torch') and importlib.util.find_spec('transformers'),
                     'install .[minitree] for Qwen tests')
class PCTreeQwenTests(unittest.TestCase):
    def test_full_tree_logits_branch_recovery_kv_and_continuation(self):
        import torch
        from transformers import Qwen3Config, Qwen3ForCausalLM
        from slo_spark.minitree.torch_adapter import verify_qwen3, compact_cache
        torch.set_num_threads(1)
        torch.manual_seed(42)
        model = Qwen3ForCausalLM(Qwen3Config(
            vocab_size=31, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
            num_attention_heads=4, num_key_value_heads=2, head_dim=8,
            max_position_embeddings=256, use_sliding_window=False)).eval()
        prefix, root = [1, 4, 7], 3
        with torch.inference_mode():
            # Deliberately constructed synthetic proposals, not a trained drafter.
            ar = prefix + [root]
            for _ in range(8):
                ar.append(int(model(torch.tensor([ar])).logits[0, -1].argmax()))
            targets = ar[len(prefix) + 1:]
            def score(depth, parents):
                correct = targets[depth - 1]
                ids = [(correct + 1) % 31, correct, (correct + 2) % 31, (correct + 3) % 31]
                candidates = tuple(Candidate(i, math.log(p)) for i, p in zip(ids, (.30, .29, .21, .20)))
                return [Scores(candidates) for _ in parents]
            tree = build_pctree(root, score)
            self.assertEqual(len(tree.nodes), 32)
            for backend in ('eager', 'sdpa'):
                model.set_attn_implementation(backend)
                initial = model(torch.tensor([prefix]), use_cache=True).past_key_values
                logits, temporary = verify_qwen3(model, tree, initial)
                self.assertEqual(initial.get_seq_length(), len(prefix))
                for i in range(len(tree.nodes)):
                    tokens = prefix + [tree.nodes[j].token for j in tree.path(i)]
                    expected = model(torch.tensor([tokens])).logits[0, -1]
                    torch.testing.assert_close(logits[i], expected, atol=2e-6, rtol=2e-5)
                result = select(tree, logits.argmax(-1).tolist(), max_new_tokens=8)
                self.assertGreaterEqual(len(result.tokens), 2)
                self.assertEqual(result.tokens[0], targets[0])
                self.assertNotEqual(tree.nodes[1].token, result.tokens[0])
                self.assertEqual(list(result.output_tokens), targets[:len(result.output_tokens)])
                committed = compact_cache(temporary, tree, result, len(prefix))
                full = prefix + [tree.nodes[j].token for j in result.cache_nodes]
                reference = model(torch.tensor([full]), use_cache=True).past_key_values
                for pair, expected in zip(committed.to_legacy_cache(), reference.to_legacy_cache()):
                    for actual, wanted in zip(pair, expected):
                        torch.testing.assert_close(actual, wanted, atol=2e-6, rtol=2e-5)
                self.assertIsNotNone(result.bonus_token)
                bonus = result.bonus_token
                continued = model(torch.tensor([[bonus]]), past_key_values=committed,
                                  use_cache=True).logits[0, -1]
                expected = model(torch.tensor([full + [bonus]])).logits[0, -1]
                torch.testing.assert_close(continued, expected, atol=2e-6, rtol=2e-5)


if __name__ == '__main__':
    unittest.main()
