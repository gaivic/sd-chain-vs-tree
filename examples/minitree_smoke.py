"""CPU correctness demo. Random tiny Qwen3 target + SYNTHETIC draft head.

No pretrained DSpark weights, no performance claims, no downloads or GPUs.
Run from an editable installation with the minitree optional dependencies.
"""
import json
from dataclasses import asdict

import torch
import transformers
from transformers import Qwen3Config, Qwen3ForCausalLM

from slo_spark.minitree import Config, build, select
from slo_spark.minitree.torch_adapter import DSparkScorer, verify_qwen3, compact_cache


class SyntheticHead(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.markov_embed = torch.nn.Embedding(31, 8)
        self.markov_bias = torch.nn.Linear(8, 31, bias=False)

    def compute_confidence(self, hidden, embed):
        return torch.full((len(embed),), 0.1)


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    torch.manual_seed(4776)
    model = Qwen3ForCausalLM(Qwen3Config(
        vocab_size=31, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8,
        max_position_embeddings=256, use_sliding_window=False)).eval()
    model.set_attn_implementation('sdpa')
    scorer = DSparkScorer(SyntheticHead().eval(), torch.randn(7, 31),
                         torch.randn(7, 32), confidence_head=True)
    prompt = [1, 3, 5]
    limit = 32
    reference = list(prompt)
    for _ in range(limit):
        reference.append(int(model(torch.tensor([reference])).logits[0, -1].argmax()))
    runs = {}
    for name, config in [('chain', Config(branch=False)),
                         ('minitree', Config(force_fork_depth=2))]:
        output = []
        cache = model(torch.tensor([prompt[:-1]]), use_cache=True).past_key_values
        root = prompt[-1]
        steps = []
        while len(output) < limit:
            tree = build(root, scorer, config)
            prefix_length = cache.get_seq_length()
            logits, temporary = verify_qwen3(model, tree, cache)
            chosen = select(tree, logits.argmax(-1).tolist(), max_new_tokens=limit - len(output))
            output.extend(chosen.output_tokens)
            cache = compact_cache(temporary, tree, chosen, prefix_length)
            steps.append({'verify_nodes': len(tree.nodes), 'proposed_nodes': tree.proposed_nodes,
                          'accepted_draft_tokens': len(chosen.tokens),
                          'cache_nodes': list(chosen.cache_nodes)})
            if len(output) < limit:
                assert chosen.bonus_token is not None
                root = chosen.bonus_token
        assert output == reference[len(prompt):], (name, output, reference)
        runs[name] = {'config': asdict(config), 'tokens': output,
                      'matches_autoregressive': True, 'steps': steps}
    print(json.dumps({'kind': 'synthetic_correctness_only', 'seed': 4776,
                      'torch': torch.__version__, 'transformers': transformers.__version__,
                      'target': 'random tiny Qwen3', 'drafter': 'synthetic Markov head',
                      'runs': runs}, indent=2))


if __name__ == '__main__':
    main()
