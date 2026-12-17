"""Exercise the pinned PR's actual builder Python functions on CPU only.

AST extraction avoids importing the CUDA-only vLLM runtime. It tests proposal
construction and shapes, NOT the GPU kernels, model runner, or scheduler.
"""
import ast
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from types import SimpleNamespace

import torch

from prepare_patch import patched_sources


@dataclass
class TreeSpecProposal:
    # Same two tensor fields as the pinned PR contract; no verifier emulation.
    draft_tokens: torch.Tensor
    parent_indices: torch.Tensor


def load_builder(patched=True):
    old, new = patched_sources()
    sources = new if patched else old
    ns = {'torch': torch, 'Callable': Callable, 'Sequence': Sequence,
          'TreeSpecProposal': TreeSpecProposal,
          'triton': SimpleNamespace(cdiv=lambda x, y: (x + y - 1) // y)}
    wanted = {'markov_tree_step_specs', 'markov_tree_pool_size',
              '_topk_log_probs', 'build_compact_markov_tree'}
    for name in ('config.py', 'tree_builder.py'):
        parsed = ast.parse(sources[name])
        selected = [n for n in parsed.body if isinstance(n, ast.FunctionDef) and n.name in wanted]
        module = ast.Module(body=selected, type_ignores=[])
        exec(compile(module, name, 'exec'), ns)
    return ns
