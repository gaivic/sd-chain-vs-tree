"""Slow, eager bridges for correctness experiments; no CUDA graph support."""

import torch

from .core import Candidate, Scores, Tree, Selection


class DSparkScorer:
    """Consume ONE request's already-computed DSpark backbone outputs.

    model is the vLLM DSpark wrapper exposing markov_embed, markov_bias, and
    optionally compute_confidence. base_logits is [K,V], hidden is [K,H].
    No backbone forwards occur here. CPU transfer/sorting is intentional in v0.
    Only the stateless Markov head and identical draft/target token IDs are
    supported. Real checkpoint integration remains a separate acceptance gate.
    """

    def __init__(self, model, base_logits, hidden, *, confidence_head=False, top_k=2):
        if getattr(model, "has_recurrent_markov_head", False):
            raise NotImplementedError("recurrent heads need per-branch state")
        if getattr(model, "draft_id_to_target_id", None) is not None:
            raise NotImplementedError("draft/target vocabulary remapping is not implemented")
        if base_logits.ndim != 2 or hidden.ndim != 2 or len(base_logits) != len(hidden):
            raise ValueError("expected matching [K,V] and [K,H] tensors")
        if base_logits.device != hidden.device:
            raise ValueError("backbone tensors must share a device")
        if type(top_k) is not int or not 1 <= top_k <= base_logits.shape[-1]:
            raise ValueError("top_k must be an integer within the vocabulary")
        self.model, self.base_logits, self.hidden = model, base_logits, hidden
        self.confidence_head = confidence_head
        self.top_k = top_k

    @torch.inference_mode()
    def __call__(self, depth, parent_tokens):
        if not 1 <= depth <= len(self.base_logits):
            raise ValueError("depth outside backbone block")
        parents = torch.tensor(parent_tokens, device=self.base_logits.device, dtype=torch.long)
        embed = self.model.markov_embed(parents)
        logits = self.base_logits[depth - 1].unsqueeze(0) + self.model.markov_bias(embed)
        transform = getattr(self.model, "apply_output_logit_transform", None)
        if transform is not None:
            logits = transform(logits)
        logprobs = logits.float().log_softmax(-1)
        # Stable ties choose the lowest token ID, matching torch.argmax.
        ids = torch.argsort(logprobs, dim=-1, descending=True, stable=True)[:, :self.top_k]
        values = logprobs.gather(-1, ids).cpu().tolist()
        ids = ids.cpu().tolist()
        confidence = [None] * len(parent_tokens)
        if self.confidence_head:
            h = self.hidden[depth - 1:depth].expand(len(parents), -1)
            confidence = self.model.compute_confidence(h, embed).reshape(-1).float().cpu().tolist()
            if len(confidence) != len(parents):
                raise ValueError("confidence head shape mismatch")
        return [Scores(tuple(Candidate(i, p) for i, p in zip(row, ps)), c)
                for row, ps, c in zip(ids, values, confidence)]


@torch.inference_mode()
def verify_qwen3(model, tree: Tree, prefix_cache=None):
    """One genuine packed tree forward with ancestor-only attention.

    Batch-one Qwen3, Transformers 4.57.6, eager/SDPA, DynamicCache only.
    prefix_cache contains tokens strictly BEFORE the root. It is not mutated.
    Returns node logits and a temporary cache holding [prefix, flat tree].
    Never pass this temporary cache to ordinary decoding before compact_cache.
    """
    from transformers.cache_utils import DynamicCache

    tree.validate()
    if model.config.model_type != "qwen3" or getattr(model.config, "use_sliding_window", False):
        raise NotImplementedError("only full-attention Qwen3 is validated")
    if model.config._attn_implementation not in ("eager", "sdpa"):
        raise NotImplementedError("tree reference requires eager or SDPA attention")
    if model.training:
        raise ValueError("target must be in eval mode")
    if prefix_cache is not None and not isinstance(prefix_cache, DynamicCache):
        raise NotImplementedError("expected DynamicCache")
    prefix_length = 0 if prefix_cache is None else prefix_cache.get_seq_length()
    cache = DynamicCache() if prefix_cache is None else DynamicCache.from_legacy_cache(
        prefix_cache.to_legacy_cache())
    device, dtype = next(model.parameters()).device, next(model.parameters()).dtype
    allow = torch.tensor(tree.attention_mask(prefix_length), device=device, dtype=torch.bool)
    mask = torch.zeros(allow.shape, dtype=dtype, device=device).masked_fill(~allow, float("-inf"))
    tokens = torch.tensor([[n.token for n in tree.nodes]], device=device)
    positions = torch.tensor([tree.positions(prefix_length)], device=device)
    out = model(input_ids=tokens, position_ids=positions, attention_mask=mask[None, None],
                past_key_values=cache, use_cache=True,
                cache_position=torch.arange(prefix_length, prefix_length + len(tree.nodes), device=device))
    return out.logits[0], out.past_key_values


def compact_cache(cache, tree: Tree, selection: Selection, prefix_length: int):
    """Gather prefix + accepted root-to-node path; correction/bonus is uncached."""
    from transformers.cache_utils import DynamicCache

    tree.validate()
    if prefix_length < 0 or cache.get_seq_length() != prefix_length + len(tree.nodes):
        raise ValueError("temporary KV size does not match this tree")
    if not selection.cache_nodes or selection.cache_nodes != tree.path(selection.cache_nodes[-1]):
        raise ValueError("commit indices are not one root-to-node path")
    indices = list(range(prefix_length)) + [prefix_length + i for i in selection.cache_nodes]
    pairs = []
    for k, v in cache.to_legacy_cache():
        if k.shape[0] != 1 or v.shape[0] != 1:
            raise ValueError("batch-one cache required")
        index = torch.tensor(indices, device=k.device)
        pairs.append((k.index_select(-2, index), v.index_select(-2, index)))
    return DynamicCache.from_legacy_cache(tuple(pairs))
