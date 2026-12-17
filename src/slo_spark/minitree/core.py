"""Cache-independent, single-fork drafting and greedy target verification.

The root is an already chosen anchor token, excluded from accepted-draft counts.
The node budget INCLUDES that root. Scoring is batched once per draft depth.
This is a Mini-Tree policy, not a reproduction of PCTree's multi-level beam.
"""

from dataclasses import dataclass
import math
from typing import Callable, Sequence


@dataclass(frozen=True)
class Candidate:
    token: int
    logprob: float


@dataclass(frozen=True)
class Scores:
    candidates: tuple[Candidate, ...]
    confidence: float | None = None


@dataclass(frozen=True)
class Config:
    depth: int = 7
    node_budget: int = 8
    branch: bool = True
    confidence_threshold: float = 0.5
    max_logprob_gap: float = 1.0
    # One-based draft depth. Overrides confidence/margin for controlled ablations.
    force_fork_depth: int | None = None

    def __post_init__(self):
        if self.depth < 0 or self.node_budget < 1:
            raise ValueError("depth >= 0 and node_budget >= 1 required")
        if not 0 <= self.confidence_threshold <= 1:
            raise ValueError("invalid confidence threshold")
        if not math.isfinite(self.max_logprob_gap) or self.max_logprob_gap < 0:
            raise ValueError("invalid margin threshold")
        if self.force_fork_depth is not None and (
            not self.branch or not 1 <= self.force_fork_depth <= self.depth
        ):
            raise ValueError("forced fork requires branching and a valid depth")


@dataclass(frozen=True)
class Node:
    token: int
    parent: int
    depth: int
    logprob: float  # joint root-to-node log probability


@dataclass(frozen=True)
class Tree:
    nodes: tuple[Node, ...]
    fork_depth: int | None = None  # attempted fork; pruning may remove it
    proposed_nodes: int = 1

    def validate(self):
        if not self.nodes or self.nodes[0].parent != -1 or self.nodes[0].depth != 0:
            raise ValueError("tree must start with an anchor root")
        siblings = set()
        for i, n in enumerate(self.nodes):
            if n.token < 0 or not math.isfinite(n.logprob):
                raise ValueError("invalid token/score")
            if i:
                if not 0 <= n.parent < i or n.depth != self.nodes[n.parent].depth + 1:
                    raise ValueError("invalid ancestry")
                if n.logprob > self.nodes[n.parent].logprob:
                    raise ValueError("joint probability must not increase")
                if (n.parent, n.token) in siblings:
                    raise ValueError("duplicate sibling token")
                siblings.add((n.parent, n.token))

    def path(self, index: int) -> tuple[int, ...]:
        if not 0 <= index < len(self.nodes):
            raise IndexError(index)
        path = []
        while index >= 0:
            path.append(index)
            index = self.nodes[index].parent
        return tuple(reversed(path))

    def attention_mask(self, prefix_length: int = 0) -> list[list[bool]]:
        """Tree query rows vs [committed prefix excluding root, flat tree]."""
        self.validate()
        if prefix_length < 0:
            raise ValueError("negative prefix length")
        return [[True] * prefix_length + [j in self.path(i) for j in range(len(self.nodes))]
                for i in range(len(self.nodes))]

    def positions(self, prefix_length: int = 0) -> tuple[int, ...]:
        if prefix_length < 0:
            raise ValueError("negative prefix length")
        return tuple(prefix_length + n.depth for n in self.nodes)


Scorer = Callable[[int, Sequence[int]], Sequence[Scores]]


def build(root_token: int, score: Scorer, config: Config = Config(),
          eos_tokens: frozenset[int] = frozenset()) -> Tree:
    """Build two parent-conditioned chains after at most one fork.

    score(depth, parent_token_ids) must return normalized full-vocabulary
    log probabilities (at least top two if branching), not top-k renormalized
    scores. Global score pruning can shorten the original chain at fixed budget.
    Missing confidence disables automatic branching; never silently use p(top1).
    """
    if root_token < 0:
        raise ValueError("negative root token")
    nodes = [Node(root_token, -1, 0, 0.0)]
    frontier = [0]
    fork = None
    if config.node_budget == 1:
        return Tree(tuple(nodes))
    for depth in range(1, config.depth + 1):
        frontier = [i for i in frontier if nodes[i].token not in eos_tokens]
        if not frontier:
            break
        rows = list(score(depth, [nodes[i].token for i in frontier]))
        if len(rows) != len(frontier):
            raise ValueError("scorer returned wrong number of parent rows")
        next_frontier = []
        for parent, row in zip(frontier, rows):
            cs = sorted(row.candidates, key=lambda c: (-c.logprob, c.token))
            if not cs or len({c.token for c in cs}) != len(cs):
                raise ValueError("empty candidates or duplicate tokens")
            if any(c.token < 0 or not math.isfinite(c.logprob) or c.logprob > 0 for c in cs):
                raise ValueError("candidate log probabilities must be finite and <= 0")
            if sum(math.exp(c.logprob) for c in cs) > 1 + 1e-6:
                raise ValueError("candidate probabilities exceed one")
            if row.confidence is not None and not 0 <= row.confidence <= 1:
                raise ValueError("invalid confidence")
            trigger = (depth == config.force_fork_depth if config.force_fork_depth is not None
                       else row.confidence is not None
                       and row.confidence < config.confidence_threshold
                       and len(cs) >= 2
                       and cs[0].logprob - cs[1].logprob <= config.max_logprob_gap)
            width = 1
            if config.branch and fork is None and trigger and len(cs) >= 2:
                width, fork = 2, depth
            for c in cs[:width]:
                next_frontier.append(len(nodes))
                nodes.append(Node(c.token, parent, depth, nodes[parent].logprob + c.logprob))
        frontier = next_frontier
    # Nonpositive increments + shallow tie breaking ensure ancestor closure.
    chosen = sorted(sorted(range(len(nodes)), key=lambda i: (
        -nodes[i].logprob, nodes[i].depth, i))[:config.node_budget])
    remap = {old: new for new, old in enumerate(chosen)}
    packed = tuple(Node(nodes[i].token, remap[nodes[i].parent] if i else -1,
                        nodes[i].depth, nodes[i].logprob) for i in chosen)
    tree = Tree(packed, fork, len(nodes))
    tree.validate()
    return tree


@dataclass(frozen=True)
class Selection:
    # Accepted proposal tokens; excludes root, includes accepted EOS if present.
    tokens: tuple[int, ...]
    # Root + accepted nodes to gather from the temporary tree KV/hidden state.
    cache_nodes: tuple[int, ...]
    # Target correction or leaf bonus; not yet present in the cache.
    bonus_token: int | None
    stopped: bool

    @property
    def output_tokens(self) -> tuple[int, ...]:
        return self.tokens + (() if self.bonus_token is None else (self.bonus_token,))


def select(tree: Tree, target_next: Sequence[int], *, max_new_tokens: int,
           eos_tokens: frozenset[int] = frozenset()) -> Selection:
    """Follow exact target argmaxes, NOT the highest draft score/longest path.

    target_next[i] is the token predicted AFTER tree.nodes[i], evaluated with
    ancestor-only attention. Remaining output allowance excludes the root.
    """
    tree.validate()
    if len(target_next) != len(tree.nodes) or max_new_tokens < 0:
        raise ValueError("wrong target row count or negative output allowance")
    if any(t < 0 for t in target_next):
        raise ValueError("negative target token")
    current, accepted, path = 0, [], [0]
    if tree.nodes[0].token in eos_tokens:
        return Selection((), (0,), None, True)
    children = {(n.parent, n.token): i for i, n in enumerate(tree.nodes) if i}
    while len(accepted) < max_new_tokens:
        token = int(target_next[current])
        child = children.get((current, token))
        if child is None:
            return Selection(tuple(accepted), tuple(path), token, token in eos_tokens)
        accepted.append(token)
        path.append(child)
        current = child
        if token in eos_tokens:
            return Selection(tuple(accepted), tuple(path), None, True)
    return Selection(tuple(accepted), tuple(path), None, False)
