"""PCTree Algorithm 1 reference; no model weights or GPU dependencies.

Paper: https://arxiv.org/html/2608.02123v1#S4
depth=B, branching=k, node_budget=N INCLUDING the anchor/root. The scorer
receives one-based depth and concrete parent token IDs once per layer. It must
return at least k candidates per parent, normalized over the FULL vocabulary.
Confidence gating is intentionally absent from the fixed PCTree baseline.
"""

from dataclasses import dataclass
import math

from .minitree.core import Node, Scorer, Tree


@dataclass(frozen=True)
class PCTreeConfig:
    depth: int = 7
    branching: int = 4
    node_budget: int = 32

    def __post_init__(self):
        for name, value, minimum in (("depth", self.depth, 0),
                                      ("branching", self.branching, 1),
                                      ("node_budget", self.node_budget, 1)):
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")

    @property
    def candidate_bound(self):
        return 1 if self.depth == 0 else 1 + self.branching + (self.depth - 1) * self.branching**2


def build_pctree(root_token: int, score: Scorer,
                 config: PCTreeConfig = PCTreeConfig()) -> Tree:
    """Expand k children per parent, retain k frontier nodes, then global top N.

    All pool nodes remain eligible even when not retained in the frontier.
    EOS does not truncate construction (fixed paper baseline); the shared
    greedy verifier stops at EOS. Selected nodes are packed in topological
    insertion order. Ties: local token ID, frontier insertion ID, global
    depth then insertion ID. Infinite/NaN scores are rejected in this reference.
    """
    if type(root_token) is not int or root_token < 0:
        raise ValueError("root token must be a nonnegative integer")
    pool = [Node(root_token, -1, 0, 0.0)]
    frontier = [0]
    k = config.branching
    for depth in range(1, config.depth + 1):
        rows = list(score(depth, [pool[i].token for i in frontier]))
        if len(rows) != len(frontier):
            raise ValueError("scorer returned wrong number of parent rows")
        layer = []
        for parent, row in zip(frontier, rows):
            cs = list(row.candidates)
            if len(cs) < k:
                raise ValueError(f"PCTree requires at least {k} candidates per parent")
            if any(type(c.token) is not int or c.token < 0
                   or not math.isfinite(c.logprob) or c.logprob > 0 for c in cs):
                raise ValueError("invalid candidate token or log probability")
            if len({c.token for c in cs}) != len(cs):
                raise ValueError("duplicate sibling token")
            if sum(math.exp(c.logprob) for c in cs) > 1 + 1e-6:
                raise ValueError("candidate probability mass exceeds one")
            for c in sorted(cs, key=lambda c: (-c.logprob, c.token))[:k]:
                layer.append(len(pool))
                pool.append(Node(c.token, parent, depth, pool[parent].logprob + c.logprob))
        frontier = sorted(layer, key=lambda i: (-pool[i].logprob, i))[:k]
    selected = sorted(sorted(range(len(pool)), key=lambda i: (
        -pool[i].logprob, pool[i].depth, i))[:config.node_budget])
    remap = {old: new for new, old in enumerate(selected)}
    # Never attach an orphan to the root silently.
    if any(pool[i].parent not in remap for i in selected if i):
        raise AssertionError("global selection violated ancestor closure")
    nodes = tuple(Node(pool[i].token, -1 if i == 0 else remap[pool[i].parent],
                       pool[i].depth, pool[i].logprob) for i in selected)
    result = Tree(nodes, proposed_nodes=len(pool))
    result.validate()
    return result


def retrieve_paths(tree: Tree) -> tuple[tuple[int, ...], ...]:
    """Root-to-leaf node indices; ragged rows (no ambiguous padding IDs)."""
    tree.validate()
    parents = {n.parent for n in tree.nodes[1:]}
    return tuple(tree.path(i) for i in range(len(tree.nodes)) if i not in parents)
