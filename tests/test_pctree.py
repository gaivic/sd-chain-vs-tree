import math
import random
import unittest

from slo_spark.minitree.core import Candidate, Scores, select
from slo_spark.pctree import PCTreeConfig, build_pctree, retrieve_paths


def distribution(weights):
    z = sum(weights)
    return Scores(tuple(Candidate(i, math.log(w / z)) for i, w in enumerate(weights)))


def independent_oracle(root, table, depth, k, budget):
    """Separate path-keyed oracle; no Tree or production builder helpers."""
    pool = {(): (0.0, 0)}
    frontier = [()]
    for d in range(depth):
        layer = []
        for path in frontier:
            weights = table[d][path[-1] if path else root]
            probs = [w / sum(weights) for w in weights]
            for token in sorted(range(len(weights)), key=lambda t: (-probs[t], t))[:k]:
                child = path + (token,)
                pool[child] = (pool[path][0] + math.log(probs[token]), len(pool))
                layer.append(child)
        frontier = sorted(layer, key=lambda p: (-pool[p][0], pool[p][1]))[:k]
    return set(sorted(pool, key=lambda p: (-pool[p][0], len(p), pool[p][1]))[:budget])


class PCTreeTests(unittest.TestCase):
    def test_paper_configuration_and_batched_frontiers(self):
        calls = []
        def score(depth, parents):
            calls.append((depth, tuple(parents)))
            return [distribution([1 + ((t + p) % 7) for t in range(9)]) for p in parents]
        tree = build_pctree(2, score)
        self.assertEqual(tree.proposed_nodes, 101)  # 1 root + 4 + 6*16
        self.assertEqual(len(tree.nodes), 32)
        self.assertEqual([len(ps) for _, ps in calls], [1, 4, 4, 4, 4, 4, 4])
        self.assertEqual(PCTreeConfig().candidate_bound, 101)

    def test_randomized_against_independent_path_oracle(self):
        rng = random.Random(20261217)
        for case in range(100):
            depth, k, v = rng.randint(1, 7), rng.randint(1, 4), 7
            table = [[[rng.uniform(0.1, 2) for _ in range(v)] for _ in range(v)] for _ in range(depth)]
            def score(d, ps):
                return [distribution(table[d - 1][p]) for p in ps]
            for budget in (1, 2, 8, 16, 24, 32, 200):
                tree = build_pctree(3, score, PCTreeConfig(depth, k, budget))
                got = {tuple(tree.nodes[j].token for j in tree.path(i)[1:]) for i in range(len(tree.nodes))}
                self.assertEqual(got, independent_oracle(3, table, depth, k, budget), (case, budget))
                self.assertEqual(len(tree.nodes), min(budget, 1 + k + (depth - 1) * k*k))
                for i, row in enumerate(tree.attention_mask(3)):
                    self.assertTrue(all(row[:3]))
                    self.assertEqual({j for j, flag in enumerate(row[3:]) if flag}, set(tree.path(i)))
                covered = {j for p in retrieve_paths(tree) for j in p}
                self.assertEqual(covered, set(range(len(tree.nodes))))

    def test_chain_degeneracy_and_budget(self):
        score = lambda d, ps: [distribution([1 + ((i - p - d) % 5) for i in range(5)]) for p in ps]
        expected, parent = [2], 2
        for d in range(1, 8):
            parent = max(score(d, [parent])[0].candidates, key=lambda c: (c.logprob, -c.token)).token
            expected.append(parent)
        for budget in range(1, 11):
            tree = build_pctree(2, score, PCTreeConfig(7, 1, budget))
            self.assertEqual([n.token for n in tree.nodes], expected[:budget])

    def test_ties_repeated_tokens_and_multiple_forks(self):
        score = lambda d, ps: [distribution([1, 1, 1, 1]) for p in ps]
        tree = build_pctree(3, score, PCTreeConfig(3, 4, 40))
        self.assertEqual(tree.proposed_nodes, 37)
        self.assertEqual([n.token for n in tree.nodes[1:5]], [0, 1, 2, 3])
        # Each of the four first-layer nodes has children: not a single-fork tree.
        self.assertEqual({n.parent for n in tree.nodes if n.depth == 2}, {1, 2, 3, 4})
        for budget in range(1, 38):
            t = build_pctree(3, score, PCTreeConfig(3, 4, budget))
            self.assertEqual(t.nodes, tree.nodes[:budget])

    def test_greedy_recovery_eos_and_limits(self):
        tree = build_pctree(4, lambda d, ps: [distribution([4, 3, 2, 1, .1]) for _ in ps],
                            PCTreeConfig(3, 4, 37))
        # Choose a retained path that begins with the second-ranked child.
        terminal = next(i for i, n in enumerate(tree.nodes) if n.depth == 2
                        and tree.nodes[tree.path(i)[1]].token == 1)
        path = tree.path(terminal)
        predictions = [99] * len(tree.nodes)
        for a, b in zip(path, path[1:]):
            predictions[a] = tree.nodes[b].token
        out = select(tree, predictions, max_new_tokens=8)
        self.assertEqual(out.cache_nodes, path)
        self.assertEqual(out.bonus_token, 99)
        self.assertEqual(select(tree, predictions, max_new_tokens=1).output_tokens, (1,))
        stopped = select(tree, predictions, max_new_tokens=8, eos_tokens=frozenset({1}))
        self.assertTrue(stopped.stopped)
        self.assertEqual(stopped.output_tokens, (1,))

    def test_invalid_and_empty(self):
        for args in ((True, 4, 32), (7, 0, 32), (7, 4, 0), (-1, 4, 32), (7, 2.5, 32)):
            with self.assertRaises(ValueError):
                PCTreeConfig(*args)
        for candidates in ((Candidate(0, -1),),
                           (Candidate(0, -1),) * 4,
                           tuple(Candidate(i, float('nan')) for i in range(4)),
                           tuple(Candidate(i, -0.1) for i in range(4))):
            with self.assertRaises(ValueError):
                build_pctree(0, lambda d, ps: [Scores(candidates)] * len(ps))
        self.assertEqual(len(build_pctree(1, lambda d, ps: [], PCTreeConfig(0)).nodes), 1)


if __name__ == '__main__':
    unittest.main()
