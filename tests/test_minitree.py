import math
import random
import unittest

from slo_spark.minitree import Candidate, Config, Node, Scores, Tree, build, select


def row(a, b, confidence=0.1):
    return Scores((Candidate(a, math.log(0.6)), Candidate(b, math.log(0.4))), confidence)


class MiniTreeTests(unittest.TestCase):
    def test_parent_reconditioning_and_branch_recovery(self):
        calls = []
        def scorer(depth, parents):
            calls.append((depth, tuple(parents)))
            return [row(p + 1, p + 10) for p in parents]
        tree = build(0, scorer, Config(depth=3, node_budget=7, force_fork_depth=1))
        self.assertEqual(calls, [(1, (0,)), (2, (1, 10)), (3, (2, 11))])
        target = [10, 99, 11, 99, 12, 99, 13]
        out = select(tree, target, max_new_tokens=10)
        self.assertEqual(out.output_tokens, (10, 11, 12, 13))
        self.assertEqual(out.cache_nodes, (0, 2, 4, 6))
        self.assertEqual(tree.positions(5), (5, 6, 6, 7, 7, 8, 8))
        mask = tree.attention_mask(2)
        self.assertTrue(mask[6][2 + 2])
        self.assertFalse(mask[6][2 + 1])
        self.assertFalse(mask[4][2 + 6])

    def test_chain_and_missing_confidence(self):
        score = lambda d, ps: [row(p + 1, p + 10, None) for p in ps]
        for config in (Config(branch=False), Config()):
            tree = build(0, score, config)
            self.assertEqual([n.token for n in tree.nodes], list(range(8)))
            self.assertIsNone(tree.fork_depth)
        self.assertEqual(len(build(0, score, Config(node_budget=1)).nodes), 1)

    def test_eos_and_length(self):
        tree = build(0, lambda d, ps: [row(p + 1, p + 10) for p in ps],
                     Config(depth=3, node_budget=7, force_fork_depth=1))
        target = [10, 99, 11, 99, 12, 99, 13]
        self.assertEqual(select(tree, target, max_new_tokens=0).output_tokens, ())
        self.assertEqual(select(tree, target, max_new_tokens=2).output_tokens, (10, 11))
        result = select(tree, target, max_new_tokens=10, eos_tokens=frozenset({11}))
        self.assertEqual(result.output_tokens, (10, 11))
        self.assertIsNone(result.bonus_token)
        self.assertTrue(result.stopped)
        result = select(tree, [55] * 7, max_new_tokens=10, eos_tokens=frozenset({55}))
        self.assertEqual(result.output_tokens, (55,))
        self.assertTrue(result.stopped)
        stopped_tree = build(0, lambda d, ps: [row(p + 1, p + 10) for p in ps],
                             Config(branch=False), eos_tokens=frozenset({2}))
        self.assertEqual([n.token for n in stopped_tree.nodes], [0, 1, 2])

    def test_confidence_and_margin_gates(self):
        for confidence, gap_limit, expected in ((0.1, 1.0, 1), (0.9, 1.0, None),
                                                 (0.1, 0.1, None)):
            tree = build(0, lambda d, ps: [row(p + 1, p + 10, confidence) for p in ps],
                         Config(max_logprob_gap=gap_limit))
            self.assertEqual(tree.fork_depth, expected)
        # Flat probability ties must still retain ancestors before descendants.
        tree = build(0, lambda d, ps: [Scores((Candidate(p + 1, 0.0),)) for p in ps],
                     Config(node_budget=4))
        self.assertEqual([n.token for n in tree.nodes], [0, 1, 2, 3])

    def test_random_budgets_masks_and_greedy_equivalence(self):
        rng = random.Random(27)
        # Independent prefix-dependent target oracle, with both rescued paths
        # and misses. This checks verification, not draft prediction quality.
        for _ in range(200):
            table = [[rng.random() for _ in range(11)] for _ in range(8)]
            def score(d, ps):
                rows = []
                for p in ps:
                    weights = table[(p + d) % 8]
                    z = sum(weights)
                    cs = sorted([Candidate(i, math.log(w / z)) for i, w in enumerate(weights)],
                                key=lambda c: (-c.logprob, c.token))[:2]
                    rows.append(Scores(tuple(cs), 0.1))
                return rows
            budget = rng.randint(1, 15)
            tree = build(3, score, Config(node_budget=budget, force_fork_depth=rng.randint(1, 7)))
            self.assertLessEqual(len(tree.nodes), budget)
            tree.validate()
            def oracle(tokens):
                return (sum((i + 1) * t for i, t in enumerate(tokens)) + 2) % 11
            next_ids = [oracle([tree.nodes[j].token for j in tree.path(i)]) for i in range(len(tree.nodes))]
            limit = rng.randint(0, 10)
            result = select(tree, next_ids, max_new_tokens=limit)
            ar = [3]
            for _ in result.output_tokens:
                ar.append(oracle(ar))
            self.assertEqual(result.output_tokens, tuple(ar[1:]))
            for i, mask in enumerate(tree.attention_mask()):
                self.assertEqual({j for j, allowed in enumerate(mask) if allowed}, set(tree.path(i)))

    def test_reject_invalid_scores_and_topology(self):
        for p in (float('nan'), 0.1, float('inf')):
            with self.assertRaises(ValueError):
                build(0, lambda d, ps: [Scores((Candidate(1, p),))], Config(depth=1))
        with self.assertRaises(ValueError):
            Tree((Node(0, -1, 0, 0), Node(1, 1, 1, -1))).validate()
        with self.assertRaises(ValueError):
            build(0, lambda d, ps: [])


if __name__ == '__main__':
    unittest.main()
