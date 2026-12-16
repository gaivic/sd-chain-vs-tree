import itertools
import math
import random
import unittest
from slo_spark import FeedbackController, allocate

class PolicyTests(unittest.TestCase):
    def test_exhaustive_optimality(self):
        rng = random.Random(4776)
        for _ in range(80):
            probs = {str(i): [rng.choice([0, 0.3, 0.8, 1]) for _ in range(3)] for i in range(3)}
            caps = {r: rng.randrange(4) for r in probs}
            weights = {r: rng.choice([0, 1, 4]) for r in probs}
            values = {}
            for r, ps in probs.items():
                survival = 1
                values[r] = [0]
                for c in ps:
                    survival *= c
                    values[r].append(values[r][-1] + (1 + weights[r]) * survival)
            for budget in range(sum(caps.values()) + 1):
                out = allocate(probs, budget, weights, caps)
                self.assertEqual(sum(out.values()), budget)
                self.assertTrue(all(0 <= out[r] <= caps[r] for r in probs))
                objective = sum(values[r][out[r]] for r in probs)
                optimum = max(sum(values[r][q] for r, q in zip(probs, qs))
                              for qs in itertools.product(*(range(caps[r]+1) for r in probs))
                              if sum(qs) == budget)
                self.assertAlmostEqual(objective, optimum)

    def test_ties_and_zero_survival(self):
        self.assertEqual(allocate({'a': [0, 0], 'b': [0, 0]}, 3), {'a': 2, 'b': 1})
        self.assertEqual(allocate({}, 0), {})
        p = {'a': [0.9, 0.8], 'b': [0.5, 0.4]}
        self.assertEqual(allocate(p, 2), allocate(p, 2, {'a': 0, 'b': 0}))
        self.assertEqual(allocate(p, 2, {'b': 4}), {'a': 0, 'b': 2})

    def test_invalid(self):
        for probs, budget in [({'a': [math.nan]}, 1), ({'a': [1.1]}, 1), ({}, 1), ({}, -1)]:
            with self.assertRaises(ValueError): allocate(probs, budget)
        with self.assertRaises(ValueError): allocate({'a': [1]}, 1, {'a': -1})
        with self.assertRaises(ValueError): allocate({'a': [1]}, 1, capacities={'a': 2})

    def test_feedback_and_lifecycle(self):
        c = FeedbackController(alpha=1, eta=1, lambda_max=2)
        self.assertEqual(c.observe('a', 0, 1), 0)
        self.assertEqual(c.observe('a', 4, 1), 2)
        self.assertEqual(c.observe('a', 5, 1, 2), 1.5)
        with self.assertRaises(ValueError): c.observe('a', 4, 1)
        c.finish('a')
        self.assertEqual(c.observe('a', 0, 1), 0)
        with self.assertRaises(ValueError): FeedbackController(alpha=0)
        with self.assertRaises(ValueError): c.observe('a', 1, 0)

if __name__ == '__main__': unittest.main()
