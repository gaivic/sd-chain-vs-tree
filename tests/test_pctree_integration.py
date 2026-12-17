import importlib.util
import json
from pathlib import Path
import sys
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
INTEGRATION = ROOT / 'integrations' / 'vllm'
sys.path.insert(0, str(INTEGRATION))
from prepare_patch import artifacts, check_checkout, patched_sources, REL

HAS_TORCH = importlib.util.find_spec('torch') is not None


class PatchTests(unittest.TestCase):
    def test_gpu_smoke_defaults_to_plan_only(self):
        for arm in ('ar', 'chain', 'pctree'):
            p = subprocess.run([sys.executable, str(INTEGRATION / 'gpu_smoke.py'),
                                '--arm', arm, '--batch-size', '8'],
                               text=True, capture_output=True, check=True)
            plan = json.loads(p.stdout)
            self.assertFalse(plan['executes_gpu'])
            self.assertEqual(plan['engine']['max_num_seqs'], 8)
            if arm == 'pctree':
                spec = plan['engine']['speculative_config']
                self.assertEqual(spec['dspark_tree_num_drafts'], 31)
                self.assertEqual(spec['dspark_tree_beam_widths'], [4] * 6)

    def test_reproducible_patch_and_hash_manifest(self):
        patch, manifest = artifacts()
        self.assertEqual(patch, (INTEGRATION / 'pctree.patch').read_text())
        self.assertEqual(manifest, json.loads((INTEGRATION / 'manifest.json').read_text()))

    def test_checked_idempotent_application_and_refuse_unknown_files(self):
        old, new = patched_sources()
        with tempfile.TemporaryDirectory() as d:
            target = Path(d) / REL
            target.mkdir(parents=True)
            for name, content in old.items():
                (target / name).write_text(content)
            self.assertEqual(set(check_checkout(d).values()), {'original'})
            check_checkout(d, apply=True)
            self.assertEqual(set(check_checkout(d, apply=True).values()), {'patched'})
            for name, content in new.items():
                self.assertEqual((target / name).read_text(), content)
            # Refuse before writing even the first file when a later file differs.
            (target / 'config.py').write_text(old['config.py'])
            (target / 'tree_builder.py').write_text('# unrelated local changes\n')
            with self.assertRaises(ValueError):
                check_checkout(d, apply=True)
            self.assertEqual((target / 'config.py').read_text(), old['config.py'])


@unittest.skipUnless(HAS_TORCH, 'install .[minitree] for tensor tests')
class PinnedBuilderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from cpu_probe import load_builder
        torch.set_num_threads(1)
        cls.torch = torch
        cls.builder = staticmethod(load_builder()['build_compact_markov_tree'])
        cls.specs = staticmethod(load_builder()['markov_tree_step_specs'])
        cls.old_specs = staticmethod(load_builder(patched=False)['markov_tree_step_specs'])

    def test_fanout_and_pool_are_paper_not_original_pr(self):
        specs = self.specs([4] * 6, max_parents=1)
        self.assertEqual([s[2] for s in specs], [4] * 7)
        self.assertEqual([s[1] for s in specs], [1] + [4] * 6)
        self.assertEqual(specs[-1][3] + specs[-1][1] * specs[-1][2], 100)
        self.assertNotEqual([s[2] for s in self.old_specs([4] * 6)], [4] * 7)
        with self.assertRaises(ValueError):
            self.specs([4, 3, 2, 2, 2, 2])

    def test_batched_pinned_builder_matches_independent_reference(self):
        from slo_spark.minitree.torch_adapter import DSparkScorer
        from slo_spark.pctree import PCTreeConfig, build_pctree
        torch = self.torch
        checked = 0
        for seed in range(8):
            torch.manual_seed(seed + 100)
            vocab = 19
            base = torch.randn(8, 7, vocab)
            embedding = torch.nn.Embedding(vocab, 5)
            bias = torch.nn.Linear(5, vocab, bias=False)
            class Model:
                markov_embed = embedding
                markov_bias = bias
            anchors = torch.arange(8)
            for k, n in ((1, 8), (2, 16), (4, 8), (4, 16), (4, 32), (4, 63)):
                with torch.inference_mode():
                    proposal = self.builder(base, anchors, embedding, bias,
                                            num_drafts=n - 1, beam_widths=[k] * 6)
                self.assertEqual(tuple(proposal.draft_tokens.shape), (8, n - 1))
                self.assertEqual(tuple(proposal.parent_indices.shape), (8, n))
                for b in range(8):
                    scorer = DSparkScorer(Model(), base[b], torch.zeros(7, 1), top_k=k)
                    expected = build_pctree(b, scorer, PCTreeConfig(7, k, n))
                    expected_paths = {tuple(expected.nodes[j].token for j in expected.path(i)[1:])
                                      for i in range(len(expected.nodes))}
                    actual_paths = [()]
                    for i, token in enumerate(proposal.draft_tokens[b].tolist(), start=1):
                        parent = int(proposal.parent_indices[b, i])
                        self.assertTrue(0 <= parent < i)
                        actual_paths.append(actual_paths[parent] + (token,))
                    self.assertEqual(set(actual_paths), expected_paths, (seed, b, k, n))
                    checked += 1
        self.assertEqual(checked, 384)

    def test_uniform_ties_and_request_reordering(self):
        torch = self.torch
        from slo_spark.minitree.torch_adapter import DSparkScorer
        from slo_spark.pctree import PCTreeConfig, build_pctree
        vocab = 8
        base = torch.zeros(3, 7, vocab)
        embed = lambda ids: torch.nn.functional.one_hot(ids, vocab).float()
        bias = lambda x: x * 0
        class Model:
            markov_embed = staticmethod(embed)
            markov_bias = staticmethod(bias)
        roots = torch.tensor([2, 5, 7])
        got = self.builder(base, roots, embed, bias, num_drafts=31, beam_widths=[4] * 6)
        for b in range(3):
            reference = build_pctree(int(roots[b]), DSparkScorer(Model(), base[b], torch.zeros(7, 1), top_k=4))
            self.assertEqual(got.draft_tokens[b].tolist(), [n.token for n in reference.nodes[1:]])
            self.assertEqual(got.parent_indices[b].tolist(), [n.parent for n in reference.nodes])
        # Distinct request contents must travel with a permutation of the batch.
        torch.manual_seed(21)
        base = torch.randn(3, 7, vocab)
        bias = lambda x: x
        original = self.builder(base, roots, embed, bias, num_drafts=31, beam_widths=[4] * 6)
        perm = torch.tensor([2, 0, 1])
        reordered = self.builder(base[perm], roots[perm], embed, bias, num_drafts=31, beam_widths=[4] * 6)
        torch.testing.assert_close(original.draft_tokens[perm], reordered.draft_tokens)
        torch.testing.assert_close(original.parent_indices[perm], reordered.parent_indices)


if __name__ == '__main__':
    unittest.main()
