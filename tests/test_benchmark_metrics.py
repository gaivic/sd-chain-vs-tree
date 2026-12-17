"""CPU tests for units/denominators; no engine/GPU imported."""
import importlib.util
from pathlib import Path
import sys
import unittest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'integrations/vllm'))
from benchmark import summarize, distribution

class BenchmarkMetricsTests(unittest.TestCase):
    def row(self, hist, proposed, verified):
        return dict(token_ids=[1]*10,ttft_ms=3,decode_ms=18,mean_tpot_ms=2,
                    preemptions=0,spec=dict(num_spec_steps=sum(hist),
                    num_accepted_draft_tokens=sum(i*n for i,n in enumerate(hist)),
                    num_draft_tokens=proposed,num_verified_draft_tokens=verified,
                    acceptance_histogram=hist))
    def test_weighted_event_denominator_and_bonus(self):
        # Different request event counts must not be averaged per request.
        s=summarize([self.row([0,0,1],31,31),self.row([3,0,0,0,1],124,124)],2)
        a=s['acceptance']
        self.assertEqual(a['accepted_drafts_per_event'],6/5)
        self.assertEqual(a['mean_acceptance_length_including_bonus'],2.2)
        self.assertEqual(a['accepted_over_verified'],6/155)
        self.assertEqual(s['output_tokens_per_s'],10)
        self.assertEqual(a['zero_accept_event_fraction'],3/5)
    def test_missing_is_not_zero(self):
        r=self.row([0,1],7,7);r['spec']=None;r['decode_ms']=None
        s=summarize([r],1)
        self.assertIsNone(s['acceptance']);self.assertIsNone(s['decode_ms'])
        self.assertEqual(s['timing_missing_requests'],1)
    def test_inconsistent_counts_rejected(self):
        with self.assertRaises(AssertionError):
            summarize([self.row([0,0,1],1,1)],1)

if __name__=='__main__':unittest.main()
