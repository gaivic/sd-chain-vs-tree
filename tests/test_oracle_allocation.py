import importlib.util,itertools,random,unittest
from pathlib import Path
p=Path(__file__).resolve().parents[1]/'integrations/vllm/analyze_oracle.py'
s=importlib.util.spec_from_file_location('oracle',p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
class OracleTests(unittest.TestCase):
 def test_example(self):
  vals=[[6,6,6,6],[2,3,5,7],[4,5,5,5],[1,1,1,1]]
  opts=[[(n,g,n) for n,g in zip([8,16,24,32],row)] for row in vals]
  self.assertEqual(m.allocate(opts,64),dict(accepted=19,nodes=64,allocation=[8,32,16,8]))
 def test_matches_exhaustive(self):
  rng=random.Random(4)
  for _ in range(30):
   opts=[[(n,rng.randrange(8),n) for n in [8,16,24,32]] for _ in range(4)]
   budget=rng.choice([32,64,96,128]);r=m.allocate(opts,budget)
   candidates=[(sum(x[1] for x in combo),-sum(x[0] for x in combo)) for combo in itertools.product(*opts) if sum(x[0] for x in combo)<=budget]
   self.assertEqual((r['accepted'],-r['nodes']),max(candidates))
 def test_no_forced_spending(self):
  self.assertEqual(m.allocate([[(8,2,'a'),(32,2,'b')]]*4,128)['nodes'],32)
if __name__=='__main__':unittest.main()
