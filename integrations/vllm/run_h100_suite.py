"""Run a bounded H100 pilot suite: matched bridge, profiling, interleaved benchmark.
Does not rent/start/restart Pods or change hard stops. Fails closed per phase.
"""
import argparse,json,os,random,subprocess,time
from pathlib import Path

def main():
 p=argparse.ArgumentParser();p.add_argument('--execute',action='store_true');p.add_argument('--root',type=Path,default=Path.cwd());p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 arms=[('ar',8),('chain',8),('pctree',8),('pctree',16),('pctree',32)]
 plan={'bridge':'5 arms x C1/4/8/16 x3; original 32 prompts/capacity16', 'profiles':'Chain/Tree8/Tree32 x C1/8/32, 32 prompts, max64 tokens; timing excluded', 'main':'5 arms x C1/4/8/16/32 x3; 128 requests from32 prompts, capacity32; shuffled arm order each repeat'}
 if not a.execute:print(json.dumps(plan,indent=2));return
 root=a.root.resolve();out=a.output.resolve();out.mkdir(parents=True,exist_ok=True)
 env=os.environ.copy();env.update(PYTHONPATH=str(root/'vllm')+':'+str(root/'src'),HF_HOME='/workspace/hf_cache',HF_HUB_OFFLINE='1',VLLM_NO_USAGE_STATS='1',OMP_NUM_THREADS='8',PYTHONUNBUFFERED='1',VLLM_BATCH_INVARIANT='0',SLO_COMPONENT_PROFILE='0')
 for k in ['PCTREE_TRACE_FILE','SLO_LOGIT_TRACE_FILE','SLO_PROFILE_EVENTS']:env.pop(k,None)
 python='/workspace/slo-spark/.venv/bin/python';manifest=dict(status='running',plan=plan,jobs=[],started_unix=time.time())
 def save():
  tmp=out/'suite-state.tmp';tmp.write_text(json.dumps(manifest,indent=2));tmp.replace(out/'suite-state.json')
 def run(label,cmd,extra=None,timeout=1800):
  log=out/(label+'.log');job=dict(label=label,command=cmd,status='running',started_unix=time.time());manifest['jobs'].append(job);save();print('START',label,flush=True)
  try:
   with log.open('x') as f:r=subprocess.run(cmd,cwd=root,env={**env,**(extra or {})},stdout=f,stderr=subprocess.STDOUT,timeout=timeout)
   job.update(exit_code=r.returncode,finished_unix=time.time(),status='complete' if r.returncode==0 else 'failed');save()
   if r.returncode:raise RuntimeError(f'{label} failed: see {log}')
  except Exception as e:
   job['status']='failed';job['error']=repr(e);manifest['status']='failed';save();raise
  print('DONE',label,flush=True)
 assert 'H100_GATE_PASS' in (out/'gate.log').read_text()
 assert json.loads((out/'pilot-tree32-c8.json').read_text())['status']=='complete'
 # Pilot inference passed; previous cudaProfilerApi capture produced no report.
 # Full-process captures below validate tracing independently of benchmark timing.
 # First establish comparable hardware measurements with the prior harness/settings.
 for arm,n in arms:
  label=f'bridge-{arm}{n if arm=="pctree" else ""}'
  run(label,[python,'integrations/vllm/concurrency_sweep.py','--execute','--arm',arm,'--nodes',str(n),'--concurrencies','1','4','8','16','--repeats','3','--checkout',str(root/'vllm'),'--output',str(out/(label+'.json'))])
 # Dedicated short captures; no profiled run contributes to performance tables.
 for arm,n in [('chain',8),('pctree',8),('pctree',32)]:
  for c in [1,8,32]:
   label=f'profile-{arm}{n}-c{c}'
   cmd=['nsys','profile','--trace=cuda,nvtx,osrt','--sample=none','--cpuctxsw=none','--kill=none','--force-overwrite=false','--output='+str(out/label),python,'integrations/vllm/h100_sweep.py','--execute','--arm',arm,'--nodes',str(n),'--engine-capacity','32','--concurrencies',str(c),'--request-cycles','1','--warmup-cycles','1','--max-tokens','64','--repeats','1','--profiler','cuda','--checkout',str(root/'vllm'),'--output',str(out/(label+'.json'))]
   run(label,cmd,{'SLO_COMPONENT_PROFILE':'1','SLO_PROFILE_EVENTS':str(out/(label+'-events'))},900)
   run(label+'-stats',['nsys','stats','--report','cuda_gpu_kern_sum,nvtx_gpu_proj_sum,nvtx_sum,cuda_api_sum','--format','csv','--force-export=true',str(out/(label+'.nsys-rep'))],timeout=300)
 for repeat in range(3):
  order=arms.copy();random.Random(991+repeat).shuffle(order)
  for arm,n in order:
   label=f'bench-r{repeat}-{arm}{n if arm=="pctree" else ""}'
   run(label,[python,'integrations/vllm/h100_sweep.py','--execute','--arm',arm,'--nodes',str(n),'--engine-capacity','32','--concurrencies','1','4','8','16','32','--request-cycles','4','--warmup-cycles','1','--repeats','1','--repeat-offset',str(repeat),'--checkout',str(root/'vllm'),'--output',str(out/(label+'.json'))])
 manifest['status']='complete';manifest['finished_unix']=time.time();save();print('H100_SUITE_COMPLETE',flush=True)
if __name__=='__main__':main()
