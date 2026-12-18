import argparse,json,subprocess,os,time,platform,importlib.metadata as md
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--label',choices=['h100','rtx'],required=True);a=p.parse_args()
root=Path('/workspace/pctree-20261217');out=root/'run'/('matched-'+a.label+'-v1');out.mkdir(exist_ok=True)
py='/workspace/slo-spark/.venv/bin/python';env=os.environ.copy();env.update(PYTHONPATH=str(root/'vllm')+':'+str(root/'src'),HF_HOME='/workspace/hf_cache',HF_HUB_OFFLINE='1',OMP_NUM_THREADS='8',PYTHONUNBUFFERED='1',VLLM_NO_USAGE_STATS='1',VLLM_BATCH_INVARIANT='0',SLO_COMPONENT_PROFILE='0');env.pop('SLO_PROFILE_EVENTS',None)
cpu=[]
for _ in range(3):
 t=time.perf_counter();sum(i*i for i in range(10**7));cpu.append(time.perf_counter()-t)
meta={'cpu_info':Path('/proc/cpuinfo').read_text().split('model name')[1].split('\n')[0], 'cpu_test_seconds':cpu,'python':platform.python_version(),'gpu':subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total,driver_version','--format=csv,noheader'],text=True),'packages':{d.metadata['Name']:d.version for d in md.distributions() if any(t in d.metadata['Name'].lower() for t in ['torch','vllm','flash','sglang'])},'nvcc':subprocess.check_output(['nvcc','--version'],text=True)}
(out/'environment.json').write_text(json.dumps(meta,indent=2));print('ENV',json.dumps(meta),flush=True)
if a.label=='rtx':jobs=[('short-eager','ar',False,64,[1,8],2),('short-graph','ar',True,64,[1,8],2),('full-graph-ar','ar',True,256,[1,4,8,16],3)]
else:jobs=[('chain-graph-gate','chain',True,64,[1,16],1),('full-graph-ar','ar',True,256,[1,4,8,16],3),('full-graph-chain','chain',True,256,[1,4,8,16],3)]
s={'status':'running','hardware':a.label,'jobs':[]};state=out/'state.json'
def save():state.write_text(json.dumps(s,indent=2))
for name,arm,graph,nt,cs,reps in jobs:
 cmd=[py,'integrations/vllm/h100_sweep.py','--execute','--arm',arm,'--nodes','8','--engine-capacity','16','--concurrencies',*map(str,cs),'--request-cycles','1','--warmup-cycles','1','--max-tokens',str(nt),'--repeats',str(reps),'--checkout',str(root/'vllm'),'--output',str(out/(name+'.json'))]
 if graph:cmd+=['--cuda-graph']
 job={'label':name,'status':'running','start':time.time(),'command':cmd};s['jobs'].append(job);save();print('START',name,flush=True)
 try:
  with (out/(name+'.log')).open('x') as f:r=subprocess.run(cmd,cwd=root,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=1500)
  if r.returncode:raise RuntimeError(f'exit {r.returncode}')
  data=json.loads((out/(name+'.json')).read_text());assert data['status']=='complete'
  if graph:
   log=(out/(name+'.log')).read_text();assert 'Graph capturing finished' in log, 'No graph capture completion'
  job.update(status='complete',end=time.time());save();print('DONE',name,flush=True)
 except Exception as e:
  job.update(status='failed',error=repr(e));s['status']='failed';save();raise
s['status']='complete';save();print('MATCHED_COMPLETE',flush=True)
