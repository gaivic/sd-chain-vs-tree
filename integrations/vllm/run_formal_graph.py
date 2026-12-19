"""Resumable H100 Graph experiment queue. Never manages Pod lifecycle."""
import argparse,json,os,subprocess,time,datetime,hashlib
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--execute',action='store_true');p.add_argument('--root',type=Path,default=Path.cwd());p.add_argument('--wait-pid',type=int);p.add_argument('--priority-profiling',action='store_true');a=p.parse_args()
root=a.root.resolve();out=root/'run/h100-graph-v2';out.mkdir(parents=True,exist_ok=True)
py='/workspace/slo-spark/.venv/bin/python';deadline=datetime.datetime.fromisoformat('2026-12-18T13:00:00+00:00').timestamp()
env=os.environ.copy();env.update(PYTHONPATH=str(root/'vllm')+':'+str(root/'src'),HF_HOME='/workspace/hf_cache',HF_HUB_OFFLINE='1',OMP_NUM_THREADS='8',PYTHONUNBUFFERED='1',VLLM_NO_USAGE_STATS='1',VLLM_BATCH_INVARIANT='0',SLO_COMPONENT_PROFILE='0')
for key in ['PCTREE_TRACE_FILE','SLO_LOGIT_TRACE_FILE','SLO_PROFILE_EVENTS']:env.pop(key,None)
jobs=[]
def add(label,arm,n,cs,reps=3,tokens=256,corpus=True,context=0,graph=True,profile=False):
 cmd=[py,'integrations/vllm/h100_sweep.py','--execute','--arm',arm,'--nodes',str(n),'--engine-capacity','64','--concurrencies',*map(str,cs),'--request-cycles','1' if corpus else '2','--warmup-cycles','1' if corpus else '2','--max-tokens',str(tokens),'--repeats',str(reps),'--max-batched-tokens','4096','--max-model-len',str(max(4096,context+tokens)),'--checkout',str(root/'vllm'),'--output',str(out/(label+'.json'))]
 if corpus:cmd+=['--workload',str(out/'workload-240.json')]
 if context:cmd+=['--context-tokens',str(context)]
 if graph:cmd+=['--cuda-graph']
 if profile:cmd+=['--profiler','cuda'];cmd=['nsys','profile','--trace=cuda,nvtx,osrt','--sample=none','--cpuctxsw=none','--kill=none','--output='+str(out/label),*cmd]
 jobs.append(dict(label=label,command=cmd,status='pending',graph=graph,arm=arm,profile=profile))
# A second bounded gate covers maximum budget and highest concurrency.
add('gate-tree48-c1-c64','pctree',48,[1,64],reps=1,tokens=32,corpus=False)
for arm,n in [('chain',8),('pctree',8),('pctree',16),('pctree',24),('pctree',32),('pctree',48),('ar',8)]:
 add(f'exp1-{arm}{n if arm=="pctree" else ""}',arm,n,[1,2,4,8,16,32,64])
# Graph v eager: matched short configurations, deliberately outside primary table.
for arm,n in [('chain',8),('pctree',8),('pctree',32)]:
 for graph in [False,True]:add(f'exp3c-{arm}{n}-'+('graph' if graph else 'eager'),arm,n,[1,16],tokens=64,corpus=False,graph=graph)
# Controlled context sensitivity; task-specific natural-context summaries come from exp1.
for context in [512,2048,8192,16384]:
 for arm,n in [('chain',8),('pctree',8),('pctree',32)]:add(f'exp4-ctx{context}-{arm}{n}',arm,n,[1,8,32],tokens=64,context=context)
# Profiling kept separate; component coverage requires manual trace validation.
for arm,n in [('chain',8),('pctree',8),('pctree',32)]:
 for c in [1,8,16,32]:add(f'exp2-profile-{arm}{n}-c{c}',arm,n,[c],reps=1,tokens=32,corpus=False,profile=True)
if a.priority_profiling:jobs.sort(key=lambda j:0 if j['profile'] else 1)
manifest=dict(status='plan',jobs=jobs,remaining_engineering=['Exp3B matched-prefix verification microbenchmark','Graph replay component attribution validation','AR equivalence investigation remains correctness limitation'],hard_stop_utc='2026-12-18T13:00:00Z')
state=out/'formal-state.json'
def save():
 tmp=state.with_suffix('.tmp');tmp.write_text(json.dumps(manifest,indent=2));tmp.replace(state)
if not a.execute:print(json.dumps(manifest,indent=2));raise SystemExit
if a.wait_pid:
 while Path(f'/proc/{a.wait_pid}/stat').exists():
  if Path(f'/proc/{a.wait_pid}/stat').read_text().split()[2]=='Z':break
  if time.time()>deadline-600:manifest['status']='deadline_pending';save();raise SystemExit
  time.sleep(5)
if state.exists():
 prior=json.loads(state.read_text())
 (out/('formal-state-before-resume-'+str(int(time.time()))+'.json')).write_text(json.dumps(prior,indent=2))
 for job in jobs:
  old=next((x for x in prior['jobs'] if x['label']==job['label']),None)
  if old and old['status'] in ['complete','previous_complete']:job.update(old)
save()
gate=json.loads((out/'tree8-gate.json').read_text());log=(out/'tree8-gate.log').read_text()
assert gate['status']=='complete' and len(gate['runs'])==2
assert 'Graph capturing finished' in log and 'Capturing dspark CUDA graphs (FULL)' in log
manifest['status']='running';save()
for job in jobs:
 # Reserve a stop/retrieval margin. Preserve pending jobs across the hard stop.
 if time.time()>deadline-1200:manifest['status']='deadline_pending';save();break
 target=out/(job['label']+'.json');logpath=out/(job['label']+'.log')
 if target.exists():
  data=json.loads(target.read_text())
  if data.get('status')=='complete':job['status']='previous_complete';save();continue
  raise RuntimeError('Incomplete prior job requires explicit review: '+str(target))
 job.update(status='running',started=time.time());save();print('START',job['label'],flush=True)
 try:
  with logpath.open('x') as f:
   rc=subprocess.run(job['command'],cwd=root,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=max(1,min(2400,deadline-time.time()-180))).returncode
  if rc:raise RuntimeError(f'exit {rc}')
  data=json.loads(target.read_text());assert data['status']=='complete'
  log=logpath.read_text()
  if job['graph']:
   assert 'Graph capturing finished' in log
   if job['arm']!='ar':assert 'Capturing dspark CUDA graphs (FULL)' in log
  job.update(status='complete',finished=time.time(),sha256=hashlib.sha256(target.read_bytes()).hexdigest());save();print('DONE',job['label'],flush=True)
 except Exception as e:
  job.update(status='failed',error=repr(e));manifest['status']='failed';save();raise
else:manifest['status']='queue_complete_remaining_engineering';save()
