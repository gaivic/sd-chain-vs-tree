"""Opt-in NVTX + CUDA-event instrumentation. Disabled returns original functions.
Nested ranges are inclusive and MUST NOT be added together as a latency decomposition.
Event flushing synchronizes; profiling runs are excluded from benchmark comparisons.
"""
import atexit,functools,json,os,time
ENABLED=os.environ.get('SLO_COMPONENT_PROFILE')=='1'
_pending=[]
_depth=0

def flush():
 if not _pending:return
 import torch
 torch.cuda.synchronize()
 rows=[]
 for name,start,end,cpu_ms in _pending:
  rows.append(dict(name=name,gpu_elapsed_ms=start.elapsed_time(end),cpu_elapsed_ms=cpu_ms,inclusive=True))
 path=os.environ.get('SLO_PROFILE_EVENTS')
 if path:
  with open(path+'.'+str(os.getpid())+'.jsonl','a') as f:
   for row in rows:f.write(json.dumps(row)+'\n')
 _pending.clear()

if ENABLED:atexit.register(flush)

def profile(label,gpu=True):
 def decorate(fn):
  if not ENABLED:return fn
  @functools.wraps(fn)
  def wrapped(*args,**kwargs):
   global _depth
   import torch
   name=label
   if label=='runner.step' and len(args)>1:
    scheduled=getattr(args[1],'num_scheduled_tokens',{})
    if isinstance(scheduled,dict):name+=f' reqs={len(scheduled)} tokens={sum(scheduled.values())}'
   active_path=os.environ.get('SLO_PROFILE_EVENTS','')+'.active'
   if os.path.exists(active_path):name='measured/'+name
   use_events=gpu and os.path.exists(active_path) and torch.cuda.is_initialized() and not torch.cuda.is_current_stream_capturing()
   start=end=None
   if use_events:start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True);start.record()
   begin=time.perf_counter();_depth+=1
   torch.cuda.nvtx.range_push(name)
   try:
    with torch.profiler.record_function(name):return fn(*args,**kwargs)
   finally:
    torch.cuda.nvtx.range_pop();cpu_ms=(time.perf_counter()-begin)*1000;_depth-=1
    if use_events:
     end.record();_pending.append((name,start,end,cpu_ms))
    if _depth==0 and len(_pending)>=512:flush()
  return wrapped
 return decorate
