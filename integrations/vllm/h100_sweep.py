"""Closed-loop AsyncLLM workload. Default plan-only; real GPU requires --execute.

Configurable fixed engine capacity. Client concurrency limits submitted
in-flight requests; each completion admits another. No HTTP or arrival-rate claim.
"""
import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import time

from benchmark import DeviceSamples, result_row, summarize, distribution, write_result
from gpu_smoke import engine_config
from prepare_patch import PIN, check_checkout


def workload():
    return json.loads((Path(__file__).parent/'validation/prompts.json').read_text())


def parse():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--arm',choices=['ar','chain','pctree'],required=True)
    p.add_argument('--nodes',type=int,choices=[8,16,24,32,48],default=32)
    p.add_argument('--workload',type=Path,help='Versioned JSON with items[].prompt')
    p.add_argument('--dataset',choices=['all','gsm8k','humaneval','alpaca'],default='all')
    p.add_argument('--context-tokens',type=int,default=0,help='Controlled synthetic context length after chat template; zero uses natural prompt')
    p.add_argument('--max-batched-tokens',type=int,default=4096)
    p.add_argument('--max-model-len',type=int,default=2048)
    p.add_argument('--max-tokens',type=int,default=256)
    p.add_argument('--repeats',type=int,default=3)
    p.add_argument('--concurrencies',type=int,nargs='+',default=[1,4,8,16])
    p.add_argument('--checkout',type=Path)
    p.add_argument('--output',type=Path)
    p.add_argument('--execute',action='store_true')
    p.add_argument('--engine-capacity',type=int,default=32)
    p.add_argument('--request-cycles',type=int,default=4)
    p.add_argument('--warmup-cycles',type=int,default=1)
    p.add_argument('--repeat-offset',type=int,default=0)
    p.add_argument('--profiler',choices=['none','cuda','torch'],default='none')
    p.add_argument('--cuda-graph',action='store_true',help='Enable full decode CUDA graphs; verify capture before accepting results')
    p.add_argument('--profiler-dir',type=str,default='')
    a=p.parse_args()
    if not 1<=a.repeats<=10 or not 1<=a.max_tokens<=512 or any(c not in [1,2,4,8,16,32,64] or c>a.engine_capacity for c in a.concurrencies):
        p.error('invalid workload bound')
    if not 1<=a.request_cycles<=32 or not 1<=a.warmup_cycles<=8: p.error('invalid request cycles')
    a.batch_size=a.engine_capacity
    return a


async def run(a):
    config=engine_config(a)
    if a.cuda_graph:
        config['enforce_eager']=False
        # Isolate decode graph replay from torch.compile/fusion changes.
        config['compilation_config']={'mode':0,'cudagraph_mode':'FULL_DECODE_ONLY',
            'cudagraph_capture_sizes':[r*(a.nodes if a.arm=='pctree' else 8 if a.arm=='chain' else 1) for r in [1,2,4,8,16,32,64] if r<=a.engine_capacity]}
    config.update(max_model_len=a.max_model_len,max_num_batched_tokens=a.max_batched_tokens,
                  per_request_spec_decode_metrics='none' if a.arm=='ar' else 'detailed')
    if a.profiler!='none':
        os.environ['SLO_COMPONENT_PROFILE']='1'
        os.environ['SLO_PROFILE_EVENTS']=str(a.output)+'.component-events'
        # Nsight follows exec/spawn workers; default fork workers were not captured.
        os.environ['VLLM_WORKER_MULTIPROC_METHOD']='spawn'
        config['profiler_config']={'profiler':a.profiler}
        if a.profiler=='torch':config['profiler_config'].update(torch_profiler_dir=a.profiler_dir,torch_profiler_with_stack=False)
    hub=Path(os.environ.get('HF_HOME','/workspace/hf_cache'))/'hub'
    for obj in [config]+([config['speculative_config']] if a.arm!='ar' else []):
        snapshot=hub/('models--'+obj['model'].replace('/','--'))/'snapshots'/obj['revision']
        if snapshot.exists():obj['model']=str(snapshot)
    corpus=json.loads(a.workload.read_text()) if a.workload else None
    entries=[x for x in corpus['items'] if a.dataset=='all' or x['dataset']==a.dataset] if corpus else None
    texts=[x['prompt'] for x in entries] if entries is not None else workload()
    if len(texts)*a.request_cycles<max(a.concurrencies) or len(texts)*a.warmup_cycles<max(a.concurrencies):
        raise ValueError('insufficient requests for requested concurrency')
    report=dict(kind='h100_closed_loop_sweep',status='plan',arm=a.arm,nodes=a.nodes if a.arm=='pctree' else None,
                concurrency_values=a.concurrencies,engine_config=config,prompts=texts,
                max_tokens=a.max_tokens,ignore_eos=False,repeats=a.repeats,runs=[],
                unique_prompts=len(texts),correctness='PCTree exact AR equivalence unresolved; exploratory timing, see audit and kernel tests',
                source_commit=PIN,engine_max_num_seqs=a.engine_capacity,request_cycles=a.request_cycles,warmup_cycles=a.warmup_cycles,profiler=a.profiler,
                limitations=['Closed-loop engine test, not HTTP or Poisson arrivals.',
                  f'Natural EOS with {a.max_tokens}-token cap; completions may be censored.',
                  f"CUDA Graph enabled={a.cuda_graph}; per-request metrics and Python overhead remain.",
                  'Short finite corpus; no claim of statistically reliable tail SLOs.',
                  'Client concurrency includes waiting requests; actual scheduler batch can differ.',
                  'No measured HBM bandwidth or kernel cost decomposition.',
                  'Existing compiled extensions reused; not a clean rebuilt wheel.',
                  'Client wall time includes streaming and Python metrics collection.'])
    report['workload_provenance']=dict(sources=corpus['sources'],items=entries) if corpus else None
    report['context_tokens']=a.context_tokens
    if not a.execute:
        print(json.dumps(report,indent=2));return
    if a.output is None or a.checkout is None or a.output.exists():
        raise ValueError('new output filename and checkout required')
    if set(check_checkout(a.checkout).values())!={'patched'}:
        raise ValueError('PCTree source mismatch')
    head=subprocess.check_output(['git','-C',str(a.checkout),'rev-parse','HEAD'],text=True).strip()
    if head!=PIN:raise ValueError('vLLM commit mismatch')
    for key in ['PCTREE_TRACE_FILE','SLO_LOGIT_TRACE_FILE']:
        os.environ.pop(key,None)
    import torch,vllm
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.v1.engine.async_llm import AsyncLLM
    from vllm import SamplingParams
    from vllm.v1.worker.gpu.spec_decode.dspark import tree_builder
    if not Path(tree_builder.__file__).resolve().is_relative_to(a.checkout.resolve()):
        raise ValueError('wrong import root')
    report['environment']=dict(torch=torch.__version__,vllm=vllm.__version__,
                batch_invariant=os.environ.get('VLLM_BATCH_INVARIANT','0'),
                gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version','--format=csv,noheader'],text=True).strip())
    a.output.parent.mkdir(parents=True,exist_ok=True)
    report['status']='initializing';write_result(a.output,report)
    engine=None
    try:
        started=time.perf_counter()
        engine=AsyncLLM.from_engine_args(AsyncEngineArgs(**config))
        report['engine_init_s']=time.perf_counter()-started
        tokenizer=engine.renderer.tokenizer
        prompts=[tokenizer.apply_chat_template([{'role':'user','content':s}],tokenize=False,
                    add_generation_prompt=True,enable_thinking=False) for s in texts]
        ids=[tokenizer.encode(s,add_special_tokens=False) for s in prompts]
        if a.context_tokens:
            if a.context_tokens+a.max_tokens>a.max_model_len:raise ValueError('context plus output exceeds model length')
            filler=tokenizer.encode('Reference material: The following is neutral background text. ',add_special_tokens=False)
            ids=[(filler*((a.context_tokens-len(x)+len(filler)-1)//len(filler)))[:a.context_tokens-len(x)]+x if len(x)<=a.context_tokens else x[-a.context_tokens:] for x in ids]
            assert all(len(x)==a.context_tokens for x in ids)
        if max(map(len,ids))+a.max_tokens>a.max_model_len:raise ValueError('natural prompt exceeds model length')
        report['input_token_hashes']=[hashlib.sha256(json.dumps(x).encode()).hexdigest() for x in ids]
        report['prompt_hashes']=[hashlib.sha256(s.encode()).hexdigest() for s in prompts]
        report['prompt_token_counts']=list(map(len,ids))
        params=SamplingParams(temperature=0,seed=4776,max_tokens=a.max_tokens,ignore_eos=False)
        async def trial(concurrency,repeat,warmup=False):
            sem=asyncio.Semaphore(concurrency)
            cycles=a.warmup_cycles if warmup else a.request_cycles
            order=list(range(len(ids)*cycles));random.Random(4776+repeat).shuffle(order)
            events=[];inflight=0;rows=[]
            start=0.0
            async def request(index):
                nonlocal inflight
                async with sem:
                    begin=time.perf_counter();inflight+=1
                    events.append(dict(t=begin-start,inflight=inflight,event='admit',prompt_index=index))
                    last=None;first=None;chunks=[];previous_tokens=0
                    try:
                        async for output in engine.generate({'prompt_token_ids':ids[index%len(ids)]},params,
                            request_id=f'{a.arm}-{a.nodes}-{concurrency}-{repeat}-{warmup}-{index}'):
                            now=time.perf_counter();last=output
                            count=len(output.outputs[0].token_ids)
                            if count>previous_tokens:
                                if first is None:first=now
                                chunks.append(dict(t=now-begin,new_tokens=count-previous_tokens))
                                previous_tokens=count
                        if last is None or not last.finished:raise RuntimeError('missing final output')
                        end=time.perf_counter()
                        row=result_row(last,index)
                        row.update(source_prompt_index=index%len(ids),client_start_s=begin-start,client_finish_s=end-start,
                                   client_e2e_ms=(end-begin)*1000,
                                   client_ttft_ms=(first-begin)*1000 if first else None,
                                   delivery_chunks=chunks)
                        rows.append(row)
                    finally:
                        inflight-=1;events.append(dict(t=time.perf_counter()-start,inflight=inflight,event='complete',prompt_index=index))
            monitor=DeviceSamples()
            if not warmup:monitor.start()
            start=time.perf_counter()
            try:
                await asyncio.gather(*(request(i) for i in order))
                wall=time.perf_counter()-start
            finally:
                device=monitor.finish() if not warmup else None
            rows.sort(key=lambda x:x['prompt_index'])
            summary=summarize(rows,wall)
            summary.update(client_e2e_ms=distribution([r['client_e2e_ms'] for r in rows]),
                           client_ttft_ms=distribution([r['client_ttft_ms'] for r in rows]),
                           observed_max_inflight=max(e['inflight'] for e in events),
                           mean_inflight=sum(e['inflight']*(n['t']-e['t']) for e,n in zip(events,events[1:]))/wall,
                           eos_finished=sum(r['finish_reason']=='stop' for r in rows),
                           length_capped=sum(r['finish_reason']=='length' for r in rows))
            admits=[e['t'] for e in events if e['event']=='admit']
            lo=admits[concurrency-1];hi=admits[-1]
            steady_tokens=sum(ch['new_tokens'] for r in rows for ch in r['delivery_chunks'] if lo<=r['client_start_s']+ch['t']<hi)
            summary['backlog_window']=dict(start_s=lo,end_s=hi,output_tokens=steady_tokens,output_tokens_per_s=steady_tokens/(hi-lo) if hi>lo else None,
                definition='After Cth admission until final admission; delivery-chunk timestamps; excludes initial fill and final drain.')
            if summary['observed_max_inflight']!=concurrency:raise RuntimeError('client concurrency not reached')
            if a.arm!='ar' and summary['acceptance'] is None:raise RuntimeError('acceptance metrics missing')
            if summary['timing_missing_requests']:raise RuntimeError('request timing missing')
            return dict(concurrency=concurrency,repeat=repeat,summary=summary,requests=rows,
                        inflight_events=events,device=device)
        # Warm every requested client-concurrency shape before any measurement.
        report['status']='warming';write_result(a.output,report)
        for c in a.concurrencies:
            print(f'WARMUP c={c}',flush=True);await trial(c,-1,True)
        report['status']='measuring';write_result(a.output,report)
        if a.profiler!='none':
            if os.environ.get('SLO_PROFILE_EVENTS'):Path('/tmp/'+Path(os.environ['SLO_PROFILE_EVENTS']).name+'.active').touch()
            await engine.start_profile()
        for repeat in range(a.repeat_offset,a.repeat_offset+a.repeats):
            order=list(a.concurrencies)
            random.Random(123+repeat).shuffle(order)
            for c in order:
                print(f'START c={c} repeat={repeat}',flush=True)
                r=await trial(c,repeat)
                report['runs'].append(r);write_result(a.output,report)
                print(json.dumps(dict(concurrency=c,repeat=repeat,summary=r['summary'])),flush=True)
        if a.profiler!='none':
            await engine.stop_profile()
            if os.environ.get('SLO_PROFILE_EVENTS'):Path('/tmp/'+Path(os.environ['SLO_PROFILE_EVENTS']).name+'.active').unlink(missing_ok=True)
        report['status']='complete';write_result(a.output,report)
        print('SWEEP_COMPLETE',flush=True)
    except Exception as e:
        report['status']='failed';report['error']=repr(e);write_result(a.output,report);raise
    finally:
        if engine is not None:engine.shutdown(timeout=60 if a.profiler!='none' else None)


if __name__=='__main__':asyncio.run(run(parse()))
