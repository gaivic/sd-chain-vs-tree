"""Closed-loop AsyncLLM workload. Default plan-only; real GPU requires --execute.

Fixed engine capacity of 16. Client concurrency 1/4/8/16 limits submitted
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
    p.add_argument('--nodes',type=int,choices=[8,16,32],default=32)
    p.add_argument('--max-tokens',type=int,default=256)
    p.add_argument('--repeats',type=int,default=3)
    p.add_argument('--concurrencies',type=int,nargs='+',default=[1,4,8,16])
    p.add_argument('--checkout',type=Path)
    p.add_argument('--output',type=Path)
    p.add_argument('--execute',action='store_true')
    a=p.parse_args()
    if not 1<=a.repeats<=10 or not 1<=a.max_tokens<=512 or any(c not in [1,4,8,16] for c in a.concurrencies):
        p.error('invalid workload bound')
    a.batch_size=16  # fixed engine limit for ALL client concurrencies
    return a


async def run(a):
    config=engine_config(a)
    config.update(max_num_batched_tokens=2048,
                  per_request_spec_decode_metrics='none' if a.arm=='ar' else 'detailed')
    hub=Path(os.environ.get('HF_HOME','/workspace/hf_cache'))/'hub'
    for obj in [config]+([config['speculative_config']] if a.arm!='ar' else []):
        snapshot=hub/('models--'+obj['model'].replace('/','--'))/'snapshots'/obj['revision']
        if snapshot.exists():obj['model']=str(snapshot)
    texts=workload()
    report=dict(kind='closed_loop_sweep',status='plan',arm=a.arm,nodes=a.nodes if a.arm=='pctree' else None,
                concurrency_values=a.concurrencies,engine_config=config,prompts=texts,
                max_tokens=a.max_tokens,ignore_eos=False,repeats=a.repeats,runs=[],
                unique_prompts=len(texts),correctness='PCTree exact AR equivalence unresolved; exploratory timing, see audit and kernel tests',
                source_commit=PIN,engine_max_num_seqs=16,
                limitations=['Closed-loop engine test, not HTTP or Poisson arrivals.',
                  'Natural EOS with 256-token cap; completions may be censored.',
                  'Eager mode and per-request detailed metrics; not fully optimized serving.',
                  'Short finite corpus; no claim of statistically reliable tail SLOs.',
                  'Client concurrency includes waiting requests; actual scheduler batch can differ.',
                  'No measured HBM bandwidth or kernel cost decomposition.',
                  'Existing compiled extensions reused; not a clean rebuilt wheel.',
                  'Client wall time includes streaming and Python metrics collection.'])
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
        report['prompt_hashes']=[hashlib.sha256(s.encode()).hexdigest() for s in prompts]
        report['prompt_token_counts']=list(map(len,ids))
        params=SamplingParams(temperature=0,seed=4776,max_tokens=a.max_tokens,ignore_eos=False)
        async def trial(concurrency,repeat,warmup=False):
            sem=asyncio.Semaphore(concurrency)
            order=list(range(len(ids)));random.Random(4776+repeat).shuffle(order)
            events=[];inflight=0;rows=[]
            start=0.0
            async def request(index):
                nonlocal inflight
                async with sem:
                    begin=time.perf_counter();inflight+=1
                    events.append(dict(t=begin-start,inflight=inflight,event='admit',prompt_index=index))
                    last=None;first=None;chunks=[];previous_tokens=0
                    try:
                        async for output in engine.generate({'prompt_token_ids':ids[index]},params,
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
                        row.update(client_start_s=begin-start,client_finish_s=end-start,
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
        for repeat in range(a.repeats):
            order=list(a.concurrencies)
            random.Random(123+repeat).shuffle(order)
            for c in order:
                print(f'START c={c} repeat={repeat}',flush=True)
                r=await trial(c,repeat)
                report['runs'].append(r);write_result(a.output,report)
                print(json.dumps(dict(concurrency=c,repeat=repeat,summary=r['summary'])),flush=True)
        report['status']='complete';write_result(a.output,report)
        print('SWEEP_COMPLETE',flush=True)
    except Exception as e:
        report['status']='failed';report['error']=repr(e);write_result(a.output,report);raise
    finally:
        if engine is not None:engine.shutdown()


if __name__=='__main__':asyncio.run(run(parse()))
