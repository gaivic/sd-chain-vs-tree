"""Pinned-engine exploratory benchmark; no GPU use without --execute.

Timing is warm offline generation, not an HTTP serving benchmark. Correctness
is unresolved. Per-request scheduler acceptance counters are pre-stop-clipping.
"""
import argparse
from collections import Counter
from dataclasses import asdict, is_dataclass
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import threading
import time

from gpu_smoke import PROMPTS, engine_config
from prepare_patch import PIN, check_checkout


def distribution(values):
    values = sorted(v for v in values if v is not None)
    if not values:
        return None
    def q(p):
        x = (len(values)-1)*p
        i = int(x)
        return values[i] + (values[min(i+1,len(values)-1)]-values[i])*(x-i)
    return dict(n=len(values), mean=statistics.mean(values), median=q(.5),
                p95=q(.95), min=values[0], max=values[-1])


def summarize(rows, wall_seconds):
    accepted = proposed = verified = steps = 0
    hist = Counter()
    complete = bool(rows) and all(r['spec'] is not None for r in rows)
    if complete:
        for r in rows:
            s = r['spec']
            accepted += s['num_accepted_draft_tokens']
            proposed += s['num_draft_tokens']
            verified += s['num_verified_draft_tokens']
            steps += s['num_spec_steps']
            hist.update({i:n for i,n in enumerate(s['acceptance_histogram'])})
            assert sum(s['acceptance_histogram']) == s['num_spec_steps']
            assert sum(i*n for i,n in enumerate(s['acceptance_histogram'])) == s['num_accepted_draft_tokens']
            assert 0 <= s['num_accepted_draft_tokens'] <= s['num_verified_draft_tokens'] <= s['num_draft_tokens']
    tokens = sum(len(r['token_ids']) for r in rows)
    acceptance = None if not complete else dict(
        request_events=steps, accepted_draft_tokens=accepted,
        proposed_draft_tokens=proposed, verified_draft_nodes=verified,
        accepted_drafts_per_event=accepted/steps if steps else None,
        mean_acceptance_length_including_bonus=1+accepted/steps if steps else None,
        accepted_over_proposed=accepted/proposed if proposed else None,
        accepted_over_verified=accepted/verified if verified else None,
        verified_draft_nodes_per_accepted=verified/accepted if accepted else None,
        zero_accept_event_fraction=hist[0]/steps if steps else None,
        acceptance_histogram=dict(sorted(hist.items())))
    return dict(requests=len(rows), output_tokens=tokens, generation_wall_s=wall_seconds,
                output_tokens_per_s=tokens/wall_seconds if wall_seconds else None,
                acceptance=acceptance,
                ttft_ms=distribution([r['ttft_ms'] for r in rows]),
                decode_ms=distribution([r['decode_ms'] for r in rows]),
                request_mean_tpot_ms=distribution([r['mean_tpot_ms'] for r in rows]),
                preemptions=sum(r['preemptions'] or 0 for r in rows),
                timing_missing_requests=sum(r['decode_ms'] is None for r in rows))


def result_row(result, index):
    out = result.outputs[0]
    metrics = result.metrics
    spec = getattr(out, 'spec_decode_metrics', None)
    if spec is not None:
        spec = spec.to_dict()
    first = getattr(metrics, 'first_token_ts', 0)
    last = getattr(metrics, 'last_token_ts', 0)
    decode_ms = (last-first)*1000 if first > 0 and last >= first else None
    return dict(prompt_index=index, request_id=result.request_id,
                token_ids=list(out.token_ids), text=out.text,
                finish_reason=out.finish_reason, spec=spec,
                raw_timing=asdict(metrics) if is_dataclass(metrics) else None,
                ttft_ms=metrics.first_token_latency*1000 if metrics is not None and first > 0 else None,
                decode_ms=decode_ms,
                mean_tpot_ms=decode_ms/(len(out.token_ids)-1)
                    if decode_ms is not None and len(out.token_ids)>1 else None,
                preemptions=getattr(metrics, 'num_preemptions', None))


class DeviceSamples:
    """NVML device-wide samples; not an exact peak or HBM bandwidth measure."""
    def __init__(self):
        self.stop_event = threading.Event()
        self.samples = []
        self.error = None
        self.thread = None
    def start(self):
        try:
            import pynvml as nv
            nv.nvmlInit()
            # This benchmark is TP1 on a dedicated, single-device Pod.
            if nv.nvmlDeviceGetCount() != 1:
                raise RuntimeError('NVML sampler requires a single physical GPU')
            self.nv = nv
            self.handle = nv.nvmlDeviceGetHandleByIndex(0)
            self.thread = threading.Thread(target=self.run, daemon=True)
            self.thread.start()
        except Exception as e:
            self.error = str(e)
    def run(self):
        try:
            while not self.stop_event.is_set():
                mem = self.nv.nvmlDeviceGetMemoryInfo(self.handle)
                util = self.nv.nvmlDeviceGetUtilizationRates(self.handle)
                self.samples.append(dict(t=time.perf_counter(), used_mib=mem.used/2**20,
                                         gpu_util_percent=util.gpu))
                self.stop_event.wait(.2)
        except Exception as e:
            self.error = str(e)
    def finish(self):
        self.stop_event.set()
        if self.thread:
            self.thread.join(timeout=2)
        return dict(samples=self.samples, error=self.error,
                    sampled_peak_device_used_mib=max((s['used_mib'] for s in self.samples),default=None),
                    scope='whole GPU; 200ms sampling; includes reserved KV; not exact peak or bandwidth')


def write_result(path, report):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(report, indent=2)+'\n')
    temp.replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--arm', required=True, choices=['ar','chain','pctree'])
    p.add_argument('--batch-size', type=int, choices=[1,8], required=True)
    p.add_argument('--nodes', type=int, choices=[8,16,32], default=32)
    p.add_argument('--max-tokens', type=int, default=256)
    p.add_argument('--repeats', type=int, default=3)
    p.add_argument('--fixed-length', action='store_true', help='Ignore EOS for a fixed-work diagnostic; not answer-quality evaluation')
    p.add_argument('--checkout', type=Path)
    p.add_argument('--output', type=Path)
    p.add_argument('--execute', action='store_true')
    a = p.parse_args()
    if not 2 <= a.max_tokens <= 512 or not 1 <= a.repeats <= 20:
        p.error('max-tokens must be 2..512; repeats 1..20')
    config = engine_config(a)
    # Keep the prefill scheduling ceiling fixed across batch settings.
    config.update(max_num_batched_tokens=2048,
                  per_request_spec_decode_metrics='none' if a.arm == 'ar' else 'detailed')
    # Prefer the pinned offline cache, avoiding model-registry network lookups.
    hub = Path(os.environ.get('HF_HOME','/workspace/hf_cache'))/'hub'
    for obj in [config] + ([config['speculative_config']] if a.arm!='ar' else []):
        snapshot = hub/('models--'+obj['model'].replace('/','--'))/'snapshots'/obj['revision']
        if snapshot.exists():
            obj['model'] = str(snapshot)
    report = dict(kind='exploratory_offline_benchmark', status='plan', arm=a.arm,
                  batch_size=a.batch_size, nodes=a.nodes if a.arm=='pctree' else None,
                  repeats=a.repeats, max_tokens=a.max_tokens, fixed_length=a.fixed_length,
                  engine_config=config, vllm_base_commit=PIN, correctness='unresolved',
                  unique_prompts=8, trace_enabled=False, runs=[],
                  limitations=[
                      'Not HTTP serving or a high-load result; 8 prompts repeated.',
                      'Eager mode; no CUDA graphs; timing includes normal engine instrumentation.',
                      'Acceptance counts are scheduler pre-stop-clipping counts, not exact delivered-token counts.',
                      'Tree acceptance ratio measures node utilization; branches inflate its denominator.',
                      'TPOT is request mean decode time per token, not token-level ITL p95.',
                      'No isolated GPU kernel timing for draft/build/verify/KV or HBM bandwidth.',
                      'Same prompts and weights, but different outputs remain possible; correctness unresolved.',
                      'Environment reuses existing compiled extensions, not a clean pinned wheel.'])
    if not a.execute:
        print(json.dumps(report,indent=2)); return
    if a.checkout is None or a.output is None:
        p.error('--execute requires --checkout and --output')
    if a.output.exists():
        p.error('output exists; choose a new filename')
    if set(check_checkout(a.checkout).values()) != {'patched'}:
        p.error('expected patched pinned checkout')
    head = subprocess.check_output(['git','-C',str(a.checkout),'rev-parse','HEAD'],text=True).strip()
    if head != PIN:
        p.error('unexpected vLLM base commit')
    # Must occur before spawning any vLLM worker. No per-event CPU copy/file I/O.
    report['removed_trace_env'] = os.environ.pop('PCTREE_TRACE_FILE', None)
    import torch
    import vllm
    from vllm import LLM, SamplingParams
    from vllm.v1.worker.gpu.spec_decode.dspark import tree_builder
    if not Path(tree_builder.__file__).resolve().is_relative_to(a.checkout.resolve()):
        raise RuntimeError('wrong vLLM imported')
    report['environment'] = dict(torch=torch.__version__,vllm=vllm.__version__,
        batch_invariant=os.environ.get('VLLM_BATCH_INVARIANT','0'),
        pythonpath=os.environ.get('PYTHONPATH'),
        gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version','--format=csv,noheader'],text=True).strip())
    a.output.parent.mkdir(parents=True,exist_ok=True)
    report['status']='initializing'; write_result(a.output,report)
    start=time.perf_counter()
    try:
        engine=LLM(**config)
    except Exception as exc:
        report['status']='failed'
        report['error']=str(exc)
        write_result(a.output,report)
        raise
    report['engine_init_s']=time.perf_counter()-start
    tokenizer=engine.get_tokenizer()
    prompts=[tokenizer.apply_chat_template([{'role':'user','content':x}],tokenize=False,
                add_generation_prompt=True,enable_thinking=False) for x in PROMPTS]
    report['prompts']=[dict(index=i,text=PROMPTS[i],rendered_sha256=hashlib.sha256(x.encode()).hexdigest(),
                            prompt_tokens=len(tokenizer.encode(x,add_special_tokens=False))) for i,x in enumerate(prompts)]
    params=SamplingParams(temperature=0,seed=4776,max_tokens=a.max_tokens,ignore_eos=a.fixed_length)
    def generate_pass():
        rows=[]; elapsed=0
        for begin in range(0,len(prompts),a.batch_size):
            started=time.perf_counter()
            outputs=engine.generate(prompts[begin:begin+a.batch_size],params,use_tqdm=False)
            elapsed+=time.perf_counter()-started
            # Serialization excluded from generate() wall time.
            rows.extend(result_row(o,begin+j) for j,o in enumerate(outputs))
        return rows,elapsed
    print('WARMUP: one complete pass, excluded from timings',flush=True)
    _,report['warmup_generation_s']=generate_pass()
    report['status']='measuring'; write_result(a.output,report)
    for repeat in range(a.repeats):
        monitor=DeviceSamples();monitor.start()
        try:
            rows,elapsed=generate_pass()
        finally:
            device=monitor.finish()
        summary=summarize(rows,elapsed)
        if a.arm!='ar' and summary['acceptance'] is None:
            report.setdefault('warnings',[]).append('Missing per-request acceptance metrics; do not compare acceptance')
        run=dict(repeat=repeat,summary=summary,requests=rows,device=device)
        report['runs'].append(run);write_result(a.output,report)
        print(json.dumps(dict(repeat=repeat,summary=summary)),flush=True)
    report['status']='complete'
    report['between_repeat_tokens_per_s']=distribution([r['summary']['output_tokens_per_s'] for r in report['runs']])
    write_result(a.output,report)
    print('BENCHMARK_COMPLETE '+str(a.output),flush=True)


if __name__=='__main__':
    main()
