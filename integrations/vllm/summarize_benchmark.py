"""Build an exploratory comparison from benchmark.py JSON files (CPU only)."""
import argparse
import json
from pathlib import Path
from benchmark import summarize, distribution


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory',type=Path)
    a=p.parse_args()
    rows=[]; signatures=set()
    for path in sorted(a.directory.glob('*.json')):
        d=json.loads(path.read_text())
        if not isinstance(d,dict) or d.get('kind')!='exploratory_offline_benchmark': continue
        if d.get('status')!='complete':
            print('SKIP incomplete:',path.name);continue
        c=d['engine_config']
        signatures.add(json.dumps(dict(max_tokens=d['max_tokens'],fixed_length=d['fixed_length'],
            prompts=[p['rendered_sha256'] for p in d['prompts']],
            max_model_len=c['max_model_len'],max_num_batched_tokens=c['max_num_batched_tokens'],
            dtype=c['dtype'],attention=c['attention_config'],eager=c['enforce_eager'],
            prefix_cache=c['enable_prefix_caching'],gpu_memory=c['gpu_memory_utilization'],
            gpu=d['environment']['gpu'],torch=d['environment']['torch'],
            invariant=d['environment']['batch_invariant'],base=d['vllm_base_commit']),sort_keys=True))
        s=summarize([q for r in d['runs'] for q in r['requests']],sum(r['summary']['generation_wall_s'] for r in d['runs']))
        s.update(arm=d['arm'],batch=d['batch_size'],nodes=d['nodes'],file=path.name,
                 repeat_throughput=distribution([r['summary']['output_tokens_per_s'] for r in d['runs']]),
                 sampled_peak_device_used_mib=max((r['device']['sampled_peak_device_used_mib'] for r in d['runs'] if r['device']['sampled_peak_device_used_mib'] is not None),default=None))
        rows.append(s)
    if len(signatures)>1:
        raise SystemExit('Incompatible workload/runtime settings: split into separate comparison directories')
    def f(v):return 'N/A' if v is None else f'{v:.3f}'
    lines=['# DSpark chain / PCTree exploratory comparison',
        '', 'Correctness remains unresolved. Warm offline eager runs; not HTTP serving or final performance claims.',
        '', '| Arm | Batch | N | Drafts/event | τ incl. bonus | Accept/verified | Output tok/s | Decode ms p50 | Mean TPOT ms p50 | TTFT ms p50 | Sampled GPU MiB |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for s in sorted(rows,key=lambda x:(x['batch'],x['arm'])):
        ac=s['acceptance'] or {}
        cells=[s['arm'],str(s['batch']),str(s['nodes'] or '—'),
            f(ac.get('accepted_drafts_per_event')),f(ac.get('mean_acceptance_length_including_bonus')),
            f(ac.get('accepted_over_verified')),f(s['output_tokens_per_s']),
            f((s['decode_ms'] or {}).get('median')),f((s['request_mean_tpot_ms'] or {}).get('median')),
            f((s['ttft_ms'] or {}).get('median')),f(s['sampled_peak_device_used_mib'])]
        lines.append('| '+' | '.join(cells)+' |')
    lines+=['', 'Rates are ratios (0..1). Tree rate is candidate-node utilization, not probability of a single-path token being correct.',
            'Request-event counts are not batch forward counts. Scheduler acceptance is pre-EOS/length clipping.',
            'p95 and per-repeat variability, acceptance histogram, preemptions, and raw request metrics are in comparison.json.',
            'No isolated draft/build/verify/KV timings or measured HBM bandwidth are available in this first pass.']
    (a.directory/'comparison.json').write_text(json.dumps(rows,indent=2)+'\n')
    (a.directory/'comparison.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines))

if __name__=='__main__':main()
