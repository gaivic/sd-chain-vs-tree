"""CPU-only comparisons of completed invariant, logprob, and closed-loop runs."""
import argparse
import json
from pathlib import Path
from benchmark import summarize, distribution


def divergence(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y),
                min(len(a), len(b)) if len(a) != len(b) else None)


def compare_rows(reference, candidate):
    ref = {r['prompt_index']: r for r in reference}
    details = []
    for row in candidate:
        a, b = ref[row['prompt_index']]['token_ids'], row['token_ids']
        details.append(dict(prompt_index=row['prompt_index'], first_difference=divergence(a, b),
                            reference_length=len(a), candidate_length=len(b)))
    return dict(exact_matches=sum(r['first_difference'] is None for r in details),
                comparisons=len(details), details=details)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory', type=Path)
    args = p.parse_args()
    root = args.directory
    output = dict(invariant={}, audit={}, audit_selection={}, sweep=[], sweep_token_comparisons=[], within_method_token_comparisons=[])
    invariant = {arm: json.loads((root/f'invariant-{arm}-b1.json').read_text())
                 for arm in ['ar', 'chain', 'pctree'] if (root/f'invariant-{arm}-b1.json').exists()}
    if 'ar' in invariant:
        for arm, data in invariant.items():
            output['invariant'][arm] = compare_rows(invariant['ar']['rows'], data['rows'])
    audits = {arm: json.loads((root/f'audit-{arm}.json').read_text())
              for arm in ['ar', 'chain', 'pctree'] if (root/f'audit-{arm}.json').exists()}
    for arm, data in audits.items():
        checked = 0; violations = []
        for row in data['rows']:
            assert len(row['logprobs']) == len(row['token_ids'])
            for pos, (token, probs) in enumerate(zip(row['token_ids'], row['logprobs'])):
                selected = probs[str(token)]['logprob']
                best = max(v['logprob'] for v in probs.values())
                checked += 1
                if selected < best - 1e-6:
                    violations.append(dict(prompt_index=row['prompt_index'], position=pos, selected=selected, best=best))
        output['audit_selection'][arm] = dict(tokens_checked=checked, non_maximal_selections=violations)
        if arm in invariant:
            output['audit_selection'][arm]['versus_no_logprobs_smoke'] = compare_rows(invariant[arm]['rows'], data['rows'])
    if 'ar' in audits:
        for arm, data in audits.items():
            comparison = compare_rows(audits['ar']['rows'], data['rows'])
            for d in comparison['details']:
                i, pos = d['prompt_index'], d['first_difference']
                if pos is None: continue
                ar = next(r for r in audits['ar']['rows'] if r['prompt_index'] == i)
                other = next(r for r in data['rows'] if r['prompt_index'] == i)
                if pos >= min(len(ar['token_ids']), len(other['token_ids'])): continue
                a, b = str(ar['token_ids'][pos]), str(other['token_ids'][pos])
                d.update(ar_token=int(a), candidate_token=int(b), same_prefix=ar['token_ids'][:pos] == other['token_ids'][:pos])
                for name, row in [('ar', ar), ('candidate', other)]:
                    probs = row['logprobs'][pos]
                    d[name+'_top5'] = probs
                    d[name+'_ar_minus_candidate_logprob'] = (probs[a]['logprob']-probs[b]['logprob']) if a in probs and b in probs else None
            output['audit'][arm] = comparison
    sweeps = []
    signatures = set()
    for path in sorted(root.glob('sweep-*.json')):
        data = json.loads(path.read_text())
        if data.get('status') != 'complete': continue
        config = data['engine_config']
        signatures.add(json.dumps(dict(prompts=data['prompt_hashes'], max_tokens=data['max_tokens'],
            eos=data['ignore_eos'], env=data['environment'], source=data['source_commit'],
            seqs=config['max_num_seqs'], batched_tokens=config['max_num_batched_tokens'],
            dtype=config['dtype'], eager=config['enforce_eager'], attention=config['attention_config']), sort_keys=True))
        sweeps.append(data)
        for c in data['concurrency_values']:
            runs = [r for r in data['runs'] if r['concurrency'] == c]
            assert len(runs) == data['repeats']
            assert all(len(r['requests']) == data['unique_prompts'] for r in runs)
            rows = [q for r in runs for q in r['requests']]
            s = summarize(rows, sum(r['summary']['generation_wall_s'] for r in runs))
            s.update(arm=data['arm'], nodes=data['nodes'], concurrency=c, file=path.name,
                repeat_throughput=distribution([r['summary']['output_tokens_per_s'] for r in runs]),
                client_e2e_ms=distribution([r['client_e2e_ms'] for r in rows]),
                length_capped=sum(r['finish_reason']=='length' for r in rows),
                mean_inflight=distribution([r['summary']['mean_inflight'] for r in runs]),
                telemetry_errors=[r['device']['error'] for r in runs if r['device']['error']],
                sampled_peak_device_used_mib=max((r['device']['sampled_peak_device_used_mib'] or 0 for r in runs)))
            output['sweep'].append(s)
    if len(signatures) > 1: raise ValueError('incompatible sweep runtime/workload')
    for data in sweeps:
        own_baseline = next(r for r in data['runs'] if r['concurrency']==1 and r['repeat']==0)['requests']
        for run in data['runs']:
            output['within_method_token_comparisons'].append(dict(arm=data['arm'], nodes=data['nodes'],
                concurrency=run['concurrency'], repeat=run['repeat'],
                **compare_rows(own_baseline, run['requests'])))
    reference = next((d for d in sweeps if d['arm']=='ar'), None)
    if reference:
        # One fixed AR C=1 reference also detects differences across AR batch shapes/repeats.
        baseline = next(r for r in reference['runs'] if r['concurrency']==1 and r['repeat']==0)['requests']
        for data in sweeps:
            for run in data['runs']:
                output['sweep_token_comparisons'].append(dict(arm=data['arm'], nodes=data['nodes'],
                    concurrency=run['concurrency'], repeat=run['repeat'],
                    **compare_rows(baseline, run['requests'])))
    (root/'analysis.json').write_text(json.dumps(output, indent=2)+'\n')
    print(json.dumps({k: v for k,v in output.items() if k not in ['sweep_token_comparisons','within_method_token_comparisons']}, indent=2))


if __name__ == '__main__': main()
