"""Render an exploratory sweep figure; ranges show observed repeats, not CIs."""
import argparse
import csv
import json
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory',type=Path)
    a=p.parse_args()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    data=json.loads((a.directory/'analysis.json').read_text())['sweep']
    mode=json.loads((a.directory/data[0]['file']).read_text())['environment']['batch_invariant']
    mode_label='batch-invariant' if mode=='1' else 'default numerical mode'
    fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    styles=[('ar',None,'AR','#777777'),('chain',None,'DSpark chain','#111111'),
            ('pctree',8,'PCTree N=8','#0072B2'),('pctree',16,'PCTree N=16','#009E73'),
            ('pctree',32,'PCTree N=32','#D55E00')]
    export=[]
    for arm,nodes,label,color in styles:
        rows=sorted((d for d in data if d['arm']==arm and d['nodes']==nodes),key=lambda x:x['concurrency'])
        if not rows:continue
        xs=[r['concurrency'] for r in rows]
        means=[r['output_tokens_per_s'] for r in rows]
        errors=[[r['output_tokens_per_s']-r['repeat_throughput']['min'] for r in rows],
                [r['repeat_throughput']['max']-r['output_tokens_per_s'] for r in rows]]
        axes[0,0].errorbar(xs,means,yerr=errors,label=label,color=color,marker='o',capsize=4)
        axes[0,1].plot(xs,[r['request_mean_tpot_ms']['median'] for r in rows],label=label,color=color,marker='o')
        if arm!='ar':
            axes[1,0].plot(xs,[r['acceptance']['accepted_drafts_per_event'] for r in rows],label=label,color=color,marker='o')
            axes[1,1].plot(xs,[100*r['acceptance']['accepted_over_verified'] for r in rows],label=label,color=color,marker='o')
        for r in rows:
            ac=r['acceptance'] or {}
            export.append(dict(method=label,concurrency=r['concurrency'],requests=r['requests'],
                output_tokens=r['output_tokens'],tokens_per_s=r['output_tokens_per_s'],
                repeat_tok_s_min=r['repeat_throughput']['min'],repeat_tok_s_max=r['repeat_throughput']['max'],
                ttft_p50_ms=r['ttft_ms']['median'],ttft_p95_ms=r['ttft_ms']['p95'],
                decode_p50_ms=r['decode_ms']['median'],decode_p95_ms=r['decode_ms']['p95'],
                request_mean_tpot_p50_ms=r['request_mean_tpot_ms']['median'],
                e2e_p50_ms=r['client_e2e_ms']['median'],e2e_p95_ms=r['client_e2e_ms']['p95'],
                drafts_per_event=ac.get('accepted_drafts_per_event'),accept_over_verified=ac.get('accepted_over_verified'),
                verified_per_accepted=ac.get('verified_draft_nodes_per_accepted'),
                preemptions=r['preemptions'],length_capped=r['length_capped'],mean_client_inflight=r['mean_inflight']['mean'],
                sampled_device_mib=r['sampled_peak_device_used_mib']))
    titles=['Throughput (pooled rate and repeat min–max)',
            'Median request-mean TPOT (not token ITL)',
            'Accepted drafts per request-event',
            'Accepted / verified draft nodes']
    units=['Output tokens / second','Milliseconds / token','Draft tokens / event','Percent']
    for ax,title,unit in zip(axes.flat,titles,units):
        ax.set_title(title,fontsize=11);ax.set_ylabel(unit);ax.set_xlabel('Client concurrency')
        ax.set_xscale('log',base=2);ax.set_xticks([1,4,8,16],[1,4,8,16]);ax.grid(alpha=.25)
    axes[0,0].legend(fontsize=9)
    fig.suptitle(f'Qwen3-4B: exploratory PCTree budget × concurrency sweep\n32 prompts, 3 repeats, {mode_label}, eager; exact AR equivalence unresolved',fontsize=13)
    fig.savefig(a.directory/'sweep.png',dpi=180)
    fig.savefig(a.directory/'sweep.pdf')
    with (a.directory/'metrics.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(export[0]));writer.writeheader();writer.writerows(export)
    request_rows=[]
    for filename in sorted({r['file'] for r in data}):
        raw=json.loads((a.directory/filename).read_text())
        for run in raw['runs']:
            for q in run['requests']:
                ac=q['spec'] or {}
                request_rows.append(dict(arm=raw['arm'],nodes=raw['nodes'],concurrency=run['concurrency'],repeat=run['repeat'],
                    prompt_index=q['prompt_index'],output_tokens=len(q['token_ids']),finish_reason=q['finish_reason'],
                    ttft_ms=q['ttft_ms'],decode_ms=q['decode_ms'],mean_tpot_ms=q['mean_tpot_ms'],
                    client_e2e_ms=q['client_e2e_ms'],preemptions=q['preemptions'],
                    spec_steps=ac.get('num_spec_steps'),accepted_drafts=ac.get('num_accepted_draft_tokens'),
                    verified_drafts=ac.get('num_verified_draft_tokens')))
    with (a.directory/'requests.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(request_rows[0]));writer.writeheader();writer.writerows(request_rows)


if __name__=='__main__':main()
