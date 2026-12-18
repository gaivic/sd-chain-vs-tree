"""Read-only progress display. Stdlib only; no GPU calls or result JSON reads."""
import argparse
import datetime as dt
import json
import time
from pathlib import Path


def expected(job):
    cmd=job['command']
    start=cmd.index('--concurrencies')+1
    end=start
    while end<len(cmd) and not cmd[end].startswith('--'):end+=1
    return (end-start)*int(cmd[cmd.index('--repeats')+1])


def render(root):
    state=json.loads((root/'formal-state.json').read_text())
    now=dt.datetime.now(dt.timezone.utc)
    print('H100 NVL | experiment progress | '+now.strftime('%Y-%m-%d %H:%M:%S UTC'))
    print('Queue: '+state['status']+' | Hard stop: '+state.get('hard_stop_utc','unknown'))
    print('Read-only; no GPU queries. Counts are saved trial summaries, not requests.\n')
    print(f"{'Experiment':<16} {'Complete jobs':<17} {'Active job'}")
    for phase in ['exp1','exp2','exp3','exp4']:
        jobs=[j for j in state['jobs'] if j['label'].startswith(phase)]
        done=sum(j['status'] in ['complete','previous_complete'] for j in jobs)
        active=', '.join(j['label'] for j in jobs if j['status']=='running') or '-'
        print(f'{phase:<16} {str(done)+"/"+str(len(jobs)):<17} {active}')
    print('\nBenchmark arms (Exp1):')
    for job in state['jobs']:
        if not job['label'].startswith('exp1'):continue
        total=expected(job)
        count=str(total) if job['status'] in ['complete','previous_complete'] else '0'
        if job['status']=='running':count='see active log below'
        print(f"  {job['label']:<20} {job['status']:<18} {count}/{total}")
    for job in state['jobs']:
        if job['status'] not in ['running','failed']:continue
        print('\nActive: '+job['label'])
        f=root/(job['label']+'.log')
        if not f.exists():print('  Log not created yet');continue
        stat=f.stat();limit=262144
        with f.open('rb') as stream:
            stream.seek(max(0,stat.st_size-limit));raw=stream.read(limit)
        lines=raw.decode('utf-8',errors='replace').splitlines()
        if stat.st_size>limit:lines=lines[1:]
        count=sum(l.startswith('{"concurrency":') and '"summary":' in l for l in lines)
        markers=[l for l in lines if l.startswith(('START c=','WARMUP c=','SWEEP_COMPLETE'))]
        print(f'  Saved trial summaries: {">=" if stat.st_size>limit else ""}{count}/{expected(job)}')
        print('  Stage: '+(markers[-1] if markers else 'engine initialization / graph capture'))
        print(f'  Log: {stat.st_size:,} bytes; last write {max(0,int(time.time()-stat.st_mtime))}s ago')
        print('  No new log line alone does not mean stalled.')
        errors=[l for l in lines if 'Traceback' in l or 'ERROR' in l]
        if errors:print('  Error: '+errors[-1][:220])
        if job.get('error'):print('  Runner error: '+job['error'])
    print('\nOutstanding engineering (not included in job counts):')
    for item in state.get('remaining_engineering',[]):print('  - '+item)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('/workspace/pctree-20261217/run/h100-graph-v2'))
    args=p.parse_args()
    try:render(args.root)
    except (OSError,ValueError,KeyError) as e:print('Progress unavailable this refresh: '+str(e))

if __name__=='__main__':main()
