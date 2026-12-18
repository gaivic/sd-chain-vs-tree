"""Exact multiple-choice knapsack on matched-prefix measured acceptance outcomes."""
import argparse,csv,json,random,statistics
from collections import Counter
from pathlib import Path

def allocate(options,budget):
 """Options: per request list of (cost,reward,label); ties use less total cost."""
 states={0:(0,[])}
 for choices in options:
  nxt={}
  for used,(reward,path) in states.items():
   for cost,gain,label in choices:
    new=used+cost
    if new<=budget and (new not in nxt or reward+gain>nxt[new][0]):
     nxt[new]=(reward+gain,path+[label])
  states=nxt
 if not states:raise ValueError('infeasible budget')
 used,(reward,path)=max(states.items(),key=lambda kv:(kv[1][0],-kv[0]))
 return dict(accepted=reward,nodes=used,allocation=path)

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('directory',type=Path);a=p.parse_args();d=a.directory
 labels=['chain','pctree8','pctree16','pctree24','pctree32'];files={label:json.loads((d/(label+'.json')).read_text()) for label in labels}
 assert all(f['status']=='complete' for f in files.values())
 assert len({f['source_sha256'] for f in files.values()})==1
 assert all(f['batch_invariant']=='1' for f in files.values())
 assert len({json.dumps({k:v for k,v in f['config'].items() if k!='speculative_config'},sort_keys=True) for f in files.values()})==1
 assert all(r['verified']==f['nodes']-1 and 0<=r['accepted']<=7 for f in files.values() for r in f['rows'])
 maps={label:{(r['prompt_index'],r['offset']):r for r in f['rows']} for label,f in files.items()}
 assert all(len(m)==len(files[k]['rows']) for k,m in maps.items())
 assert all(set(m)==set(maps['chain']) for m in maps.values())
 rows=[];excluded=[]
 for key in sorted(maps['chain']):
  records=[maps[label][key] for label in labels]
  assert len({r['prefix_sha256'] for r in records})==1
  assert all(r['prefix_token_ids']==records[0]['prefix_token_ids'] for r in records)
  if len({r['first_output_token'] for r in records})!=1:
   excluded.append(dict(prompt_index=key[0],offset=key[1],roots={l:maps[l][key]['first_output_token'] for l in labels}));continue
  rows.append(dict(prompt_index=key[0],offset=key[1],prefix_sha256=records[0]['prefix_sha256'],
   common_first8_output=len({tuple(r['output_token_ids'][:8]) for r in records})==1,
   eos_within_first_verify=any(any(t in [151645,151643] for t in r['output_token_ids'][:r['accepted']+1]) for r in records),
   **{l:maps[l][key]['accepted'] for l in labels}))
 if not rows:raise ValueError('no matched roots')
 with (d/'prefix-acceptance.csv').open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n");w.writeheader();w.writerows(rows)
 summary=dict(kind='acceptance_only_oracle',matched_prefixes=len(rows),excluded_root_mismatch=excluded,
  unique_prompts=len({r['prompt_index'] for r in rows}),
  common_first8_prefixes=sum(r['common_first8_output'] for r in rows),
  eos_affected_prefixes=sum(r['eos_within_first_verify'] for r in rows),
  eos_token_ids=[151645,151643],
  smallest_best_tree_budget=dict(Counter(next(n for n in [8,16,24,32] if r[f'pctree{n}']==max(r[f'pctree{x}'] for x in [8,16,24,32])) for r in rows)),
  per_offset_mean={str(o):{l:statistics.mean(r[l] for r in rows if r['offset']==o) for l in labels} for o in sorted({r['offset'] for r in rows})},
  mean_accepted={l:statistics.mean(r[l] for r in rows) for l in labels},
  nonmonotone_prefixes=sum(any(r[f'pctree{x}']>r[f'pctree{y}'] for x,y in [(8,16),(16,24),(24,32)]) for r in rows),
  marginal_histograms={f'{x}_to_{y}':dict(sorted(Counter(r[f'pctree{y}']-r[f'pctree{x}'] for r in rows).items())) for x,y in [(8,16),(16,24),(24,32),(8,32)]},
  groups=[],limitations=['Synthetic groups use different prompts at equal continuation offsets; not observed co-scheduling.',
   '100 shuffled partitions reuse prefixes; they are sensitivity analyses, NOT independent samples or confidence intervals.',
   'Matched prefix and root do not eliminate tree-shape numerical differences.',
   'Acceptance oracle only; no time/cost oracle, mixed-size scheduling, or measured speedup.',
   'N includes root; all-chain uses only 8 nodes/request versus higher uniform-tree budgets.',
   'Cold prefix reconstruction; ignore EOS and count before clipping; not end-to-end generation.'])
 examples=[]
 for group_size in [4,8]:
  for average in [8,16,24,32]:
   for allow_chain in [False,True]:
    total_base=total_oracle=total_chain=total_nodes=count=wins=0;alloc_counts=Counter();gains=[]
    for offset in sorted({r['offset'] for r in rows}):
     candidates=[r for r in rows if r['offset']==offset]
     for repeat in range(100):
      shuffled=candidates.copy();random.Random(4776+offset*1000+repeat).shuffle(shuffled)
      for start in range(0,len(shuffled)-group_size+1,group_size):
       group=shuffled[start:start+group_size]
       choices=[[(n,r[f'pctree{n}'],f'pctree{n}') for n in [8,16,24,32]]+([(8,r['chain'],'chain')] if allow_chain else []) for r in group]
       best=allocate(choices,average*group_size)
       base=sum(r[f'pctree{average}'] for r in group);chain=sum(r['chain'] for r in group)
       assert best['accepted']>=base
       total_base+=base;total_oracle+=best['accepted'];total_chain+=chain;total_nodes+=best['nodes'];count+=1
       wins+=best['accepted']>base;gains.append(best['accepted']-base);alloc_counts.update(best['allocation'])
       if group_size==4 and average==16 and not allow_chain and repeat==0:
        examples.append(dict(offset=offset,prompts=[r['prompt_index'] for r in group],rows=group,baseline=base,chain=chain,**best))
    summary['groups'].append(dict(group_size=group_size,budget=average*group_size,uniform_nodes=average,allow_chain=allow_chain,
      groups=count,uniform_accepted=total_base,oracle_accepted=total_oracle,chain_accepted=total_chain,
      oracle_gain_pct=100*(total_oracle/total_base-1) if total_base else None,
      oracle_vs_chain_pct=100*(total_oracle/total_chain-1) if total_chain else None,
      gain_including_one_bonus_pct=100*((total_oracle+count*group_size)/(total_base+count*group_size)-1),
      mean_gain_per_request=sum(gains)/count/group_size if count else None,
      groups_improved_fraction=wins/count if count else None,mean_nodes_per_request=total_nodes/count/group_size if count else None,allocation_counts=dict(alloc_counts)))
 # Strict sensitivity: identical first eight emitted tokens across all arms,
 # excluding EOS within any measured accepted path. Still a selected subset.
 strict=[r for r in rows if r['common_first8_output'] and not r['eos_within_first_verify']]
 strict_total=[0,0,0];strict_groups=0
 for offset in sorted({r['offset'] for r in strict}):
  candidates=[r for r in strict if r['offset']==offset]
  for repeat in range(100):
   shuffled=candidates.copy();random.Random(4776+offset*1000+repeat).shuffle(shuffled)
   for start in range(0,len(shuffled)-3,4):
    group=shuffled[start:start+4]
    best=allocate([[(n,r[f'pctree{n}'],n) for n in [8,16,24,32]] for r in group],64)
    strict_total[0]+=sum(r['pctree16'] for r in group);strict_total[1]+=best['accepted'];strict_total[2]+=sum(r['chain'] for r in group);strict_groups+=1
 summary['strict_sensitivity']=dict(prefixes=len(strict),groups=strict_groups,uniform_accepted=strict_total[0],oracle_accepted=strict_total[1],chain_accepted=strict_total[2],gain_pct=100*(strict_total[1]/strict_total[0]-1) if strict_total[0] else None)
 summary['examples']=sorted(examples,key=lambda e:e['accepted']-e['baseline'],reverse=True)[:5]
 (d/'analysis.json').write_text(json.dumps(summary,indent=2))
 print(json.dumps({k:v for k,v in summary.items() if k not in ['groups','examples']},indent=2))
 for r in summary['groups']:
  if r['group_size']==4:print(r)
if __name__=='__main__':main()
