"""Same-prefix first-verification probe; acceptance oracle, NOT speed benchmark."""
import argparse,hashlib,json,os,time
from pathlib import Path
from gpu_smoke import engine_config
from prepare_patch import PIN,check_checkout

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--arm',choices=['chain','pctree'],required=True)
 p.add_argument('--nodes',type=int,choices=[8,16,24,32],default=8)
 p.add_argument('--source',type=Path,required=True)
 p.add_argument('--output',type=Path,required=True)
 p.add_argument('--checkout',type=Path,required=True)
 p.add_argument('--limit',type=int,default=0)
 p.add_argument('--execute',action='store_true')
 a=p.parse_args();a.batch_size=1
 if not a.execute:print('Plan only: 32 prompts at canonical AR offsets 0/16/32/64/128; serial replay');return
 if a.output.exists():raise ValueError('new output required')
 if set(check_checkout(a.checkout).values())!={'patched'}:raise ValueError('patch mismatch')
 from vllm import LLM,SamplingParams
 from vllm.v1.worker.gpu.spec_decode.dspark import tree_builder
 if not Path(tree_builder.__file__).resolve().is_relative_to(a.checkout.resolve()):raise ValueError('wrong vllm')
 config=engine_config(a);config.update(per_request_spec_decode_metrics='detailed',max_num_batched_tokens=2048)
 for obj in [config,config['speculative_config']]:
  snap=Path(os.environ['HF_HOME'])/'hub'/('models--'+obj['model'].replace('/','--'))/'snapshots'/obj['revision']
  if not snap.exists():raise ValueError('pinned snapshot missing')
  obj['model']=str(snap)
 source=json.loads(a.source.read_text());canonical=next(r for r in source['runs'] if r['concurrency']==1 and r['repeat']==0)
 engine=LLM(**config);tok=engine.get_tokenizer()
 report=dict(status='running',kind='same_prefix_first_verify',arm=a.arm,nodes=a.nodes if a.arm=='pctree' else 8,
  config=config,vllm_base=PIN,source_sha256=hashlib.sha256(a.source.read_bytes()).hexdigest(),
  batch_invariant=os.environ.get('VLLM_BATCH_INVARIANT','0'),rows=[],
  limitations=['Serial cold-prefix reconstruction, not natural continuous serving states.',
   'Only first speculative verification per replay; ignore_eos=True; acceptance before stop clipping.',
   'Oracle based on measured outcomes, not a causal speedup or deployable predictor.',
   'No mixed-size tree batch timings; exact AR equivalence unresolved.'])
 a.output.parent.mkdir(parents=True,exist_ok=True)
 for offset in [0,16,32,64,128]:
  for request in sorted(canonical['requests'],key=lambda r:r['prompt_index']):
   i=request['prompt_index'];continuation=request['token_ids']
   if offset>=len(continuation):continue
   prompt=tok.apply_chat_template([{'role':'user','content':source['prompts'][i]}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
   ids=tok.encode(prompt,add_special_tokens=False)+continuation[:offset]
   assert all(type(t) is int for t in ids)
   result=engine.generate([{'prompt_token_ids':ids}],SamplingParams(temperature=0,max_tokens=16,ignore_eos=True,seed=4776),use_tqdm=False)[0]
   out=result.outputs[0];spec=out.spec_decode_metrics.to_dict()
   accepts=spec['per_step_accepted'];verified=spec['per_step_verified']
   if not accepts or verified[0]!= (a.nodes-1 if a.arm=='pctree' else 7):raise RuntimeError(('missing/full first verification',spec))
   row=dict(prompt_index=i,offset=offset,prefix_token_ids=ids,prefix_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
     first_output_token=out.token_ids[0],output_token_ids=list(out.token_ids),accepted=accepts[0],verified=verified[0],spec=spec)
   report['rows'].append(row)
   tmp=a.output.with_suffix('.tmp');tmp.write_text(json.dumps(report));tmp.replace(a.output)
   print('PROBE',a.arm,a.nodes,len(report['rows']),i,offset,accepts[0],flush=True)
   if a.limit and len(report['rows'])>=a.limit:break
  if a.limit and len(report['rows'])>=a.limit:break
 report['status']='complete';report['finished_unix']=time.time();a.output.write_text(json.dumps(report))
 print('PROBE_COMPLETE',len(report['rows']),flush=True)
if __name__=='__main__':main()
