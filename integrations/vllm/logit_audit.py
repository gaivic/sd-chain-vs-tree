"""Capture target top-5 logprobs at each returned token for divergence diagnosis.
No performance measurements: returning logprobs may change execution paths.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
from gpu_smoke import engine_config, PROMPTS
from prepare_patch import PIN, check_checkout


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--arm',required=True,choices=['ar','chain','pctree'])
    p.add_argument('--nodes',type=int,default=32)
    p.add_argument('--batch-size',type=int,default=1,choices=[1])
    p.add_argument('--max-tokens',type=int,default=64)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--checkout',type=Path,required=True)
    p.add_argument('--execute',action='store_true')
    a=p.parse_args()
    if not a.execute:print('Plan only');return
    if a.output.exists():raise ValueError('new output required')
    if set(check_checkout(a.checkout).values())!={'patched'}:raise ValueError('patch mismatch')
    os.environ.pop('PCTREE_TRACE_FILE',None)
    from vllm import LLM,SamplingParams
    from vllm.v1.worker.gpu.spec_decode.dspark import tree_builder
    if not Path(tree_builder.__file__).resolve().is_relative_to(a.checkout.resolve()):raise ValueError('wrong engine')
    c=engine_config(a)
    for obj in [c]+([c['speculative_config']] if a.arm!='ar' else []):
        snap=Path(os.environ['HF_HOME'])/'hub'/('models--'+obj['model'].replace('/','--'))/'snapshots'/obj['revision']
        if snap.exists():obj['model']=str(snap)
    engine=LLM(**c); tok=engine.get_tokenizer()
    out=dict(arm=a.arm,base=PIN,batch_invariant=os.environ.get('VLLM_BATCH_INVARIANT','0'),
             logprobs=5,config=c,rows=[])
    for i,text in enumerate(PROMPTS):
        prompt=tok.apply_chat_template([{'role':'user','content':text}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
        r=engine.generate([prompt],SamplingParams(temperature=0,max_tokens=a.max_tokens,seed=4776,logprobs=5),use_tqdm=False)[0].outputs[0]
        probs=[{str(k):dict(logprob=float(v.logprob),rank=v.rank,decoded_token=v.decoded_token)
                for k,v in row.items()} for row in r.logprobs]
        out['rows'].append(dict(prompt_index=i,prompt=text,prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
                               token_ids=list(r.token_ids),text=r.text,logprobs=probs))
        a.output.write_text(json.dumps(out,indent=2)+'\n')
        print('AUDIT_PROMPT',i,flush=True)
    print('AUDIT_COMPLETE',flush=True)

if __name__=='__main__':main()
