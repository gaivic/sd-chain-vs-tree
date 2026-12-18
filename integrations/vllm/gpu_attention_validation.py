"""Check tree attention and KV commit on Qwen3-4B shapes across the sweep grid.

Uses the pinned upstream FP32 dense reference with explicit ancestor masking.
This is numerical kernel validation, not an end-to-end equivalence proof.
"""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import random


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkout',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--execute',action='store_true')
    p.add_argument('--nodes',type=int,nargs='+',choices=[8,16,24,32],default=[8,16,32])
    p.add_argument('--batches',type=int,nargs='+',choices=[1,4,8,16],default=[1,4,8,16])
    a=p.parse_args()
    if not a.execute: print('Plan only'); return
    if a.output.exists():raise ValueError('new output required')
    import torch
    from vllm.v1.attention.ops.triton_tree_attention import triton_dual_plane_tree_attention, commit_accepted_tree_kv
    spec=importlib.util.spec_from_file_location('pinned_tree_tests',a.checkout/'tests/v1/spec_decode/test_tree_spec_decode.py')
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    torch.manual_seed(4776);torch.backends.cuda.matmul.allow_tf32=False
    device='cuda';dtype=torch.bfloat16;hq,hkv,dim,page=32,8,128,16
    report=[]
    for batch in a.batches:
        for nodes in a.nodes:
            rng=random.Random(1000+batch*100+nodes)
            prefix=[(0,1,15,16,31,63,127,255)[i%8] for i in range(batch)]
            parents=[];masks=[];paths=[]
            for _ in range(batch):
                par=[-1];depth=[0];am=[1]
                for u in range(1,nodes):
                    v=rng.choice([v for v in range(u) if depth[v]<7])
                    par.append(v);depth.append(depth[v]+1);am.append(am[v]|(1<<u))
                leaf=nodes-1;path=[]
                while leaf>=0:path.append(leaf);leaf=par[leaf]
                paths.append(path[::-1]);parents.append(par);masks.append(am)
            blocks_per_request=20
            bt=torch.arange(batch*blocks_per_request,dtype=torch.int32,device=device).reshape(batch,-1)
            qsl=torch.arange(0,(batch+1)*nodes,nodes,dtype=torch.int32,device=device)
            sl=torch.tensor([n+nodes for n in prefix],dtype=torch.int32,device=device)
            am=torch.tensor(masks,dtype=torch.int64,device=device)
            q=torch.randn(batch*nodes,hq,dim,device=device,dtype=dtype)
            kt=torch.randn(batch*nodes,hkv,dim,device=device,dtype=dtype)
            vt=torch.randn_like(kt)
            kc=torch.randn(batch*blocks_per_request,page,hkv,dim,device=device,dtype=dtype)
            vc=torch.randn_like(kc);oldk=kc.clone();oldv=vc.clone();out=torch.empty_like(q)
            # Supplies split-KV scratch; batch-invariant mode deliberately disables its use.
            seg=torch.empty(batch*nodes,hq,16,dim,device=device,dtype=torch.float32)
            mx=torch.empty(batch*nodes,hq,16,device=device,dtype=torch.float32);ex=torch.empty_like(mx)
            triton_dual_plane_tree_attention(q,kt,vt,kc,vc,out,bt,qsl,sl,am,nodes,dim**-.5,
                seq_threshold_3D=128,num_par_softmax_segments=16,
                softmax_segm_output=seg,softmax_segm_max=mx,softmax_segm_expsum=ex)
            ref=mod._dense_tree_attention_ref(q,kt,vt,kc,vc,bt,qsl,sl,am,dim**-.5)
            torch.testing.assert_close(out,ref,atol=.025,rtol=.025)
            unchanged=torch.equal(kc,oldk) and torch.equal(vc,oldv)
            assert unchanged
            accepted=torch.zeros(batch,8,dtype=torch.int32,device=device)
            lengths=torch.tensor([len(path) for path in paths],dtype=torch.int32,device=device)
            for b,path in enumerate(paths):accepted[b,:len(path)]=torch.tensor(path,device=device,dtype=torch.int32)
            commit_accepted_tree_kv(kt,vt,kc,vc,bt,qsl,sl,accepted,lengths)
            for b,path in enumerate(paths):
                for j,node in enumerate(path):
                    pos=prefix[b]+j;blk=b*blocks_per_request+pos//page;off=pos%page
                    oldk[blk,off]=kt[b*nodes+node];oldv[blk,off]=vt[b*nodes+node]
            exact_commit=torch.equal(kc,oldk) and torch.equal(vc,oldv)
            assert exact_commit
            diff=(out.float()-ref.float()).abs()
            row=dict(batch=batch,nodes=nodes,prefix_lengths=prefix,query_heads=hq,kv_heads=hkv,head_dim=dim,
                batch_invariant=os.environ.get('VLLM_BATCH_INVARIANT','0'),max_abs_error=diff.max().item(),
                mean_abs_error=diff.mean().item(),atol=.025,rtol=.025,cache_unchanged_during_verify=unchanged,
                accepted_path_only_commit_exact=exact_commit)
            report.append(row);a.output.write_text(json.dumps(report,indent=2)+'\n');print(row,flush=True)
    print('ATTENTION_GRID_PASS',flush=True)


if __name__=='__main__':main()
