"""Exp3B controlled target cost: real weights, identical synthetic prefix KV.
Not serving throughput or acceptance. Compare C*N=128 with fixed context.
"""
import argparse,json,time,random,statistics
from pathlib import Path

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--execute',action='store_true');p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 if not a.execute:print(__doc__);return
 if a.output.exists():raise ValueError('refuse overwrite')
 import torch
 from transformers import AutoModelForCausalLM
 from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb
 from vllm.v1.attention.ops.triton_tree_attention import triton_dual_plane_tree_attention
 torch.set_num_threads(8);torch.manual_seed(4776)
 path='/workspace/hf_cache/hub/models--Qwen--Qwen3-4B/snapshots/1cfa9a7208912126459214e8b04321603b3df60c'
 model=AutoModelForCausalLM.from_pretrained(path,dtype=torch.bfloat16,local_files_only=True).eval().to('cuda')
 cfg=model.config
 assert (cfg.num_hidden_layers,cfg.hidden_size,cfg.num_attention_heads,cfg.num_key_value_heads,cfg.head_dim)==(36,2560,32,8,128)
 report=dict(status='running',kind='fixed_positions_target_microbenchmark',model=path,gpu=torch.cuda.get_device_name(),torch=torch.__version__,total_positions=128,rows=[],checks=[],limitations=['Real target weights and LM head; synthetic identical prefix KV, not real prompt prefill.','Manual HF target forward with vLLM tree attention; not full vLLM serving execution.','CUDA Graph replay with CUDA events; no draft, acceptance, scheduler, or KV commit.','Same prefix values per layer across requests/configurations; topology controlled separately.','Cannot establish end-to-end throughput, correctness of PCTree decoding, or HBM bandwidth saturation.'])
 def save():
  a.output.parent.mkdir(parents=True,exist_ok=True);tmp=a.output.with_suffix('.tmp');tmp.write_text(json.dumps(report,indent=2));tmp.replace(a.output)
 save()
 with torch.inference_mode():
  for length in [512,2048]:
   for repeat in range(3):
    cases=[(4,32),(8,16),(16,8)];random.Random(4776+repeat).shuffle(cases)
    for C,n in cases:
     N=C*n;page=16;blocks=length//page
     # Same random prefix for each request and across all configurations.
     gen=torch.Generator(device='cuda').manual_seed(4776+length)
     caches=[]
     for _ in model.model.layers:
      kc=torch.randn(blocks,page,8,128,device='cuda',dtype=torch.bfloat16,generator=gen)
      # Re-seed V explicitly to keep it independent of unrelated operations.
      vc=torch.randn(blocks,page,8,128,device='cuda',dtype=torch.bfloat16,generator=gen)
      caches.append((kc.repeat(C,1,1,1),vc.repeat(C,1,1,1)))
     bt=torch.arange(C*blocks,device='cuda',dtype=torch.int32).reshape(C,blocks)
     starts=torch.arange(0,N+1,n,device='cuda',dtype=torch.int32)
     lengths=torch.full((C,),length+n,device='cuda',dtype=torch.int32)
     # Breadth-first binary tree; all budgets are ancestor-closed prefixes.
     depth=[0];masks=[1]
     for j in range(1,n):
      parent=(j-1)//2;depth.append(depth[parent]+1);masks.append(masks[parent]|(1<<j))
     am=torch.tensor([masks]*C,device='cuda',dtype=torch.int64)
     pos=torch.tensor([[length+d for _ in range(C) for d in depth]],device='cuda')
     ids=torch.tensor([(100+j)%cfg.vocab_size for _ in range(C) for j in range(n)],device='cuda')
     def forward():
      h=model.model.embed_tokens(ids);cos,sin=model.model.rotary_emb(h,pos)
      for layer,(kc,vc) in zip(model.model.layers,caches):
       residual=h;x=layer.input_layernorm(h);att=layer.self_attn
       q=att.q_norm(att.q_proj(x).view(1,N,32,128)).transpose(1,2)
       k=att.k_norm(att.k_proj(x).view(1,N,8,128)).transpose(1,2)
       v=att.v_proj(x).view(N,8,128)
       q,k=apply_rotary_pos_emb(q,k,cos,sin)
       q=q.squeeze(0).transpose(0,1).contiguous();k=k.squeeze(0).transpose(0,1).contiguous();out=torch.empty_like(q)
       triton_dual_plane_tree_attention(q,k,v,kc,vc,out,bt,starts,lengths,am,n,128**-.5)
       h=residual+att.o_proj(out.reshape(N,4096));h=h+layer.mlp(layer.post_attention_layernorm(h))
      return model.lm_head(model.model.norm(h))
     # Independent dense attention checks the exact metadata used above.
     if repeat==0:
      q=torch.randn(N,32,128,device='cuda',dtype=torch.bfloat16);k=torch.randn(N,8,128,device='cuda',dtype=torch.bfloat16);v=torch.randn_like(k);out=torch.empty_like(q);kc,vc=caches[0]
      triton_dual_plane_tree_attention(q,k,v,kc,vc,out,bt,starts,lengths,am,n,128**-.5)
      refs=[]
      for b in range(C):
       kk=torch.cat([kc[b*blocks:(b+1)*blocks].reshape(length,8,128),k[b*n:(b+1)*n]]).repeat_interleave(4,dim=1).transpose(0,1)
       vv=torch.cat([vc[b*blocks:(b+1)*blocks].reshape(length,8,128),v[b*n:(b+1)*n]]).repeat_interleave(4,dim=1).transpose(0,1)
       allowed=torch.ones(n,length+n,device='cuda',dtype=torch.bool)
       allowed[:,length:]=torch.tensor([[(m>>j)&1 for j in range(n)] for m in masks],device='cuda',dtype=torch.bool)
       ref=torch.nn.functional.scaled_dot_product_attention(q[b*n:(b+1)*n].transpose(0,1),kk,vv,attn_mask=allowed,scale=128**-.5)
       refs.append(ref.transpose(0,1))
      ref=torch.cat(refs);torch.testing.assert_close(out,ref,atol=.025,rtol=.025)
      report['checks'].append(dict(C=C,n=n,context=length,attention_max_abs=(out.float()-ref.float()).abs().max().item()))
     stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
     with torch.cuda.stream(stream):
      for _ in range(3):eager=forward()
     torch.cuda.current_stream().wait_stream(stream);torch.cuda.synchronize()
     graph=torch.cuda.CUDAGraph()
     with torch.cuda.graph(graph):result=forward()
     for _ in range(3):graph.replay()
     torch.cuda.synchronize();torch.testing.assert_close(result,eager,atol=.03,rtol=.03)
     assert torch.isfinite(result).all().item()
     samples=[]
     for _ in range(5):
      start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True);start.record()
      for _ in range(10):graph.replay()
      end.record();end.synchronize();samples.append(start.elapsed_time(end)/10)
     report['rows'].append(dict(C=C,n=n,total_positions=N,context=length,repeat=repeat,gpu_ms_samples=samples,gpu_ms_median=statistics.median(samples)))
     save();print('FIXED_POSITIONS',C,n,length,repeat,statistics.median(samples),flush=True)
     del graph,result,eager,caches;torch.cuda.empty_cache()
 report['status']='complete';save();print('FIXED_POSITIONS_COMPLETE',flush=True)
if __name__=='__main__':main()
