"""GPU/CPU builder parity for the actual sweep's vocabulary, k, N, and batch sizes."""
import argparse
import json
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--execute',action='store_true')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--nodes',type=int,nargs='+',choices=[8,16,24,32],default=[8,16,32])
    p.add_argument('--batches',type=int,nargs='+',choices=[1,4,8,16],default=[1,4,8,16])
    a=p.parse_args()
    if not a.execute: print('Plan only'); return
    if a.output.exists(): raise ValueError('new output required')
    import torch
    from vllm.v1.worker.gpu.spec_decode.dspark.tree_builder import build_compact_markov_tree
    torch.manual_seed(4776);torch.set_num_threads(8)
    report=[]
    for batch in a.batches:
        vocab=151936
        base=torch.randn(batch,7,vocab,dtype=torch.bfloat16)
        bias=torch.randn(7,vocab,dtype=torch.bfloat16)*0.1
        anchors=torch.arange(batch,dtype=torch.int64)
        gpu_base=base.cuda();gpu_bias=bias.cuda();gpu_anchors=anchors.cuda()
        def emb(ids):return ids.remainder(7)
        for nodes in a.nodes:
            with torch.inference_mode():
                cpu=build_compact_markov_tree(base,anchors,emb,lambda ids:bias[ids],num_drafts=nodes-1,beam_widths=[4]*6)
                gpu=build_compact_markov_tree(gpu_base,gpu_anchors,emb,lambda ids:gpu_bias[ids],num_drafts=nodes-1,beam_widths=[4]*6)
                torch.cuda.synchronize()
            parents=gpu.parent_indices.cpu()
            row=dict(batch=batch,nodes=nodes,vocab=vocab,dtype='bfloat16',
                     tokens_equal=torch.equal(cpu.draft_tokens,gpu.draft_tokens.cpu()),
                     parents_equal=torch.equal(cpu.parent_indices,parents),
                     valid_parent_order=all(r[0]==-1 and all(0<=p<u for u,p in enumerate(r[1:],1)) for r in parents.tolist()))
            report.append(row);a.output.write_text(json.dumps(report,indent=2)+'\n')
            print(row,flush=True)
            assert row['tokens_equal'] and row['parents_equal'] and row['valid_parent_order']
    print('GPU_BUILDER_VALIDATION_PASS',flush=True)


if __name__=='__main__':main()
