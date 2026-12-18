"""Add opt-in decorators to pinned engine; backups and hashes preserved."""
import argparse,ast,hashlib,json
from pathlib import Path
TARGETS={
 'vllm/v1/core/sched/scheduler.py':{'Scheduler.schedule':('cpu.schedule',False)},
 'vllm/v1/worker/gpu/model_runner.py':{'GPUModelRunner.execute_model':('runner.step',True),'GPUModelRunner.prepare_inputs':('runner.pack_inputs',True),'GPUModelRunner.prepare_attn':('runner.prepare_attention',True),'GPUModelRunner.sample':('runner.sample',True),'GPUModelRunner.postprocess_sampled':('runner.postprocess',True)},
 'vllm/model_executor/models/qwen3.py':{'Qwen3Model.forward':('target.backbone',True),'Qwen3ForCausalLM.compute_logits':('target.lm_head',True)},
 'vllm/model_executor/models/qwen3_dflash.py':{'DFlashQwen3Model.forward':('draft.backbone',True)},
 'vllm/model_executor/models/qwen3_dspark.py':{'Qwen3DSparkForCausalLM.compute_draft_logits':('draft.lm_head',True),'Qwen3DSparkForCausalLM.markov_embed':('draft.markov_embed',True),'Qwen3DSparkForCausalLM.markov_bias':('draft.markov_bias',True)},
 'vllm/v1/worker/gpu/spec_decode/dspark/speculator.py':{'DSparkSpeculator._sample_sequential':('draft.chain_or_tree_selection',True)},
 'vllm/v1/worker/gpu/spec_decode/tree_core.py':{'SpecTreeInputs.prepare_batch':('tree.pack',True),'TreeRejectionSampler.__call__':('tree.acceptance',True),'compact_accepted_tree_path_states':('tree.compact_states',True),'commit_accepted_tree_states':('tree.kv_management',True)},
 'vllm/v1/attention/ops/triton_tree_attention.py':{'commit_accepted_tree_kv':('tree.kv_commit_kernel',True)},
}
def main():
 p=argparse.ArgumentParser();p.add_argument('checkout',type=Path);p.add_argument('--backup',type=Path,required=True);a=p.parse_args();a.backup.mkdir(parents=True,exist_ok=True);report=[];plans=[]
 for rel,targets in TARGETS.items():
  file=a.checkout/rel;source=file.read_text()
  if 'from slo_profile_ranges import profile as _slo_profile' in source:raise ValueError('already instrumented; use original backup')
  tree=ast.parse(source);found={}
  for node in tree.body:
   if isinstance(node,ast.ClassDef):
    for f in node.body:
     if isinstance(f,ast.FunctionDef):found[node.name+'.'+f.name]=f
   elif isinstance(node,ast.FunctionDef):found[node.name]=node
  missing=set(targets)-set(found)
  if missing:raise ValueError((rel,missing))
  lines=source.splitlines(keepends=True);edits=[]
  for key,(label,gpu) in targets.items():
   f=found[key];edits.append((f.lineno-1,' '*f.col_offset+f'@_slo_profile({label!r}, gpu={gpu!r})\n'))
  insert=0
  for node in tree.body:
   if isinstance(node,ast.Expr) and isinstance(node.value,ast.Constant) and isinstance(node.value.value,str):insert=node.end_lineno
   elif isinstance(node,ast.ImportFrom) and node.module=='__future__':insert=node.end_lineno
   else:break
  edits.append((insert,'\nfrom slo_profile_ranges import profile as _slo_profile\n'))
  for n,txt in sorted(edits,reverse=True):lines.insert(n,txt)
  result=''.join(lines);ast.parse(result)
  plans.append((file,a.backup/rel,source,result))
  report.append(dict(path=rel,before=hashlib.sha256(source.encode()).hexdigest(),after=hashlib.sha256(result.encode()).hexdigest(),ranges=list(targets)))
 for file,b,source,result in plans:
  b.parent.mkdir(parents=True,exist_ok=True);b.write_text(source);file.write_text(result)
 (a.backup/'manifest.json').write_text(json.dumps(report,indent=2));print('PROFILE_RANGES_INSTALLED',sum(len(x['ranges']) for x in report))
if __name__=='__main__':main()
