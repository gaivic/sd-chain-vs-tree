"""Prepare or run one OFFLINE real-weight smoke arm; not a serving benchmark.

Default is plan-only: no vLLM import, model loading, network call, or GPU use.
GPU execution requires --execute, a checkout matching manifest.json, and an
isolated environment with that experimental vLLM checkout installed.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

from prepare_patch import PIN, check_checkout


PROMPTS = [
    'Explain why the sky appears blue in two sentences.',
    'Write a Python function that reverses a linked list.',
    'Solve 3x + 7 = 28 and explain each step.',
    'Give three practical ways to organize a small library.',
    'Explain the difference between a stack and a queue.',
    'Write a Python function that checks if an integer is prime.',
    'A rectangle is 7 cm by 12 cm. Calculate its area and perimeter.',
    'Describe how a refrigerator transfers heat.',
]


def engine_config(args):
    config = dict(model='Qwen/Qwen3-4B',
                  revision='1cfa9a7208912126459214e8b04321603b3df60c',
                  dtype='bfloat16', tensor_parallel_size=1,
                  attention_config={'backend': 'TRITON_ATTN'},
                  max_model_len=2048, max_num_seqs=args.batch_size,
                  gpu_memory_utilization=0.75, enable_prefix_caching=False,
                  enforce_eager=True, disable_log_stats=False)
    if args.arm != 'ar':
        spec = dict(method='dspark', model='deepseek-ai/dspark_qwen3_4b_block7',
                    revision='3457dff1417cb84927f6098a5fcb7cee85c934b7',
                    enable_adaptive_verification=False)
        if args.arm == 'chain':
            spec['num_speculative_tokens'] = 7
        else:
            spec['dspark_tree_num_drafts'] = args.nodes - 1
            spec['dspark_tree_beam_widths'] = [4] * 6
        config['speculative_config'] = spec
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arm', choices=('ar', 'chain', 'pctree'), required=True)
    parser.add_argument('--batch-size', type=int, choices=(1, 8), default=1)
    parser.add_argument('--nodes', type=int, choices=(8, 16, 32), default=32)
    parser.add_argument('--max-tokens', type=int, default=64)
    parser.add_argument('--checkout', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if args.max_tokens < 1 or args.max_tokens > 512:
        parser.error('--max-tokens must be in 1..512')
    config = engine_config(args)
    plan = {'kind': 'offline_gpu_smoke_plan', 'executes_gpu': args.execute,
            'expected_vllm_base_commit': PIN, 'arm': args.arm,
            'batch_size': args.batch_size, 'engine': config,
            'prompt_count': len(PROMPTS), 'max_tokens': args.max_tokens,
            'not_serving_concurrency_benchmark': True}
    if not args.execute:
        print(json.dumps(plan, indent=2))
        return
    if args.checkout is None or args.output is None:
        parser.error('--execute requires --checkout and --output')
    if args.output.exists():
        parser.error('output already exists; use a new run filename')
    if set(check_checkout(args.checkout).values()) != {'patched'}:
        parser.error('apply the pinned PCTree patch before execution')
    import vllm
    import torch
    from vllm import LLM, SamplingParams
    from vllm.v1.worker.gpu.spec_decode.dspark import tree_builder
    # Reject an unrelated wheel accidentally installed beside the checkout.
    if not Path(tree_builder.__file__).resolve().is_relative_to(args.checkout.resolve()):
        raise RuntimeError('imported vLLM is not from the checked checkout')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    # Reuse pinned cached snapshots, including the custom drafter architecture.
    hub = Path(os.environ.get('HF_HOME', '/workspace/hf_cache')) / 'hub'
    for obj in [config] + ([config['speculative_config']] if args.arm != 'ar' else []):
        snapshot = hub / ('models--' + obj['model'].replace('/', '--')) / 'snapshots' / obj['revision']
        if snapshot.exists():
            obj['model'] = str(snapshot)
    engine = LLM(**config)
    tokenizer = engine.get_tokenizer()
    prompts = [tokenizer.apply_chat_template([{'role': 'user', 'content': p}],
               tokenize=False, add_generation_prompt=True, enable_thinking=False) for p in PROMPTS]
    params = SamplingParams(temperature=0, max_tokens=args.max_tokens, seed=4776)
    rows = []
    for start in range(0, len(prompts), args.batch_size):
        outputs = engine.generate(prompts[start:start + args.batch_size], params, use_tqdm=False)
        for offset, result in enumerate(outputs):
            out = result.outputs[0]
            rows.append({'prompt_index': start + offset,
                         'prompt_sha256': hashlib.sha256(prompts[start + offset].encode()).hexdigest(),
                         'token_ids': list(out.token_ids), 'text': out.text,
                         'finish_reason': out.finish_reason})
    result = dict(plan, kind='offline_gpu_smoke_outputs', timestamp_unix=time.time(),
                  torch=torch.__version__, vllm=vllm.__version__,
                  gpu=torch.cuda.get_device_name(), rows=rows,
                  acceptance_counters_verified=False,
                  correctness='pending cross-arm token and branch-counter validation')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(f'Saved {len(rows)} outputs. This alone does not establish correctness or tree acceptance.')


if __name__ == '__main__':
    main()
