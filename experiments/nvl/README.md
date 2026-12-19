# H100 NVL experiments

[Project overview](../../README.md) · [Main grid](grid.csv) · [Follow-up](followup.csv) · [Individual runs](trials.csv)

## Reading the data

Run `python3 experiments/nvl/verify.py` from the repository root. It checks
the 49 main and 19 follow-up cells against 228 unprofiled trials. The other
99 trials cover execution mode and context length. The archive excludes raw
prompts, generated answers, checkpoints and profiler binaries.

- **Host A** — `exp1-*` covers 7 methods × 7 concurrency levels × 3 repeats.
  `exp3c-*` compares eager and Graph execution with 64 requests, cap 64.
  `exp4-*` covers 7 of 12 planned method/context pairs, with C=1, 8, 32.
  The 512 and 2048 token contexts are complete. Only Chain finished at 8192.
  No 16384-token runs finished. Missing cells have no measured value.
- **Host B** — `corpus-*` used the same 240-prompt workload with fresh
  baselines. `corpus-c16-*` reversed the method order for five repeats.
  The remaining rows are shorter diagnostic comparisons. Space-separated
  run names pool two batches. Keep the two hosts and workload lengths separate.
- **Target microbenchmark** — [18 observations and attention checks](target-cost.json)
  use real weights, synthetic prefix KV and 128 total target positions.
  They measure target GPU time in isolation. The mixed-budget script is exploratory.

Each trial records output tokens **Y**, generation wall seconds **T**, and
request-level verification events **E**. A batched iteration can contain many
events. Throughput is ΣY/ΣT, progress is ΣY/ΣE, and event rate is ΣE/ΣT
(`rate` in the grid and `event_rate` in the follow-up). Progress includes
all emitted tokens. The accepted and proposed draft columns count draft tokens
only. AR has no speculative events. Min and max are individual trial rates.
The recovered fraction is (fused − original) / (Chain − original) within a row.

## Reproducing the main sweep

We used greedy decoding, natural EOS, a 256-token cap, BF16, Triton attention,
one GPU, a 64-sequence engine, and FULL_DECODE_ONLY CUDA Graphs. Prefix caching,
adaptive verification and batch invariance were disabled. The client replaced
finished requests until it exhausted the corpus. Wall time includes prefill,
streaming, metrics and draining the batch. C limits in-flight requests and may
differ from the scheduled batch size.

1. Install the project as in the [quick start](../../README.md). Reconstruct
   the workload with the following commands. The generator pins Hugging Face
   dataset revisions, samples 80 rows each from GSM8K, HumanEval and Alpaca
   with seed 4776, shuffles with seed 991 and checks the [digest](workload.sha256).
   Follow the source datasets' terms when using the prompts.

   ```bash
   python -m pip install pyarrow
   python experiments/nvl/workload.py
   ```

2. Prepare a GPU environment with a working build of the
   [pinned experimental vLLM fork](../../integrations/vllm/README.md).
   Use a disposable checkout at the revision below. The original runs reused
   installed native extensions. Host B reported vLLM 0.35.0 and PyTorch
   2.14.0+cu130. The driver pins Qwen/Qwen3-4B and deepseek-ai/dspark_qwen3_4b_block7.
   Make their snapshots available through the Hugging Face cache.

   ```bash
   export ENGINE=/absolute/path/to/vllm
   git -C "$ENGINE" rev-parse HEAD  # 895e7863aac1997fd2f9354efe7083f80dfd2609
   python integrations/vllm/prepare_patch.py --check "$ENGINE"
   python integrations/vllm/prepare_patch.py --apply "$ENGINE"
   export PYTHONPATH="$ENGINE:$PWD/src:$PWD/integrations/vllm"
   export VLLM_BATCH_INVARIANT=0 OMP_NUM_THREADS=8 SLO_COMPONENT_PROFILE=0
   mkdir -p run
   ```

3. Preview the plan below. Add `--execute` to use the GPU. Use a fresh output
   filename for each invocation and run one method at a time. Select `--arm ar`,
   `--arm chain` or `--arm pctree --nodes N` for N in 8, 16, 24, 32, 48.
   Confirm target and applicable drafter graph capture and replay before
   comparing results. The dated queue wrappers retain host-specific paths and
   deadlines from the original runs.

   ```bash
   python integrations/vllm/h100_sweep.py --arm pctree --nodes 8 --cuda-graph \
     --checkout "$ENGINE" --workload workload-240.json --engine-capacity 64 \
     --concurrencies 1 2 4 8 16 32 64 --request-cycles 1 --warmup-cycles 1 \
     --max-model-len 4096 --max-batched-tokens 4096 --max-tokens 256 \
     --repeats 3 --output run/exp1-pctree8.json
   ```

## Testing the KV intervention

Apply the additional patch once to the same pinned fork. Use the same
environment and a uniform BF16 KV layout with stable device buffers.
The prototype accesses private attention fields and caches a pointer table.
Run the parity check before benchmarking.

```bash
git -C "$ENGINE" apply --check "$PWD/integrations/vllm/fused-commit.patch"
git -C "$ENGINE" apply "$PWD/integrations/vllm/fused-commit.patch"
python integrations/vllm/validate_fused_commit.py --output run/fused-unit.json
```

Repeat the sweep for C=1 and 16 with Chain, then Tree-8 under
`SLO_COMMIT_MODE=original` (default) and `SLO_COMMIT_MODE=fused`.
For the confirmation run use C=16, five repeats and reverse that order.
Keep all benchmark profiling disabled.

The [six kernel checks](fused-unit.json) compare KV buffers directly and
exercise graph replay with changed path lengths. Fused and original Tree-8
matched on the full C=1 corpus across three repeats. At C=16 even repeated
original runs could diverge. The [separate AR audit](correctness-audit.json)
records first divergences under identical token prefixes.

## Interpreting the traces

[Step timings](step-timings.csv) · [Kernel components](kernel-components.csv) ·
[Lightweight CPU timing](cpu-timings.json)

The `tree.kv_management` range wraps `commit_accepted_tree_states` in the fork's
GPU worker. It handles accepted-path cache updates and state compaction.
Lightweight CPU timing fell from 2.394 to 0.231 ms per call after fusion.
In a separate C=1 Nsight run the original CPU range averaged 3.570 ms,
of which 3.551 ms overlapped target graph execution. Only the matched,
unprofiled throughput comparison measures the end-to-end gain.

For separate instrumentation, run
`python integrations/vllm/install_profile_ranges.py "$ENGINE" --backup run/profile-backup`
after patching. Use `SLO_PROFILE_MODE=nvtx` with the driver's `--profiler cuda`
under Nsight Systems. The other modes are `events` and `cpu`. Use unique
output basenames for the local measurement markers. CUDA event collection
can synchronize the workload. Inclusive host ranges nest, and CPU and GPU
work can overlap. Capture-time annotations alone cannot identify individual
replayed kernels. Graph-level traces need replay activity, and finer attribution
requires node-level tracing and a mapping back to capture.
