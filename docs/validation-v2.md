# PCTree correctness diagnosis and budget × concurrency experiment

This is a research validation harness, not a production-ready engine certification.
The actual results and raw logs belong in the dated validation deliverable.

## Runtime and workload

- Qwen3-4B target and DSpark block-7 drafter: revisions in `gpu_smoke.py`.
- Experimental vLLM base: `895e7863aac1997fd2f9354efe7083f80dfd2609`, with the repository's PCTree patch and conditional trace instrumentation.
- Existing compiled extensions are reused; this is not a clean wheel rebuilt at that commit.
- BF16, Triton attention, eager mode, prefix caching off, adaptive verification off.
- Tree k=4; N=8/16/32 includes the root, so there are N−1 draft nodes. Chain has seven draft tokens.
- Engine capacity fixed at 16 requests, model length 2048, batched-token ceiling 2048, GPU memory utilization 0.75.
- 32 different prompts; greedy temperature 0, natural EOS, at most 256 output tokens. Same chat template with thinking disabled.
- Closed-loop client concurrency 1/4/8/16: finish a request, admit the next. This is a finite engine workload, not an HTTP server or a Poisson arrival-rate test.
- One complete warmup pass at each concurrency. Three timed repetitions per setting, shuffled concurrency order and prompt order with fixed seeds.
- Batch-invariant mode is recorded explicitly. Do not mix numerical modes in one comparison.

## Correctness checks

1. Run the original eight 64-token prompts with `VLLM_BATCH_INVARIANT=1` in AR, chain, and tree modes. Compare exact token IDs and prompt hashes.
2. `logit_audit.py` returns target top-five log probabilities for each token. Check every selected token is maximal, then compare the distributions at the first differing token under a common prefix. Also compare audit outputs to the no-logprob smoke outputs.
3. Run upstream `tests/v1/spec_decode/test_tree_spec_decode.py` on GPU. Preserve all failures. Its nonuniform/wide-beam configuration tests do not describe this fork's uniform k≤5 PCTree contract. Tests asserting split-KV activation also conflict with batch-invariant mode, which disables split-KV. Hardware resource failures are separate limitations, not passing tests.
4. `gpu_builder_validation.py` compares CPU/GPU tokens and parents for all 12 batch × N settings at the real vocabulary size, and validates parent ordering.
5. `gpu_attention_validation.py` uses Qwen3-4B's actual 32 query heads, 8 KV heads, and head dimension 128 across all 12 settings. It compares ancestor-only attention against the pinned FP32 dense reference, verifies attention leaves paged KV unchanged, and checks exact path-only commit across page boundaries. Run separately in both numerical modes.
6. `analyze_validation.py` compares every timed output against a fixed AR C=1 reference. Matching a finite corpus does not prove universal equivalence.

Target argmax compliance and attention/KV unit tests do not establish bitwise AR equivalence. An unexplained output difference must remain explicit in conclusions.

## Running

All GPU scripts require `--execute`. Use an isolated checkout/environment, pinned offline models, and a bounded Pod lifetime. Run from the project root.

Compare the original smoke outputs before timing. `run_sweep.sh` is the separately labelled exploratory timing path after diagnostic evidence has been collected; it does not waive or claim an exact-token equivalence check passed.

CPU analysis uses the standard library; plots require matplotlib. GPU validation also requires pytest in the pinned vLLM environment.

The sweep runner expects the builder and audit artifacts under `run/validation-v2`. It refuses to overwrite completed JSON files. `PCTREE_PYTHON` can override the environment path.

After activating the prepared GPU environment, collect the prerequisite artifacts:

```bash
export PYTHONPATH="$PWD/vllm:$PWD/src" HF_HOME=/workspace/hf_cache HF_HUB_OFFLINE=1
export VLLM_BATCH_INVARIANT=1 OMP_NUM_THREADS=8
mkdir -p run/validation-v2
for arm in ar chain pctree; do
  python integrations/vllm/gpu_smoke.py --execute --arm "$arm" --batch-size 1 --nodes 32 --checkout "$PWD/vllm" --output "run/validation-v2/invariant-$arm-b1.json"
  python integrations/vllm/logit_audit.py --execute --arm "$arm" --checkout "$PWD/vllm" --output "run/validation-v2/audit-$arm.json"
done
python integrations/vllm/gpu_builder_validation.py --execute --output run/validation-v2/builder-grid.json
for mode in 0 1; do
  VLLM_BATCH_INVARIANT="$mode" python integrations/vllm/gpu_attention_validation.py --execute --checkout "$PWD/vllm" --output "run/validation-v2/attention-grid-$mode.json"
done
python integrations/vllm/analyze_validation.py run/validation-v2
```

Inspect the correctness results before interpreting timings. The exact-token mismatch is not silently converted into a passing result.

```bash
bash integrations/vllm/run_sweep.sh
python integrations/vllm/analyze_validation.py run/validation-v2
python integrations/vllm/plot_validation.py run/validation-v2
```

For a separate default-numerics sweep (never combine it with the invariant timing table):

```bash
PCTREE_RESULTS_DIR="$PWD/run/validation-default" PCTREE_BATCH_INVARIANT=0 bash integrations/vllm/run_sweep.sh
python integrations/vllm/plot_validation.py run/validation-default
```

## Metrics and interpretation

- Client latency starts when admitted by the concurrency limiter; it excludes waiting for a client slot.
- Throughput: delivered tokens / timed client wall time, including streaming and Python metrics collection. NVML startup and JSON serialization between trials are excluded.
- TTFT and decode time: engine request timestamps. Request-mean TPOT = decode time / (output tokens−1); its percentile is not token-level inter-token latency.
- Acceptance: aggregate counters weighted by request-events, not an average of per-request means. Counters are recorded before EOS/length clipping.
- Tree accepted/verified is candidate-node utilization, not a chain-equivalent probability. Report accepted drafts/event alongside this ratio.
- NVML samples are device-wide at 200 ms and include reserved KV. They are neither exact peaks nor HBM bandwidth measurements.
- Three-repeat min/max ranges are observed variability, not confidence intervals. 32 prompts do not support reliable p99 SLO claims.
- Natural EOS and differing outputs can change workload length/content. Compare length caps and actual token totals; treat timing as exploratory until equivalence is resolved.
- No claim about long-context memory pressure, MoE, CUDA-graph performance, or other GPU architectures follows from this short-context experiment.
