# H100 NVL benchmark and profiling pilot

User selected a single H100 NVL (not SXM). All 10 old Pods were confirmed EXITED before renting the new Pod. Existing US-KS-2 network volume is reused. The user stopped the first session and explicitly authorized resuming it. The resumed session hard stop is 2026-12-18 07:16 UTC (Dec 18 02:16 EST); the suite never changes it.

## Scope

- Qwen3-4B target and DSpark Block-7 pinned weights; k=4.
- Eager BF16 Triton attention, adaptive verification and prefix caching off.
- Performance mode uses VLLM_BATCH_INVARIANT=0, matching the prior default sweep; correctness grid also checked with flag=1.
- This is still an exploratory engine comparison: exact AR/PCTree token equivalence is unresolved, and the environment reuses compiled extensions from the existing vLLM wheel.

## Execution order

1. Check CPU/GPU builder parity and attention/KV invariants on H100.
2. Short Tree32/C8 real-model pilot completed 32 requests. The initial cudaProfilerApi capture generated no report, so it does not validate Nsight tracing. Full-process captures in step 4 replace that capture mode.
3. Matched hardware bridge: original concurrency_sweep.py, AR/Chain/Tree8/16/32, C1/4/8/16, capacity16, 32 requests, three repeats. Same finite workload as prior RTX measurements; method order is fixed for this bridge only.
4. Dedicated profiles: Chain/Tree8/Tree32 x C1/8/32, capacity32, 32 requests, max64 tokens. Full-process captures include initialization and warmup; only NVTX ranges prefixed `measured/` and CUDA events from the active measurement window are used for component analysis. Every profiled run is excluded from performance tables.
5. Main pilot: AR/Chain/Tree8/16/32 x C1/4/8/16/32, capacity32. Three repeats with deterministic shuffled method order, each with warmup. 128 timed requests repeat the same 32 prompts four times; these are not 128 independent prompts. Record full-run throughput and a backlog-window delivery throughput that excludes initial fill/final drain.

N24/N48, C2/C64, graph-vs-eager, long contexts and independent 200+ prompt workloads are later extensions, not part of this first queue.

## Profiling interpretation

Dedicated profiling uses spawned engine workers so Nsight can follow the worker process; default fork workers were a likely cause of the initial empty capture. Nsight Systems traces CUDA, NVTX and OS runtime calls. CPU perf hardware sampling is unavailable in this container. Nsight Compute counters are not assumed available merely because the binary is installed.

Opt-in ranges label target backbone/LM head, draft backbone/LM head, Markov embedding/bias, combined chain/tree selection, tree packing, acceptance, KV management, and CPU scheduler. Tree expansion and selection remain combined with their calling selection routine; nested head ranges help attribution but do not constitute a completely disjoint decomposition.

CUDA event records and NVTX ranges are **inclusive**. Do not add nested durations to estimate total latency. Event flushing synchronizes and profiling overhead can alter execution; only unprofiled runs establish throughput. Disabled decorators return the original function, with no per-call wrapper.

Actual runner step request/token counts are included in profiling NVTX names; client concurrency is separately tracked by the workload. P95 TPOT is the percentile of per-request mean token times, not token-level inter-token latency. GPU memory includes reserved KV allocation and is sampled, not an exact peak.

Original source files and instrumentation hashes are preserved on the Pod. Formal profiler events are gated to the post-warmup capture window; the initial pilot includes startup/warmup event records and has no Nsight report. Its completion only validates inference, not capture capability.
