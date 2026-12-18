# Same-prefix Oracle budget feasibility

This experiment estimates the **acceptance-only upper bound** of request-specific tree budgets. It does not implement an adaptive scheduler or establish throughput gains.

The canonical trajectory is the prior batch-invariant AR C=1 repeat=0 run on 32 handcrafted prompts. Replay each prompt with 0, 16, 32, 64, or 128 canonical continuation tokens, retaining offsets shorter than its recorded output. Each replay reconstructs the prefix from scratch, serially, with the same pinned target/draft weights. This does not reproduce all hidden-state/cache details of an ongoing request.

Run Chain (7 drafts) and PCTree N=8/16/24/32 (N includes root), fixed k=4 and depth 7, eager BF16 Triton attention, adaptive verification off, batch-invariant flag on, prefix caching off. Generate 16 tokens with ignore_eos=True to ensure a full first speculative verification is available. Record detailed ordered per-step counters and retain **only the first** acceptance observation. Counts are before EOS/length clipping, so they are not delivered useful tokens. No latency claims are made from this diagnostic instrumentation.

Require identical prefix token IDs and first emitted root token across all five arms. Exclude and report root mismatches; do not silently mix them. Preserve non-monotonic acceptance curves caused by numerical/shape differences instead of forcing monotonicity.

## Allocation

Use exact multiple-choice knapsack with total cost <= budget, one action per request. Ties prefer smaller total cost. Compare uniform N=8/16/24/32 against the best per-request combination. Separately permit Chain as an 8-node action. Report all-Chain acceptance too; all-Chain consumes less budget than uniform N>8, so greater Oracle acceptance alone does not establish efficiency.

Construct synthetic groups of 4 and 8 distinct prompts at the same continuation offset. Use 100 deterministic shuffled partitions to inspect grouping sensitivity. These reuse observations and are **not independent samples, confidence intervals, or actual concurrent runs**. Keep marginal gains, allocation frequencies, matched-prefix CSV, and concrete examples.

## Reproduce

From the remote project root with the pinned patched vLLM environment and prior AR results present:

```bash
bash integrations/vllm/run_oracle_probe.sh
python integrations/vllm/analyze_oracle.py run/oracle-budget-v1
```

The shell script starts no Pod and changes no stop deadline. It requires a new output directory (existing per-arm output is rejected). The first verification must contain the configured full draft-node count or the probe fails.

Local allocation tests compare against exhaustive enumeration, cover the four-request worked example, and verify that unused budget is not forcibly spent.

A promising Oracle result is necessary but insufficient: next validate predictable gains on held-out prompts, real mixed-tree batch costs, and correctness before claiming an adaptive serving improvement.

A strict sensitivity subset additionally requires identical first eight output tokens across all arms and excludes EOS within the first accepted path. EOS IDs 151645/151643 come from the pinned target generation_config.json. This selected subset is not a substitute for a full correctness proof. Report both draft-only gain and gain after adding one bonus token per request-event.

After the five probe arms finish, validate the newly added N=24 configuration:

```bash
PYTHONPATH="$PWD/vllm:$PWD/src" VLLM_BATCH_INVARIANT=1 \
  /workspace/slo-spark/.venv/bin/python integrations/vllm/oracle_budget_checks.py \
  --execute --checkout "$PWD/vllm" --output-dir "$PWD/run/oracle-budget-v1"
```

This checks CPU/GPU builder parity at B=1 and independent dense-reference tree attention plus exact accepted-path KV commit at B=1 and B=8. It does not establish end-to-end AR token equivalence. The existing general validation scripts retain their prior default grid; new `--nodes`/`--batches` flags permit targeted checks.
