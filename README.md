# SLO-Spark
Latency-Aware Verification Budget Allocation for Parallel Speculative Decoding.
COMS 4776 Category 2 exploratory research.

## Status
The full PCTree CPU reference and pinned experimental vLLM builder patch are
available in [docs/pctree-local.md](docs/pctree-local.md). GPU kernels,
real-weight tree integration and serving performance remain unvalidated.

The original fixed-budget SLO allocator remains a CPU reference without
performance claims. Its frozen proposal is in `docs/spec-v1.txt`.

## Quick start
```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e .
python -m unittest discover -s tests -v
python examples/smoke.py
```
The smoke output is synthetic and is not evidence of latency improvement.

## Scope
Keep DSpark's original total draft-verification budget B and change only its
allocation. Keep drafter, target and rejection sampling unchanged. The CPU
allocator uses weighted prefix survival and deterministic ties. It supports
ragged capacities and validates exact budget feasibility. Zero priorities give
the confidence-only reference baseline; fixed priorities give static weighting.

## Next milestone
See `docs/integration.md`: verify Qwen3-4B / pretrained Block-7 drafter /
single H100 backend compatibility before renting a GPU. Do not substitute
non-adaptive speculation and label it DSpark adaptive verification.

## Experiment plan
Four arms: autoregressive, original DSpark, static weighting, feedback weighting.
Concurrency 4/8/16 (optional 32), coding/math/conversation, identical arrival
schedule, weights, decoding settings and SLO assignments. Start by checking H1.
Report completed compliant requests / measurement duration, attainment,
request TPOT p50/p95, output tokens / duration, allocation, accepted length,
controller overhead and GPU verification latency. Track failures and censored
requests explicitly. Freeze SLOs before evaluation and separate tuning traffic.
A 5–10% throughput loss ceiling is a target, not a measured result.
## Mini-Tree prototype

The independent Mini-Tree correctness prototype is documented in
[docs/minitree-v0.md](docs/minitree-v0.md). It includes a single-fork builder,
greedy verification, Qwen3 tree attention and KV path compaction tests. It is
not yet a pretrained DSpark integration or a vLLM serving backend.
