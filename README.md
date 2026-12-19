# Chain or Tree? Acceptance and Throughput in Batched Speculative Decoding

Does verifying more promising continuations make generation faster? We compared
a linear draft with probability-ranked candidate trees (PCTree) using
Qwen3-4B and a DSpark block-7 drafter on a single H100 NVL per run.

**Chain delivered the highest throughput at all seven tested concurrency levels.**
At 16 concurrent requests, Tree-8 delivered 5.39 output tokens per verification
event versus 5.23 for Chain. Its event rate fell from 1,167 to 564 events/s.
The extra tokens per event fell short of compensating for that slowdown.

[Reproduce the measurements](experiments/nvl/README.md) ·
[Download trial data](experiments/nvl/trials.csv) ·
[Inspect the vLLM patches](integrations/vllm/README.md)

## Main experiment · H100 NVL, host A

Output tokens/s, pooled across three runs of 240 prompts per cell. **C** is
client concurrency. Tree sizes include the root. Chain verifies a root and
seven draft positions. AR is the autoregressive baseline.

| C | AR | Chain | Tree-8 | Tree-16 | Tree-24 | Tree-32 | Tree-48 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 243.4 | **870.7** | 311.3 | 350.6 | 330.7 | 362.2 | 375.8 |
| 2 | 471.4 | **1550.4** | 555.9 | 648.0 | 658.2 | 650.6 | 686.2 |
| 4 | 886.4 | **2562.0** | 986.1 | 1221.5 | 1307.2 | 1264.3 | 1178.6 |
| 8 | 1647.3 | **4246.2** | 1240.7 | 2359.3 | 2182.8 | 2220.7 | 2149.8 |
| 16 | 2686.4 | **6107.1** | 3044.3 | 3782.0 | 3446.5 | 3553.0 | 3361.9 |
| 32 | 4171.6 | **8242.7** | 5033.4 | 6382.4 | 5264.6 | 4895.2 | 3737.6 |
| 64 | 6622.0 | **10437.2** | 4669.9 | 7845.9 | 6292.2 | 5065.4 | 3661.8 |

The [full grid](experiments/nvl/grid.csv) includes total tokens, wall time,
verification counts and the range across repeats. Concurrency changed the
best tree budget. Tree-48 led the trees at C=1, while Tree-16 led at C=64.

## Why did Tree-8 trail Chain?

After acceptance, the experimental vLLM tree path copies the accepted keys
and values into the KV cache. We replaced 36 per-layer kernel launches with
[one cross-layer launch](integrations/vllm/slo_fused_commit.py) and repeated
the comparison on **host B**, another H100 NVL. Each row uses its own matched
baselines. Absolute throughput differed substantially between hosts.

| C | Repeats | Chain tok/s | Tree-8 tok/s | Fused Tree-8 tok/s | Gain over Tree-8 |
|---:|---:|---:|---:|---:|---:|
| 1 | 3 | 858.0 | 809.3 | 824.5 | +1.9% |
| 16 | 3 | 7403.8 | 6499.5 | 7132.8 | +9.7% |
| 16 | 5, reverse order | 7345.3 | 6476.7 | 7169.6 | +10.7% |

In the reverse-order check, fusion recovered **79.8% of the gap** on host B.
That implicates KV commit overhead at C=16. The experiment leaves the much
larger gap on host A partly unexplained. [Timings and caveats](experiments/nvl/README.md#interpreting-the-traces)

> **Correctness is still open.** In a separate greedy audit, Tree-8 differed
> from AR on 12 of 32 prompts. These measurements characterize the tested
> implementations. They do not establish lossless decoding or equal output quality.

## Check the results locally

Python 3.10+ is enough to recalculate both tables from the released trials.
No GPU, model weights or network access are needed for this check.

```bash
python3 experiments/nvl/verify.py
```

To run the CPU reference tests and preview a GPU configuration without starting an engine:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m unittest discover -s tests -v
python integrations/vllm/h100_sweep.py --arm pctree --nodes 8 --cuda-graph
```

## Repository guide

- [CPU PCTree reference](src/slo_spark/pctree.py) and [builder validation](docs/pctree-local.md)
- [Pinned vLLM integration](integrations/vllm/README.md) and [sweep driver](integrations/vllm/h100_sweep.py)
- [H100 NVL data, methodology and reproduction](experiments/nvl/README.md)
- Earlier work on [Mini-Tree](docs/minitree-v0.md), [oracle allocation](docs/oracle-budget.md)
  and [SLO scheduling](docs/spec-v1.txt). The Python package retains its original
  `slo_spark` import path for compatibility.
