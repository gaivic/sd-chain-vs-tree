# Oracle budget feasibility: 2026-12-17

775 serial replays: 155 canonical prefixes from 32 prompts, Chain and PCTree N=8/16/24/32. All prefix IDs and emitted root tokens match. These are first-verification acceptance measurements, not concurrent throughput measurements.

For synthetic groups of four requests with a 64-node cap, exact tree-only allocation increases accepted drafts by **5.60%** over uniform N16; including one bonus token reduces the relative progress gain to **4.67%**. Mean nodes actually used are **12.41/request**, 22.4% below uniform N16. Allowing Chain as another 8-node option gives 5.88% draft gain. Eight-request/128-node tree-only groups give 6.53% draft gain.

95/155 prefixes already attain their N32 acceptance at N8. The per-prefix hindsight minimum budget retaining maximum observed acceptance averages 13.21 nodes, 58.7% below N32, without an additional per-group cap. This is node-count potential, not measured runtime or VRAM savings.

The strict subset with identical first eight emitted tokens across all arms has 151 prefixes and 5.56% gain at four requests/64 nodes. No measured accepted path contains EOS; no acceptance curve decreases with N. Exact AR equivalence remains unresolved.

![Oracle](oracle.png)

Grouping uses 100 deterministic shuffled partitions per continuation offset, with distinct prompts within a group. Repeated groupings reuse observations and are not independent samples or confidence intervals. Cold-prefix reconstruction differs from natural continuous serving states. Mixed-size batch padding, time costs, and predictive feasibility have not been measured.

N24 mechanism checks: builder B1 parity passes; attention/KV B1 and B8 pass (maximum absolute attention-output error 0.015625, tolerance 0.025; exact KV invariants). Local 31 tests pass, including exhaustive allocation comparison.

See [protocol](../../oracle-budget.md), [analysis](analysis.json), and [prefix table](prefix-acceptance.csv). The full raw archive is retained in the local deliverable and on the Pod; its SHA256 is recorded here. Failed initial tokenizer-format attempt is retained separately in the raw logs.
