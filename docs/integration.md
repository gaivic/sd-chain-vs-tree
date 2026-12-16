# vLLM integration gate

Verified upstream surfaces:
- https://github.com/vllm-project/vllm/blob/main/vllm/v1/worker/gpu/spec_decode/adaptive_verification.py
- https://vllm.ai/blog/2026-08-14-dspark-adaptive-verification
- https://arxiv.org/abs/2607.05147

These moving references are discovery evidence, not a reproducible environment.
Pin an immutable vLLM SHA and model/drafter revision before GPU work. Record
CUDA, driver, torch, Triton, GPU, backend and graph mode in the run manifest.
The published reproduction uses a different target and hardware; it does not
establish Qwen3-4B + H100 support. Exact drafter checkpoint remains unverified.

1. Inspect backend guards and checkpoint confidence-head support at pinned SHA.
2. Confirm actual device-decided query length and FULL variable-length graph
   support. Capture startup logs; unsupported backend means blocked, not fallback.
3. Run original DSpark first; record per-workload allocation, acceptance and TPOT.
4. Preserve unweighted budget selection. Apply (1 + lambda) only during current
   confidence slot allocation in assign_draft_token_budget. Never weight inputs
   used by the original total-budget cost optimization.
5. Store priorities by stable request identity; map into device request slots.
   Clear state on completion, cancellation and slot reuse. Define delivery
   observation location and clock explicitly. Do not infer delivery from scheduling.
6. Preallocate device priority storage and transfer asynchronously. Do not call
   the CPU reference in the GPU path. Audit graph capture and synchronization.
7. Differential-test zero priorities against upstream, including ties, zero
   confidences, ragged capacities, empty batches and boundary budgets. Verify
   exact B and prefix validity. Test rejection semantics before performance work.

Feedback convention: first delivery starts the clock (TTFT excluded); each later
burst contributes elapsed seconds / newly delivered tokens. EMA starts from the
first measured gap. Request TPOT for evaluation is (last - first)/(N - 1), only
for N >= 2; retain raw burst timestamps and counts. Burst proxy is an explicit
initial choice and must be assessed for bias. No updates without delivery yet.

GPU milestone acceptance: original adaptive run succeeds on verified hardware,
priority intervention changes request allocation at identical B, lambda=0 matches
upstream, sampling path unchanged, and trace overhead measured. None achieved yet.
