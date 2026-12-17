# Chain / PCTree：第一輪深層量測

這是暖機後的 offline eager 比較，不是正式高負載 serving 結論。輸出一致性尚未解決；所有效能結果暫列 exploratory。

## 執行

檔案已準備於 `/workspace/pctree-20261217/integrations/vllm/`。先結束其他 GPU 實驗，再手動執行：

```bash
cd /workspace/pctree-20261217
bash integrations/vllm/run_benchmark.sh
```

它依序跑 AR、chain、PCTree，batch 1 和 8；每組有 1 輪完整暖機、3 輪量測，使用相同 8 題與 256-token 上限，關掉自訂 tree trace，統一 max_num_batched_tokens=2048。每組獨立 process，輸出目錄 `run/bench-<UTC timestamp>`。不啟動／停止 Pod，也不延長 stopAt。若離本次 Pod 原定 2026-12-17 21:27:54 UTC 硬停機不足 15 分鐘，就不啟動下一項。這個 runner 是本次租用專用；不要當作未來通用排程器。

為控制產生工作量，runner 明確使用 `--fixed-length`，即 ignore_eos=True。EOS 後可能繼續產生文字，這是固定工作量的診斷，不是自然結束的回答品質測試。自然 EOS 測試可個別執行 benchmark.py 並省略該旗標，另存目錄，不能與 fixed-length 混算。

每輪完成即保存 JSON。失敗看對應 .log；不覆寫既有檔案。程式準備完畢時只做過 CPU 檢查，尚未實際執行新 GPU benchmark。若引擎沒有回傳某項指標，報告標 N/A 並留下警告，不能把缺值當成零。

## 指標定義

| 指標 | 定義／用途 |
|---|---|
| Accepted drafts/event | 接受 draft tokens 總數 / request verification events；不含 bonus |
| τ incl. bonus | 1 + 上項；傳統含 bonus 的平均接受長度，非精確最終輸出數 |
| Accepted/proposed | 接受 draft tokens / 提案 draft nodes；不含 root |
| Accepted/verified | 接受 draft tokens / 真正送 target 驗證的 draft nodes；不含 root |
| Verified nodes/accepted | 每個接受的 draft token 花了多少驗證節點；不等於 FLOPs 或秒數 |
| Zero-accept fraction | 一個 draft 都沒接受的 request-event 比例 |
| Acceptance histogram | 0、1、2…個 accepted draft 的事件分布；另存逐事件 accepted/drafted/verified |
| Output tok/s | 所有最終回傳 tokens / 暖機後 generate() wall time；含 prefill、排程、decode、返回開銷 |
| TTFT | 引擎 frontend 記錄的首 token 延遲；含排隊、prefill，非純 kernel 時間 |
| Decode ms | 每題 engine core last_token_ts - first_token_ts；可能含 decode 期間排程／搶占 |
| Mean TPOT | 每題 decode ms / (最終 token 數 - 1)；報此 request mean 的 p50/p95，非逐 token ITL p95 |
| Preemptions | 引擎記錄的 request preemptions |
| GPU memory | NVML 每 200ms 取樣的整卡使用量最大值；含 KV 配置，非精確 peak，非單一 request 用量 |
| Run variability | 每輪 tok/s 與中位數、範圍；3 輪僅是初步重複測量 |

不能只用 acceptance rate 判斷優劣。Tree 的其他分支大多本來就不會被接受，所以分母較大；必須一起看 τ、驗證節點消耗及時間。不要將 tree 的 per-position counter 解讀成深度準確率。

## 實作來源與界線

對固定 PR commit `895e7863aac1997fd2f9354efe7083f80dfd2609` 讀過以下原始碼：

- `vllm/v1/metrics/stats.py`：RequestSpecDecodeMetrics 與 RequestStateStats。
- `vllm/v1/core/sched/scheduler.py`：接受計數在 EOS／長度裁切之前更新。
- `vllm/v1/worker/gpu/model_runner.py`：drafted 與 verified 計數。
- `vllm/v1/engine/output_processor.py`：完成時輸出 per-request metrics。

兩種方法都開引擎內建 detailed metrics，沒有新增每事件 GPU→CPU 同步與寫檔。這仍有 instrumentation 成本，正式極致效能應另做關閉後的對照。

目前輸出品質差異、既有 compiled extensions 與 pinned Python source 混用仍是限制。只有 8 個 unique prompts，不能泛化到所有工作負載，也不能以這點樣本宣稱可信的 p99。

## 下一階段要另外做的數據

- 在正確性定位後擴充真實、較多樣的 prompts 與 context lengths。
- 使用統一設定的 HTTP serving/request-rate 掃描取得系統吞吐與排隊延遲。
- 對獨立短診斷跑 profiler，拆 target forward、drafter backbone、Markov 建樹、KV commit 的 CUDA 時間；不把 profiler run 的 latency 與正常跑混比。
- HBM bandwidth、kernel occupancy 與 memory stall 需要硬體 profiler；NVML utilization 不能代替。
