# Mini-Tree v0 — correctness prototype

查核日期：2026-12-17。這版完成建樹、實際 Transformer tree attention、greedy 驗證及 KV 路徑搬移；**尚未接上真實 DSpark checkpoint 的完整生成流程，也尚未整合 vLLM serving**。沒有 GPU benchmark，不能宣稱接受率或速度提升。

## 公開資料查核

| 來源 | 查到的內容 | 對我們的影響 |
| --- | --- | --- |
| [PCTree 論文／附錄](https://arxiv.org/html/2608.02123v1) | arXiv 目前列 v1；公開 parent-conditioned scoring、搜尋、packing、mask、KV gather 與實驗設定 | 足以實作 reference，但本次搜尋未找到作者官方實作連結；不是證明其不存在 |
| [第三方 llama.cpp fork](https://github.com/getraid/llama.cpp-dspark-pctree/tree/dspark-pctree) | 查核 branch head `8aa1aa3ae189539fa4b5fce375824b93f366dba1`；有 `common/dspark-pctree.*`、`common/dspark-pctree-runtime.*`、`tests/pctree/test-dspark-pctree.cpp` | 可參考介面；這次讀取 headers，未編譯或驗證其端到端品質，未複製程式碼 |
| [第三方作者 issue](https://github.com/ggml-org/llama.cpp/issues/27499) | 作者自行標示仍在開發與測試 | 不能當成即插即用、已驗證的 vLLM backend |
| [vLLM #65813](https://github.com/vllm-project/vllm/issues/65813)、[#66753](https://github.com/vllm-project/vllm/issues/66753) | 仍為 open RFC；討論 metadata、attention、accepted-path commit | 尚未確認有可直接套用我們 v0.35.0 的 NVIDIA tree backend，不能只改 speculator 就視為整合完成 |
| [AdaSpark](https://arxiv.org/abs/2610.05774) | 已研究線上學習驗證成本、context effect、接受率及 tree width；論文列 code link | 「隨 context／成本動態調樹寬」本身已不宜作新穎性宣稱，後續需納入相關工作 |

PCTree 附錄的實驗是 PyTorch／Transformers + SDPA，而非我們既有的 vLLM harness。它以共享 backbone 結果加上各 parent 的 Markov 修正來產生候選，並使用深度位置與祖先遮罩。這支持先做獨立 PyTorch 正確性版本的工程選擇，不能直接推論 vLLM 的速度。

## 這版的行為

- 根節點是已決定的 anchor token，`node_budget` **包含根節點**；接受的 draft tokens **不包含根或 bonus**。
- 預設 depth 7、budget 8，與七個 draft token 的 chain 使用相同 verifier node 上限。
- 最多在一個位置做 top-2 分岔；之後兩條分支各自依其 parent 重算 Markov logits，只延伸 top-1。
- 自動分岔需要 confidence 低於 threshold 且 top-1/top-2 log-prob gap 小於 threshold。沒有 confidence 就保持 chain，沒有把 token probability 冒充 confidence head。
- `force_fork_depth` 用於控制實驗，會覆蓋 confidence/margin 判斷。這是消融選項，不是自適應策略效果的證據。
- 依 joint log probability 選取全域前 N 個節點，以 depth／穩定編號打破平手，維持 ancestor closure。這可能縮短原來的主鏈，並非免費加分支。
- 每個 parent 的分數由完整 vocabulary 正規化；不能只對 top-2 重新 softmax。
- Target greedy token 沿樹找 matching child；找不到就輸出 correction，走到葉子則輸出 bonus。處理 EOS 與剩餘輸出長度。
- 真正用一個 Qwen3 forward 驗證整棵 packed tree；兄弟共享 position ID，但各有 KV slot，attention 只看 prefix／自身／祖先。
- KV gather 保留 prefix + root + accepted path，bonus 尚未進 cache，供下一步作 root。也驗證 gather 後繼續生成的 logits。

## 程式位置與執行

- `src/slo_spark/minitree/core.py`：不依賴 Torch 的 builder、topology、mask 與 greedy selection。
- `src/slo_spark/minitree/torch_adapter.py`：DSpark 模型介面 adapter、Qwen3 tree forward、DynamicCache compaction。
- `examples/minitree_smoke.py`：隨機小型 Qwen3 + synthetic Markov drafter，chain／tree 各連續生成 32 tokens，與 AR 完全比對。
- `tests/test_minitree*.py`：分支恢復、200 組 randomized topology／budget 檢查、EOS、長度、Markov parent conditioning、eager／SDPA logits 與 cache continuation。

在 repo 根目錄執行：

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[minitree]'
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python examples/minitree_smoke.py
```

本機測試環境：Python 3.11、Torch 2.16.0、Transformers 4.57.6、CPU float32。Smoke 原始結果存於 `minitree-smoke-result.json`。這不是先前 Runpod 的 vLLM environment；不要用這個依賴清單覆寫既有 Runpod venv。

## DSpark 接點與限制

Adapter 接收已經計算好的單一 request `base_logits[K,V]`、`hidden[K,H]` 與 model wrapper。介面依據先前保存的 vLLM 0.35.0 speculator：`markov_embed(parent)`、`markov_bias(embed)`、`compute_confidence(hidden, embed)`。關閉分岔時已用 synthetic wrapper 驗證與直接 Markov chain 一致；**尚未以真實模型確認 dtype、logit transform 與 confidence shape 的完全一致性**。

目前拒絕 recurrent Markov head 與非 identity draft-to-target vocabulary mapping。單 request、greedy、eager Python 控制流程；使用 CPU transfer 和 stable full-vocabulary sort，尚未做 GPU 最佳化。Qwen3 verifier 限 full attention + DynamicCache + eager／SDPA，版本限定 Transformers 4.57.6。未支持 stochastic exact sampling、batch scheduling、paged KV、CUDA graphs、vLLM worker lifecycle。

## 下一個 GPU 驗收門檻

1. 使用隔離環境載入 Qwen3-4B 與原 DSpark block7，保存 revision、dtype、attention backend。
2. 擷取一次 backbone 的 hidden／base logits；關閉分岔後逐 token 對齊原 DSpark greedy chain。含 logit transform 和詞表 mapping 的檢查不能跳過。
3. Chain、固定位置 mini-tree、confidence-gated mini-tree 使用相同 target verifier 和 node budget，檢查 target AR token equality、EOS、KV continuation。
4. 正確後才做 18 個既有 test prompts 的 paired pilot：記錄 acceptance、node counts、draft／verify／commit 時間與端到端 tokens/s。不能將 synthetic smoke 的 acceptance 當成實驗結果。
5. 有正向 headroom 才投入 vLLM tree backend：metadata、position/mask、temporary KV、accepted-path gather、scheduler accounting、graphs。PyTorch 原型的 wall time不能當成 vLLM 對照。

基礎 branching 與 PCTree 有直接重疊；v0 是研究基礎設施，不是新演算法貢獻的宣稱。
