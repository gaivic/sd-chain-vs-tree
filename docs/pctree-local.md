# PCTree：本地實作與驗證

> 本頁紀錄早期 CPU 驗證。後續 GPU 結果請見 [H100 NVL 實驗](../experiments/nvl/README.md)。

完成完整 PCTree 的 CPU reference，以及針對一個固定 vLLM 實驗分支的建樹補丁。沒有宣稱真實 DSpark checkpoint、高併發 serving 或 Triton GPU kernel 已通過驗證。

## 實作內容

`src/slo_spark/pctree.py` 實作論文 [Algorithm 1](https://arxiv.org/html/2608.02123v1#S4)：每層對各 parent 展開 k 個孩子、保留當層 joint score 最高的 k 個 frontier 節點，所有產生的候選仍留在池中，最後按 joint score、depth、stable ID 選全域 top-N。k=1 退化為單鏈；N 包含 root。

固定 B=7、k=4 時，候選池有 100 個非 root 節點，加 root 共 101 個，最後選 N=32。這與 Mini-Tree 的「只分岔一次」不同。固定 PCTree baseline 不做 confidence gating；候選建樹不在 EOS 提前截斷，greedy verifier 在接受 EOS 後停止輸出。

沿用 `minitree/core.py` 的樹結構與 greedy selector、`minitree/torch_adapter.py` 的祖先 attention 與 KV compaction。DSpark scorer 現在可指定 top_k=4，但仍限 stateless Markov head、identity vocabulary mapping；真實權重尚待驗證。

## vLLM 補丁

來源：[PR #73224](https://github.com/vllm-project/vllm/pull/73224)，固定 commit `895e7863aac1997fd2f9354efe7083f80dfd2609`。只保存、修改兩個 builder 相關檔案，並保留其 Apache-2.0 授權與 attribution。這是第三方未合併的實驗分支，PR 正確性待辦仍然適用。

原分支在深層限制 fanout，不能以 uniform beam widths=4 直接視為 PCTree。`integrations/vllm/pctree.patch` 的改動：

1. 每層 fanout 與 frontier 都固定 k；預設 k=4，拒絕非 uniform widths。
2. 最終 N 不縮減候選展開範圍，保留論文完整候選池。
3. CPU local top-k 與 frontier tie 使用 stable 排序。GPU fused local top-k 沿用上游，尚待 GPU parity 檢查。

沒有修改 attention kernel、sampler、model runner、KV commit 或 scheduler。這些只是候選復用，尚未被我們在 GPU 上驗證。

**預算限制：** 上游 64-bit ancestor mask 限制最多 62 個 draft 節點，加 root 為 N<=63。第一階段 N=8/16/32 沒問題；不能直接掃 N=64。候選池 100 與最終 verifier 節點數 32 是不同概念。

`prepare_patch.py` 在寫入之前檢查兩個原始碼的內容／hash 對應，遇到未知版本拒絕覆寫，重複套用則不再修改。`manifest.json` 保存原版與補丁後 hash。這只核對兩個檔案，不代表其他引擎檔案均已核對；完整 checkout 必須另外固定在上述 commit。

## 已完成的驗證

- 100 組隨機分布 × 6 種預算，共 600 組建樹結果，對照獨立的 path-based oracle。
- k=1 單鏈退化、重複 token、平手、全域 ancestor closure、retrieve paths、EOS、輸出長度限制。
- 從固定 PR 檔案抽出實際 Python builder 函式，套用補丁後在 CPU 跑 batch=8；384 個 request／設定對照 reference，包含 k=1/2/4、不同 N。
- request 重排後 proposal 必須跟著重排；這是 **batched builder** 測試，不是多請求服務測試。
- 真正的隨機初始化小型 Qwen3：完整 32-node tree 在 eager／SDPA 下，每個節點 logits 與該路徑獨立 forward 相符。
- 用人工控制的候選分數，確認 target 接受第二順位分支且至少接受兩個 draft token，避免「其實從未接受任何分支」的空測試。
- KV 搬移與繼續生成 logits 對照獨立完整前綴；檢查輸入 cache 未被污染。

所有測試都是 CPU；合成候選不代表真實 DSpark 品質。`cpu_probe.py` 僅以 AST 載入指定 Python 函式，避開 CUDA-only imports，**沒有載入或模擬 vLLM verifier／scheduler，也沒有執行 Triton kernel**。

驗證記錄：`pctree-local-validation.json`。執行方式：

```bash
.venv/bin/python scripts/check_local.py
```

## 已準備的 GPU smoke（尚未執行）

`integrations/vllm/gpu_smoke.py` 預設只輸出計畫，不 import vLLM、不載入模型、不使用 GPU。`gpu-smoke-plan.json` 是 batch=8、PCTree N=32 的計畫。

```bash
python integrations/vllm/gpu_smoke.py --arm pctree --batch-size 8
```

未來在隔離 GPU 環境中，先取得完整固定版本的 vLLM checkout，再執行 `prepare_patch.py --check <checkout>` 與 `--apply <checkout>`，安裝該 checkout。不要把這個 PyTorch CPU prototype 的環境直接覆寫既有 vLLM 環境。

真正執行需額外提供 `--execute --checkout <checkout> --output <new-result.json>`。腳本先檢查補丁與實際 import 來源，再載入 pinned Qwen3-4B／DSpark B=7；所有方法先用 Triton attention、eager、固定輸出上限與 disabled prefix caching。分別跑 AR、chain、PCTree；每個 arm 用新 process。

目前腳本只準備離線 batch=1/8 的 token-output smoke，**不等於 HTTP serving concurrency=1/8 的 benchmark**。它保存 prompt hash、tokens、finish reason 與環境資訊；執行成功也不會自動宣稱正確。真實權重輸出比對、非主鏈接受計數與數值差異定位仍是 GPU 階段必做。來源版本的 GPU sampler／引擎啟動相容性也只能到該階段確認。

## 下一步界線

本地能檢查的建樹規則與介面已準備好。下一步需要 GPU 才能驗證：真實 backbone 接線、BF16／GPU top-k parity、Triton tree attention、paged KV commit、多 request lifecycle。完成正確性驗收後，才啟動高負載效能實驗。
