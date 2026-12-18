"""Render measured acceptance oracle results; no throughput claim."""
import argparse,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
 p=argparse.ArgumentParser();p.add_argument('directory',type=Path);a=p.parse_args();d=a.directory.resolve();s=json.loads((d/'analysis.json').read_text())
 g=lambda n,chain=False:next(r for r in s['groups'] if r['group_size']==4 and r['uniform_nodes']==n and r['allow_chain']==chain)
 fig,axes=plt.subplots(1,3,figsize=(16,4.8))
 names=['Chain','N8','N16','N24','N32'];keys=['chain','pctree8','pctree16','pctree24','pctree32']
 means=[s['mean_accepted'][k] for k in keys]
 axes[0].bar(names,means,color=['#555555','#0072B2','#009E73','#CC79A7','#D55E00'])
 axes[0].set_ylabel('Mean accepted draft tokens / first verify');axes[0].set_title('Same-prefix outcomes')
 for i,v in enumerate(means):axes[0].text(i,v+.03,f'{v:.2f}',ha='center')
 for pair,color in [('8_to_16','#0072B2'),('16_to_24','#009E73'),('24_to_32','#D55E00')]:
  hist=s['marginal_histograms'][pair];xs=sorted(map(int,hist));axes[1].plot(xs,[hist[str(x)] for x in xs],marker='o',label=pair.replace('_to_',' → '),color=color)
 axes[1].set_xlabel('Additional accepted drafts');axes[1].set_ylabel('Matched prefixes');axes[1].set_title('Marginal benefit of extra nodes');axes[1].legend()
 xs=[8,16,24,32]
 axes[2].plot(xs,[g(n)['uniform_accepted']/g(n)['groups']/4 for n in xs],'o-',label='Uniform tree')
 axes[2].plot(xs,[g(n)['oracle_accepted']/g(n)['groups']/4 for n in xs],'o-',label='Tree-only oracle')
 axes[2].plot(xs,[g(n,True)['oracle_accepted']/g(n,True)['groups']/4 for n in xs],'o--',label='Oracle incl. Chain')
 axes[2].plot(xs,[g(n)['chain_accepted']/g(n)['groups']/4 for n in xs],':',label='All Chain (8 nodes each)',color='#555555')
 axes[2].set_xticks(xs);axes[2].set_xlabel('Budget per request (4-request synthetic groups)');axes[2].set_ylabel('Accepted drafts / request');axes[2].set_title('Oracle upper bound, not speedup');axes[2].legend(fontsize=8)
 for ax in axes:ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
 fig.suptitle(f"PCTree budget feasibility: {s['matched_prefixes']} matched prefixes / {s['unique_prompts']} prompts\nSerial first-verification replay; repeated synthetic groupings are not independent samples")
 fig.tight_layout();fig.savefig(d/'oracle.png',dpi=150);fig.savefig(d/'oracle.pdf');plt.close(fig)
 main=g(16);mix=g(16,True);strict=s['strict_sensitivity']
 minimum_nodes=sum(int(n)*count for n,count in s['smallest_best_tree_budget'].items())/s['matched_prefixes']
 lines=['# Per-request Tree Budget：Oracle 可行性實驗','',
  '**這是接受量的事後上限實驗，沒有實作 adaptive scheduler，也沒有量到 adaptive throughput 加速。**','',
  f"五個方法均完成。共 {s['matched_prefixes']} 個跨方法 prefix/root 一致的前綴，來自 {s['unique_prompts']} 題；root 不一致排除 {len(s['excluded_root_mismatch'])} 個。每題從固定 AR 軌跡取 offset 0/16/32/64/128，超過原輸出長度者不取。每個 prefix 在 Chain、N8/16/24/32 各自冷啟前綴重建後，取第一輪完整驗證的接受數。",'',
  f"主要結果：4 個 request、總預算 64 nodes 時，tree-only Oracle 相對均勻 N=16 的 draft 接受量增加 **{main['oracle_gain_pct']:.2f}%**；加上每輪一個 bonus 後，進展量增幅為 **{main['gain_including_one_bonus_pct']:.2f}%**。這兩個比例都不是解碼加速。",'',
  f"若允許 Chain 也是可選動作（成本 8），接受量相對均勻 N=16 增幅為 {mix['oracle_gain_pct']:.2f}%。tree-only Oracle 相對全 Chain 的接受量增幅為 {main['oracle_vs_chain_pct']:.2f}%，但 Chain 只用每 request 8 nodes，不能把不同成本的接受量直接解讀為效能優劣。",'',
  f"![Oracle results]({d/'oracle.png'})",'',
  '## 解讀：接受量增幅有限，減少無效節點更值得追查','',
  f"{s['smallest_best_tree_budget'].get('8',0)}/{s['matched_prefixes']} 個前綴在 N=8 就已達到 N=32 的接受量。若事後為每個前綴選擇達到其最佳接受量的最小 N，平均只需 {minimum_nodes:.2f} nodes，相對固定 N=32 少 {100*(1-minimum_nodes/32):.1f}%。這是沒有額外 group 上限限制的節點數上限分析，不是實測時間或 VRAM 節省。",'',
  f"4-request/64-node 約束下，Oracle 平均實際使用 {main['mean_nodes_per_request']:.2f} nodes/request，相對均勻 N16 少 {100*(1-main['mean_nodes_per_request']/16):.1f}%，同時增加上述接受量。固定總節點不等於固定 GPU 成本，尤其 mixed-size batch 的 padding 可能吃掉收益。",'',
  '目前支持用小型 held-out 預測實驗追查哪些狀態值得擴樹；尚不足以直接投入完整排程器或宣稱能贏過 Chain。這些分配是每個 request 當下的解碼狀態，不是每道題目的永久標籤。','',
  '## 同一批前綴的平均接受量','',
  '| 方法 | 每輪接受 draft tokens |','|---|---:|']
 for label,key in zip(names,keys):lines.append(f"| {label} | {s['mean_accepted'][key]:.3f} |")
 lines+=['','## 四請求的分配上限','','| 平均預算 N | 均勻接受量/request | Oracle 接受量/request | 接受量增幅 | 實際平均使用 nodes/request |','|---:|---:|---:|---:|---:|']
 for n in xs:
  r=g(n);lines.append(f"| {n} | {r['uniform_accepted']/r['groups']/4:.3f} | {r['oracle_accepted']/r['groups']/4:.3f} | {r['oracle_gain_pct']:.2f}% | {r['mean_nodes_per_request']:.2f} |")
 lines+=['',f"預算 64 時，有 {100*main['groups_improved_fraction']:.1f}% 的合成 group 比均勻分配接受更多。最佳解只要求不超過預算；接受量相同時選較少節點。",'',
  '## 數值與 EOS 敏感度','',
  f"- {s['common_first8_prefixes']}/{s['matched_prefixes']} 個前綴的五方法前 8 個輸出 token 完全一致。",
  f"- {s['nonmonotone_prefixes']} 個前綴的接受量並非隨 N 單調增加；未人工平滑或修正。",
  f"- {s['eos_affected_prefixes']} 個前綴至少有一個方法在首輪接受路徑碰到 EOS。主分析使用 ignore_eos=True 與截斷前 counters，不能當成實際交付 tokens。",
  f"- 嚴格子集（前 8 tokens 一致且無上述 EOS）剩 {strict['prefixes']} 個前綴；同樣 4 requests/64 nodes 的 Oracle 接受量增幅：{strict['gain_pct']:.2f}%。這是選擇後子集，不能代替完整正確性證明。",'',
  '## 具體分配例子（預先固定第一個 grouping seed 中收益最大的例子）','']
 if s['examples']:
  e=s['examples'][0];lines+=['| Prompt | Offset | N8 | N16 | N24 | N32 | Oracle 選擇 |','|---:|---:|---:|---:|---:|---:|---|']
  for row,label in zip(e['rows'],e['allocation']):lines.append(f"| {row['prompt_index']} | {row['offset']} | {row['pctree8']} | {row['pctree16']} | {row['pctree24']} | {row['pctree32']} | {label} |")
  lines += ['',f"均勻 N16 接受 {e['baseline']}，Oracle 接受 {e['accepted']}，使用 {e['nodes']}/64 nodes。這個挑選的例子不代表平均收益。"]
 lines+=['','## 範圍與下一步','',
  '- 硬體沿用單張 RTX PRO 4500 Blackwell Server Edition；固定 Qwen3-4B/DSpark block7 權重、k4/depth7、BF16 eager、Triton attention、batch-invariant flag、AV off。',
  '- 每個 offset 用不同 prompts 合成 4/8 request groups；100 種固定種子的分組重複使用資料，不是獨立樣本或信賴區間，也不是實際併發排程。',
  '- 前綴冷重建不等於自然連續解碼的全部 KV/hidden-state 狀態；prefix/root 一致也不保證不同樹形的 target 數值相同。',
  '- 固定 nodes 不等於固定 GPU 時間；尚未測 mixed-size tree batch 的 padding、建樹、驗證與 KV 成本。',
  '- Oracle 事後知道 acceptance，並非能部署的預測器；下一步才是用解碼前可得特徵，在 held-out prompts 上預測邊際收益。',
  '- PCTree 與 AR 的逐 token 等價問題仍未結案。這一輪不宣稱解決該問題。','',
  f"[逐前綴 acceptance 表]({d/'prefix-acceptance.csv'}) · [完整分析與 8-request 結果]({d/'analysis.json'})",'']
 if (d/'builder24.json').exists() and (d/'attention24.json').exists():
  b=json.loads((d/'builder24.json').read_text());att=json.loads((d/'attention24.json').read_text())
  assert len(b)==1 and all(r['tokens_equal'] and r['parents_equal'] and r['valid_parent_order'] for r in b)
  assert len(att)==2 and all(r['cache_unchanged_during_verify'] and r['accepted_path_only_commit_exact'] for r in att)
  lines+=['## 新增 N=24 驗證','',f"CPU/GPU builder B1：1/1 通過。Qwen3-4B 形狀的 attention/KV B1、B8：2/2 通過；最大 attention-output absolute error {max(r['max_abs_error'] for r in att):.6f}（atol/rtol 各 0.025），KV 驗證期間不變與接受路徑寫回均 exact。本地 31 個測試通過，包括 Oracle 與窮舉比對。",'']
 lines += [f"[原始量測與日誌]({d/'raw-results.tar.gz'})（含最初 tokenizer 格式錯誤的失敗日誌；有效量測使用修正版）。",'']
 (d/'REPORT.md').write_text('\n'.join(lines));print(d/'REPORT.md')
if __name__=='__main__':main()
