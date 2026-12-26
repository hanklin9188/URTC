# URTC: Unified Recoverability-Guided Transformer Compression

在同一張 RTX 4080 SUPER 16 GB 上，URTC 讓 Llama 3.2-3B 的端到端吞吐比原始 BF16 CUDA Graph **提高 25.3% 至 37.8%**。三個批次選出的配置都通過本次品質檢查。最關鍵的發現是，單請求和大批次值得壓縮的元件不同。

[LaTeX 圖庫](figures/latex/) · [實驗數據](evidence/flagship.csv) · [策略與推導](experiments/transformer_pareto/phase2/README.md) · [選型紀錄](evidence/selection.csv) · [實作](experiments/transformer_pareto/phase2/)

## 為什麼把 Prefill 與 Decode 分開選型

![依批次測量候選策略、驗證品質與選出各階段精度](figures/architecture.svg)

[在 draw.io 編輯](https://app.diagrams.net/#Uhttps%3A%2F%2Fraw.githubusercontent.com%2Fhanklin9188%2FURTC%2Fmain%2Ffigures%2Farchitecture.drawio) · [原始圖檔](figures/architecture.drawio) · [向量 PDF](figures/architecture.pdf)

**圖中的驗證門檻比最終測試更嚴格。** 選型時，穩健 PPL 增幅上限為 0.45%，穩健 KL 上限為 0.0018。另檢查檢索命中遺失率、顯存與首 token 等待。MILP 在每個批次的合格候選中選出驗證吞吐最高的一組，再凍結配置測試。下方各列是測試結果。[選型程式](experiments/transformer_pareto/phase2/run.py) · [門檻實作](experiments/transformer_pareto/phase2/policies.py)

令 $P$ 為同批最後一筆首 token 的抵達時間，$D$ 為此後每個解碼步驟的平均耗時。生成 $L$ 個 token 的整批時間可估為 $\widehat T(L)=P+(L-1)D$。若量化加快 Decode 卻拖慢 Prefill，短回答可能更慢。URTC 將 [KVPareto](https://github.com/hanklin9188/KVPareto) 的 KV 選型擴展到 MLP、Attention 與輸出層，在驗證集量測組合，按批次凍結策略後才測試。

- **Batch 1** 選出 `kv224__head8__ai__dual`。低秩 KV 配合 INT8 輸出層與 Attention，MLP 使用 BF16 Prefill、INT8 Decode。KV 從 896 降至 434 MiB，但整體峰值由 8,624 增至 9,350 MiB。
- **Batch 4、8** 選出 `split`。MLP 使用 FP8 Prefill、INT8 Decode，保留 BF16 KV。Batch 8 的 P95 首 token 等待達 3.57 秒，本組吞吐收益不能直接推論為互動延遲改善。

最終測試的品質門檻為相對 PPL 增幅 ≤ 0.5%、KL ≤ 0.002、BF16 檢索命中遺失率 ≤ 5%。標準 WikiText-2 測量涵蓋 8 段各 128 個續文位置，採單請求 teacher forcing。測試視窗與早期研究有重疊。峰值顯存按 NVML 每 20 ms 取樣。另見 [原始效能](evidence/performance.csv)、[品質探針](evidence/quality.csv)、[生成長度與策略失效](evidence/strategy.csv) 及 [容量](evidence/capacity.csv)。

## 速度與保真度如何取捨

![各批次端到端吞吐與 P95 首 token 延遲](figures/results.png)

固定輸入 8,064 tokens、輸出 128 tokens，greedy，停用前綴快取。同一批請求一起抵達，預熱 2 次後取 5 次中位數。表中為包含 Prefill 的輸出 tokens/s。右圖顯示 P95 首 token 等待時間。Batch 8 下，URTC 讓等待時間從 BF16 的 4.69 秒降至 3.57 秒，但 Batch 1 從 602 ms 增至 642 ms。

<details>
<summary>展開全部 10 種配置的固定批次數據</summary>

| 推論配置 | Batch 1 | Batch 4 | Batch 8 |
|---|---:|---:|---:|
| BF16 CUDA Graph | 60.16 | 112.60 | 134.67 |
| KVPareto QC7 | 61.43 | 120.13 | 146.90 |
| **URTC** | **82.89** | **142.54** | **168.78** |
| 相對 BF16 CUDA Graph | +37.8% | +26.6% | +25.3% |
| vLLM BF16 | 61.44 | 115.49 | 134.32 |
| vLLM FP8 KV | 64.43 | 126.04 | 149.01 |
| vLLM FP8 權重 | 85.77 | 152.29 | 175.01 |
| vLLM FP8 權重與 KV | 90.20 | 168.57 | 199.08 |
| SGLang BF16 | 60.67 | 110.61 | 109.48 |
| SGLang FP8 權重 | 85.63 | 150.34 | 167.23 |
| TensorRT-LLM BF16 | 62.50 | 115.08 | 134.30 |

</details>

### 相近吞吐下，輸出分布偏移多少？

![Batch 1 各框架端到端吞吐與 KL](figures/frameworks.png)

圖中固定 Batch 1，右側 KL 以原始 BF16 CUDA Graph 為參考，數值乘以 1,000，越低越好。W 代表權重精度，KV 代表快取精度。[逐框架結果](evidence/flagship.csv)

**vLLM FP8 權重與 KV 的吞吐最高。** Batch 1 下，URTC 吞吐比它低 8.1%，相對 BF16 的 KL 為 0.001227，較其 0.012048 低 89.8%。Top-1 一致率分別為 98.83% 和 95.51%。外部框架僅在單請求測量品質，未做同等檢索風險評估。

## 消融實驗｜只看 Decode 會選錯配置嗎？

![Batch 8 的完整活躍 Decode 視窗與端到端吞吐](figures/ablation.png)

**會。** Batch 8、8,064 輸入、128 輸出時，QC7 加 INT8 MLP 在全批活躍的 64 步 Decode 視窗達到 **593.2 tok/s**，但 P95 首 token 等待長達 6.13 秒，端到端只剩 126.2 tok/s，低於原始 BF16 的 134.7。

URTC Split 在 Prefill 使用 FP8、Decode 使用 INT8。它的 Decode 為 433.2 tok/s，端到端卻達 **168.8 tok/s**。只把 MLP 全程改成 INT8 則只有 116.1 tok/s。這組消融說明為什麼選型要把兩個階段一起計時。[五次測量的中位數與範圍](evidence/performance.csv)

## GPU 分析｜加速是否伴隨顯存下降？

![Nsight Systems 的單次 CUDA Graph 回放時間與 NVML 峰值顯存](figures/gpu.png)

Batch 1 單次 GPU 回放時間中位數由 **10.41 ms 降至 6.06 ms**，縮短 41.8%。但峰值顯存增加約 0.71 GiB。Batch 8 的 URTC 與 BF16 顯存曲線幾乎重合，兩者僅差 26 MiB。若優先考慮顯存，QC7 在 Batch 8 只用 11.21 GiB，低於 URTC 的 14.53 GiB。

左圖僅取輸出雜湊核對成功、每次追蹤有 127 次回放的 [Nsight Systems 記錄](evidence/profiles.csv)。右圖使用獨立計時實驗的 [NVML 峰值](evidence/performance.csv)，取樣可能漏掉短暫峰值。

## 長度測試｜長回答會改變速度排名嗎？

![Batch 8 不同生成長度的吞吐與累計前綴 KL](figures/length.png)

這組測試改用 **7,168 個輸入 token**，固定 Batch 8，分別生成 32 至 1,024 個 token。128 個輸出時，Split 以 187.3 對 142.4 tok/s 領先 QC7 加 INT8 MLP。到 512 個輸出時兩者排名互換，1,024 個輸出時後者達 427.3 tok/s，超過 Split 的 378.3。

但在兩段獨立續文的單請求品質檢查中，QC7 加 INT8 MLP 有 **4 個檢查點的 KL 超過 0.002**，Split 的 5 個檢查點均低於門檻。主測試通過也不保證每個前綴都通過，Batch 1 所選配置在前 32 個 token 的 PPL 增幅為 0.583%。[長度實測](evidence/lengths.csv) · [前綴品質](evidence/prefixes.csv) · [策略檢查](evidence/strategy.csv)

## 動態請求｜在突發流量下能服務多少請求？

![Azure 四倍到達速率的吞吐與服務達標率](figures/azure.png)

依照 Azure 軌跡中 16 筆請求的到達時間和輸入輸出長度，以本機語料重播。圖中將到達間隔縮至四分之一，取三次重播中位數。每筆請求需同時滿足首 token 等待 ≤ 1.5 秒和最大 token 間隔 ≤ 100 ms。

**URTC Split 有 13/16 筆達標，QC7 有 10/16 筆達標**，吞吐從 214.7 增至 251.3 tok/s。SGLang FP8 權重達到 295.8 tok/s 且 16 筆全數達標。樣本僅涵蓋一段短軌跡，無法代表長期服務表現。[原速與四倍速完整結果](evidence/azure.csv) · [重播軌跡](experiments/recoverable_kv/results/scale/trace.json)

## 重現

### 圖表

六張實驗圖由 [CSV](evidence/) 生成獨立的 [LaTeX 原稿與向量 PDF](figures/latex/)。首頁使用 PDF 直接輸出的 300 dpi PNG。主架構圖以 draw.io 編輯，兩條流程分開執行，避免重畫實驗圖時覆蓋主圖。

```bash
# 安裝 Tectonic 或含 standalone、TikZ、PGFPlots 的 TeX Live 後
python -m pip install pymupdf
python tools/figures.py

# 修改主圖後使用 draw.io Desktop 匯出 SVG 與 PDF
./tools/export.sh
```

### GPU 實驗

以下 GPU 流程使用 Linux、Python 3.11、PyTorch 2.8 CUDA 12.8 與 FlashAttention。請先備妥授權模型與 WikiText-2 raw 的 train、validation、test Arrow 檔。

```bash
python -m pip install -e . scipy matplotlib pyarrow nvidia-ml-py
export PY="$(command -v python)" PLOT_PY="$(command -v python)"
export LARGE=/absolute/path/to/Llama-3.2-3B
export DATA=/absolute/path/to/wikitext-arrow-directory
bash experiments/transformer_pareto/run.sh -m unittest discover -s tests -v
bash phase2.sh --lean
```

外部對照需另外安裝各框架，執行前將 VL、SG、TRT 分別指向 vLLM、SGLang、TensorRT-LLM 獨立環境的 Python 執行檔。追蹤實驗需 Nsight Systems。報表位於 `artifacts/phase2-full/review/index.html`，重複指令會沿用已完成的工作。第一階段的消融實驗入口為 [unified.sh](unified.sh)。本專案保留 [nano-vLLM](https://github.com/GeeeekExplorer/nano-vllm) 衍生實作及 [MIT 授權](LICENSE)。
