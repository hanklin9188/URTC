# URTC
**Unified Recoverability-Guided Transformer Compression**

在同一張 RTX 4080 SUPER 16 GB 上，URTC 讓 Llama 3.2-3B 的端到端吞吐比原始 BF16 CUDA Graph **提高 25.3% 至 37.8%**。三個批次選出的配置都通過本次品質檢查。最關鍵的發現是，單請求和大批次值得壓縮的元件不同。

[實驗數據](evidence/flagship.csv) · [策略與推導](experiments/transformer_pareto/phase2/README.md) · [選型紀錄](evidence/selection.csv) · [實作](experiments/transformer_pareto/phase2/)

![各批次端到端吞吐與單請求 KL](figures/results.png)

## 速度與保真度如何取捨

固定輸入 8,064 tokens、輸出 128 tokens，greedy，停用前綴快取。同一批請求一起抵達，預熱 2 次後取 5 次中位數。表中為包含 Prefill 的輸出 tokens/s。右圖的 KL 以 BF16 為參考，顯示值乘以 1,000。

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

**vLLM FP8 權重與 KV 的吞吐最高。** Batch 1 下，URTC 吞吐比它低 8.1%，相對 BF16 的 KL 為 0.001227，較其 0.012048 低 89.8%。Top-1 一致率分別為 98.83% 和 95.51%。外部框架僅在單請求測量品質，未做同等檢索風險評估。

## 為什麼把 Prefill 與 Decode 分開選型

![從基準測量、配置搜尋到凍結測試](figures/architecture.svg)

令 P 為首 token 等待時間，D 為後續平均 token 間隔，生成 L 個 token 約需 **P + (L − 1)D**。若量化加快 Decode 卻拖慢 Prefill，短回答可能更慢。URTC 將 [KVPareto](https://github.com/hanklin9188/KVPareto) 的 KV 選型擴展到 MLP、Attention 與輸出層，在驗證集量測組合，按批次凍結策略後才測試。

- **Batch 1** 選出 `kv224__head8__ai__dual`。低秩 KV 配合 INT8 輸出層與 Attention，MLP 使用 BF16 Prefill、INT8 Decode。KV 從 896 降至 434 MiB，但整體峰值由 8,624 增至 9,350 MiB。
- **Batch 4、8** 選出 `split`。MLP 使用 FP8 Prefill、INT8 Decode，保留 BF16 KV。Batch 8 的 P95 首 token 等待達 3.57 秒，本組吞吐收益不能直接推論為互動延遲改善。

品質門檻為相對 PPL 增幅 ≤ 0.5%、KL ≤ 0.002、BF16 檢索命中遺失率 ≤ 5%。標準 WikiText-2 測量涵蓋 8 段各 128 個續文位置，採單請求 teacher forcing。測試視窗與早期研究有重疊。峰值顯存按 NVML 每 20 ms 取樣。另見 [原始效能](evidence/performance.csv)、[品質探針](evidence/quality.csv)、[生成長度與策略失效](evidence/strategy.csv) 及 [容量](evidence/capacity.csv)。

## 重現

僅重畫首頁請執行 `python -m pip install matplotlib && python tools/figures.py`。以下 GPU 流程使用 Linux、Python 3.11、PyTorch 2.8 CUDA 12.8 與 FlashAttention。請先備妥授權模型與 WikiText-2 raw 的 train、validation、test Arrow 檔。

```bash
python -m pip install -e . scipy matplotlib pyarrow nvidia-ml-py
export PY="$(command -v python)" PLOT_PY="$(command -v python)"
export LARGE=/absolute/path/to/Llama-3.2-3B
export DATA=/absolute/path/to/wikitext-arrow-directory
bash experiments/transformer_pareto/run.sh -m unittest discover -s tests -v
bash phase2.sh --lean
```

外部對照需另外安裝各框架，執行前將 VL、SG、TRT 分別指向 vLLM、SGLang、TensorRT-LLM 獨立環境的 Python 執行檔。追蹤實驗需 Nsight Systems。報表位於 `artifacts/phase2-full/review/index.html`，重複指令會沿用已完成的工作。第一階段的消融實驗入口為 [unified.sh](unified.sh)。本專案保留 [nano-vLLM](https://github.com/GeeeekExplorer/nano-vllm) 衍生實作及 [MIT 授權](LICENSE)。
