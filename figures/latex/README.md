# URTC · Paper figures

每份原稿都能獨立編譯，已內嵌座標與數據，不需要 GPU、模型或外部圖片。折線圖使用 PGFPlots，並排長條圖使用 TikZ。點選 PDF 可檢視向量版本。

| 圖 | 實驗 | 原稿 | 向量圖 | 資料 |
|---|---|---|---|---|
| 1 | 批次吞吐與 P95 首 token 時間 | [TeX](results.tex) | [PDF](results.pdf) | [固定批次](../../evidence/flagship.csv) |
| 2 | 框架吞吐與 KL | [TeX](frameworks.tex) | [PDF](frameworks.pdf) | [Batch 1](../../evidence/flagship.csv) |
| 3 | 解碼與端到端消融 | [TeX](ablation.tex) | [PDF](ablation.pdf) | [Batch 8](../../evidence/performance.csv) |
| 4 | CUDA Graph 回放與顯存峰值 | [TeX](gpu.tex) | [PDF](gpu.pdf) | [Nsight](../../evidence/profiles.csv) · [NVML](../../evidence/performance.csv) |
| 5 | 生成長度與前綴 KL | [TeX](length.tex) | [PDF](length.pdf) | [速度](../../evidence/lengths.csv) · [品質](../../evidence/prefixes.csv) |
| 6 | Azure 4× 重播 | [TeX](azure.tex) | [PDF](azure.pdf) | [服務測量](../../evidence/azure.csv) |

## 編輯與引用

在此目錄執行 `tectonic results.tex` 或 `pdflatex results.tex` 可重畫單一圖。也可將原稿上傳至 Overleaf。引用已編譯版本時，在論文的導言區加入 `\usepackage{graphicx}`，然後使用下方範例。

```latex
\begin{figure*}[t]
  \centering
  \includegraphics[width=\textwidth]{figures/latex/results.pdf}
  \caption{End-to-end throughput and P95 time to first token for Llama 3.2-3B.}
  \label{fig:urtc-batch}
\end{figure*}
```

要永久修改版型或資料欄位，請編輯 [產生器](../../tools/figures.py)。從專案根目錄執行 `python tools/figures.py --tex-only` 會覆寫六份原稿。省略旗標則同時編譯 PDF 並更新首頁預覽。原稿採 UTF-8，需 TikZ、PGFPlots 1.17 以上與 standalone。

## 主架構圖

[draw.io 原稿](../architecture.drawio) · [SVG](../architecture.svg) · [PDF](../architecture.pdf)

以 draw.io Desktop 開啟後可直接編輯元件、連線與精度表。若程式不在 PATH，可指定 `DRAWIO=/path/to/drawio ./tools/export.sh`。視覺設計參考 [DistServe，OSDI 2024，圖 6](https://www.usenix.org/system/files/osdi24-zhong-yinmin.pdf#page=9) 的階段分流和 [SmoothQuant，ICML 2023，圖 6](https://proceedings.mlr.press/v202/xiao23c/xiao23c.pdf#page=5) 的精度映射，內容依 URTC 的實際選型流程和測量重繪。
