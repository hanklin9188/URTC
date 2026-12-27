# URTC · Paper figures

Each source file embeds its data and coordinates and compiles independently without a GPU, model or external images. The line charts use PGFPlots and the grouped bars use TikZ. Open the PDFs for vector versions.

| Figure | Experiment | Source | Vector | Data |
|---|---|---|---|---|
| 1 | Batch throughput and P95 time to first token | [TeX](results.tex) | [PDF](results.pdf) | [Fixed batches](../../evidence/flagship.csv) |
| 2 | Framework throughput and KL | [TeX](frameworks.tex) | [PDF](frameworks.pdf) | [Batch 1](../../evidence/flagship.csv) |
| 3 | Decode and end-to-end ablation | [TeX](ablation.tex) | [PDF](ablation.pdf) | [Batch 8](../../evidence/performance.csv) |
| 4 | CUDA Graph replay and peak GPU memory | [TeX](gpu.tex) | [PDF](gpu.pdf) | [Nsight](../../evidence/profiles.csv) · [NVML](../../evidence/performance.csv) |
| 5 | Generation length and prefix KL | [TeX](length.tex) | [PDF](length.pdf) | [Speed](../../evidence/lengths.csv) · [Quality](../../evidence/prefixes.csv) |
| 6 | Azure replay at 4× arrival rate | [TeX](azure.tex) | [PDF](azure.pdf) | [Serving results](../../evidence/azure.csv) |

## Editing and embedding figures

Run `tectonic results.tex` or `pdflatex results.tex` in this directory to rebuild one figure. You can also upload the source to Overleaf. To include a compiled PDF in a paper, add `\usepackage{graphicx}` to the preamble and use the following example.

```latex
\begin{figure*}[t]
  \centering
  \includegraphics[width=\textwidth]{figures/latex/results.pdf}
  \caption{End-to-end throughput and P95 time to first token for Llama 3.2-3B.}
  \label{fig:urtc-batch}
\end{figure*}
```

For lasting layout or data changes, edit the [generator](../../tools/figures.py). Running `python tools/figures.py --tex-only` from the repository root overwrites all six sources. Omit the flag to compile the PDFs and refresh the previews. The UTF-8 sources require TikZ, PGFPlots 1.17 or later and standalone.

## Architecture diagram

[draw.io source](../architecture.drawio) · [SVG](../architecture.svg) · [PDF](../architecture.pdf)

Open the diagram in draw.io Desktop to edit components, connections and the precision table. If draw.io is outside your PATH, use `DRAWIO=/path/to/drawio ./tools/export.sh`. The layout draws on the phase separation in [DistServe, OSDI 2024, Figure 6](https://www.usenix.org/system/files/osdi24-zhong-yinmin.pdf#page=9) and precision mapping in [SmoothQuant, ICML 2023, Figure 6](https://proceedings.mlr.press/v202/xiao23c/xiao23c.pdf#page=5). The diagram depicts URTC's own selection procedure and measurements.
