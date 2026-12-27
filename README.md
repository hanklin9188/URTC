# URTC: Unified Recoverability-Guided Transformer Compression

On a single RTX 4080 SUPER 16 GB, URTC increased end-to-end throughput for Llama 3.2-3B by **25.3% to 37.8%** over the original BF16 CUDA Graph baseline. All three selected configurations passed the quality checks in this study. The best combination of components to compress changed with batch size.

[LaTeX figures](figures/latex/) · [Benchmark data](evidence/flagship.csv) · [Policy selection and derivation](experiments/transformer_pareto/phase2/README.md) · [Selection log](evidence/selection.csv) · [Implementation](experiments/transformer_pareto/phase2/)

## Why choose different precisions for prefill and decode?

![Candidate measurements, quality checks and phase-specific precision choices by batch size](figures/architecture.svg)

[Edit in draw.io](https://app.diagrams.net/#Uhttps%3A%2F%2Fraw.githubusercontent.com%2Fhanklin9188%2FURTC%2Fmain%2Ffigures%2Farchitecture.drawio) · [Source file](figures/architecture.drawio) · [Vector PDF](figures/architecture.pdf)

**Validation uses tighter limits than the final test.** Selection caps the robust perplexity (PPL) increase at 0.45% and robust KL divergence at 0.0018. It also checks retrieval losses, memory and time to first token (TTFT). For each batch size, a mixed-integer linear program (MILP) selects the eligible candidate with the highest measured validation throughput. The configuration is frozen before testing. The results below come from the test runs. [Selection code](experiments/transformer_pareto/phase2/run.py) · [Constraints](experiments/transformer_pareto/phase2/policies.py)

Let $P$ be the time until every request in the batch has received its first token and $D$ the average duration of each subsequent decode step. The estimated batch time for $L$ output tokens is $\widehat T(L)=P+(L-1)D$. Quantization that speeds up decoding but slows down prefill can make short responses take longer. URTC extends [KVPareto](https://github.com/hanklin9188/KVPareto) from KV cache selection to the MLP, attention projections and output head. It measures combinations on validation data and freezes a policy for each batch size before testing.

- **Batch 1** selected `kv224__head8__ai__dual`. It combines low-rank KV with INT8 attention and output weights. The MLP uses BF16 for prefill and INT8 for decode. KV memory fell from 896 to 434 MiB, while total peak memory rose from 8,624 to 9,350 MiB.
- **Batches 4 and 8** selected `split`. The MLP uses FP8 for prefill and INT8 for decode. The KV cache stays in BF16. At batch size 8, P95 TTFT reached 3.57 seconds, so the throughput gain alone says little about interactive latency.

The final test allows a relative PPL increase of at most 0.5%, KL of at most 0.002 and loss of at most 5% of the retrieval hits achieved by BF16. The standard WikiText-2 probe uses eight windows of 128 continuation positions each, with single-request teacher forcing. Some windows overlap earlier studies. NVML samples memory every 20 ms. See [raw performance](evidence/performance.csv), [quality probes](evidence/quality.csv), [length and policy failures](evidence/strategy.csv) and [capacity tests](evidence/capacity.csv).

## Throughput and fidelity

![End-to-end throughput and P95 time to first token by batch size](figures/results.png)

Each request has 8,064 input tokens and 128 output tokens. Decoding is greedy, prefix caching is disabled, and all requests arrive together. The table reports median output tokens/s including prefill across 5 timed runs after 2 warmups. The right panel shows P95 TTFT. At batch size 8, URTC reduced P95 TTFT relative to BF16 from 4.69 to 3.57 seconds. At batch size 1, it rose from 602 to 642 ms.

<details>
<summary>Show fixed-batch results for all 10 configurations</summary>

| Configuration | Batch 1 | Batch 4 | Batch 8 |
|---|---:|---:|---:|
| BF16 CUDA Graph | 60.16 | 112.60 | 134.67 |
| KVPareto QC7 | 61.43 | 120.13 | 146.90 |
| **URTC** | **82.89** | **142.54** | **168.78** |
| Gain over BF16 CUDA Graph | +37.8% | +26.6% | +25.3% |
| vLLM BF16 | 61.44 | 115.49 | 134.32 |
| vLLM FP8 KV | 64.43 | 126.04 | 149.01 |
| vLLM FP8 weights | 85.77 | 152.29 | 175.01 |
| vLLM FP8 weights and KV | 90.20 | 168.57 | 199.08 |
| SGLang BF16 | 60.67 | 110.61 | 109.48 |
| SGLang FP8 weights | 85.63 | 150.34 | 167.23 |
| TensorRT-LLM BF16 | 62.50 | 115.08 | 134.30 |

</details>

### How far does the output distribution shift at similar throughput?

![End-to-end throughput and KL across frameworks at batch size 1](figures/frameworks.png)

Both panels use batch size 1. The right panel shows KL relative to the original BF16 CUDA Graph, multiplied by 1,000. Lower is better. W denotes weight precision and KV denotes cache precision. [Per-framework results](evidence/flagship.csv)

**vLLM with FP8 weights and KV achieved the highest throughput.** At batch size 1, URTC was 8.1% slower. Its KL against BF16 was 0.001227, or 89.8% lower than the 0.012048 measured for vLLM in this configuration. Top-1 agreement was 98.83% and 95.51%, respectively. External frameworks had single-request quality tests only and did not undergo the same retrieval risk evaluation.

## Ablation · Can decode speed alone lead to the wrong choice?

![Throughput during a fully active decode window and end to end at batch size 8](figures/ablation.png)

**Yes.** With 8 requests, 8,064 input tokens and 128 output tokens, QC7 plus an INT8 MLP reached **593.2 tok/s** over 64 decode steps with all requests active. P95 TTFT reached 6.13 seconds, and end-to-end throughput fell to 126.2 tok/s, below the BF16 baseline of 134.7.

URTC Split uses FP8 for prefill and INT8 for decode. It reached 433.2 tok/s during decoding and **168.8 tok/s end to end**. Using INT8 for the MLP throughout both phases yielded only 116.1 tok/s. These results explain why policy selection times both phases together. [Medians and ranges over five runs](evidence/performance.csv)

## GPU profiling · Does faster replay also save memory?

![Nsight Systems timing per CUDA Graph replay and peak memory sampled by NVML](figures/gpu.png)

At batch size 1, median GPU time per replay fell **from 10.41 ms to 6.06 ms**, a 41.8% reduction. Peak memory rose by about 0.71 GiB. At batch size 8, the URTC and BF16 memory curves nearly overlap, differing by just 26 MiB. For memory-constrained workloads, QC7 used 11.21 GiB at batch size 8 versus 14.53 GiB for URTC.

The left panel includes only [Nsight Systems traces](evidence/profiles.csv) with matching output hashes and 127 replays per trace. The right panel uses [NVML peaks](evidence/performance.csv) from separate timing runs. Sampling can miss brief spikes.

## Output length · Do longer answers change the ranking?

![Throughput and cumulative prefix KL across generation lengths at batch size 8](figures/length.png)

This experiment uses **7,168 input tokens** at batch size 8 and generates 32 to 1,024 tokens. At 128 output tokens, Split leads QC7 plus an INT8 MLP by 187.3 to 142.4 tok/s. Their order reverses by 512 tokens. At 1,024 tokens, QC7 plus an INT8 MLP reaches 427.3 tok/s versus 378.3 for Split.

On two separate continuations evaluated one request at a time, QC7 plus an INT8 MLP **exceeded 0.002 KL at four checkpoints**. Split stayed below the limit at all five. Passing the main test does not guarantee that every prefix passes. The batch 1 policy increased PPL by 0.583% over the first 32 tokens. [Length measurements](evidence/lengths.csv) · [Prefix quality](evidence/prefixes.csv) · [Policy checks](evidence/strategy.csv)

## Dynamic requests · How many requests meet the targets during bursts?

![Throughput and service-level attainment at four times the Azure arrival rate](figures/azure.png)

The replay uses local text with arrival times and input and output lengths from 16 requests in an Azure trace. The plot shows medians of three replays with interarrival times divided by four. Each request must receive its first token within 1.5 seconds and have no token gap longer than 100 ms.

**URTC Split met both targets for 13/16 requests versus 10/16 for QC7.** Throughput rose from 214.7 to 251.3 tok/s. SGLang with FP8 weights reached 295.8 tok/s and met both targets for all 16 requests. One short trace cannot establish long-term serving performance. [Original and 4× rates](evidence/azure.csv) · [Replay trace](experiments/recoverable_kv/results/scale/trace.json)

## Reproduction

### Figures

The six experimental plots use [CSV data](evidence/) to generate standalone [LaTeX sources and vector PDFs](figures/latex/). This page displays 300 dpi PNGs rendered directly from the PDFs. The draw.io architecture diagram has a separate export command so rebuilding the plots leaves it intact.

```bash
# First install Tectonic or TeX Live with standalone, TikZ and PGFPlots
python -m pip install pymupdf
python tools/figures.py

# Export SVG and PDF with draw.io Desktop after editing the diagram
./tools/export.sh
```

### GPU experiments

The GPU experiments use Linux, Python 3.11, PyTorch 2.8 with CUDA 12.8, and FlashAttention. Obtain access to the model and prepare the train, validation and test Arrow files for raw WikiText-2.

```bash
python -m pip install -e . scipy matplotlib pyarrow nvidia-ml-py
export PY="$(command -v python)" PLOT_PY="$(command -v python)"
export LARGE=/absolute/path/to/Llama-3.2-3B
export DATA=/absolute/path/to/wikitext-arrow-directory
bash experiments/transformer_pareto/run.sh -m unittest discover -s tests -v
bash phase2.sh --lean
```

Install the external frameworks separately. Set `VL`, `SG` and `TRT` to the Python executables for vLLM, SGLang and TensorRT-LLM, respectively. Profiling requires Nsight Systems. Open `artifacts/phase2-full/review/index.html` to review results. Rerunning the command reuses completed jobs. Use [unified.sh](unified.sh) for Phase 1 ablations. This project includes code derived from [nano-vLLM](https://github.com/GeeeekExplorer/nano-vllm) under the [MIT license](LICENSE).
