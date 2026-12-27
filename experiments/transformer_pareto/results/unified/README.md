# URTC · Llama 3.2-3B comparison with open-source frameworks

**Batch size 4 gives the clearest result.** Validation selected QC7 with an INT8 tied vocabulary matrix. Test throughput reached 122.91 tok/s end to end, 10.9% above BF16 and 2.8% above QC7 in the same run. At batch size 8, throughput was close to QC7. The batch 1 selection exceeded the robust KL limit.

![End-to-end and steady decode throughput](throughput.svg)

[Framework CSV](frameworks.csv) · [All validation and test results](ablations.csv) · [Prediction errors](prediction-mae.csv) · [Download the interactive report and open it in a browser](comparison.html)

## Setup and selection

The study used an RTX 4080 SUPER 16 GB, 8,064 input tokens and 128 output tokens. Results are medians of five timed runs after two warmups. Batch sizes 1, 4 and 8 had 52, 50 and 51 candidates, respectively. Of those, 29, 29 and 30 passed testing. For each batch size, the fastest eligible validation candidate was frozen before testing every candidate on WikiText-2. All batch sizes share quality samples. See the [study design](../../UNIFIED.md) for acceptance criteria.

| Batch | Preselected configuration | Robust KL (validation) | Robust KL (test) | Test ΔPPL | Top-1 agreement | Peak PyTorch MiB | Passed |
|---|---|---:|---:|---:|---:|---:|---|
| 1 | QC7 + MLP8 + Attention8 + Head8 | 0.001931 | 0.002090 | +0.168% | 98.34% | 4,259 | No |
| 4 | QC7 + Head8 | 0.001362 | 0.001610 | +0.141% | 98.44% | 8,313 | Yes |
| 8 | KV192 K8/V8 + Head8 | 0.001592 | 0.001665 | −0.182% | 98.14% | 10,148 | Yes |

Head8 quantizes the shared embedding and output matrix. KV192 changes only the existing aggregation layers. All three policies retained all eight BF16 retrieval hits. This sample is too small to estimate rare failures. PPL covers eight windows of 128 positions each. At batch size 1, mean KL was 0.001977 and the worst leave-one-out result exceeded 0.002. A post hoc combination of KV224 K8/V4 with three INT8 components reached 72.09 tok/s and passed the limits. It needs confirmation on fresh data.

## Throughput and latency

| Batch | URTC vs same-run BF16 (E2E) | vs same-run QC7 | vs historical vLLM FP8 KV | URTC mean TTFT | P95 completion time | Worst token gap |
|---|---:|---:|---:|---:|---:|---:|
| 1 (quality failed) | +21.13% | +16.81% | +17.80% | 859 ms | 1.78 s | 8.5 ms |
| 4 | +10.88% | +2.81% | +3.05% | 1,549 ms | 4.17 s | 1,887 ms |
| 8 | +8.80% | −0.15% | +3.55% | 2,782 ms | 6.99 s | 4,397 ms |

The five batch 8 runs spanned 145.74–148.03 tok/s end to end, overlapping QC7 at 145.82–149.44 tok/s. The historical vLLM FP8 KV run had a much shorter worst gap of 666 ms. With service targets of TTFT ≤ 1.5 seconds and worst gap ≤ 100 ms, URTC median goodput was zero at batch sizes 4 and 8. These offline fixed-batch runs included no dynamic arrivals or new Nsight traces.

The model revision and all 27 historical input token hashes matched across studies. External frameworks were not rerun. Quantization methods, run dates and memory pool policies differ. At batch size 8, BF16 rose from 128.08 tok/s historically to 134.60 in this run. That 5.1% shift exceeds the margin between URTC and historical vLLM FP8 KV, so the comparison cannot establish an intrinsic framework advantage. Historical quality covers only 512 positions and is excluded from direct ranking.

## Ablations

- At batch size 8, adding MLP8 to QC7 raised steady decode from 485.79 to 592.61 tok/s. Mean TTFT rose from 2.75 to 3.65 seconds and end-to-end throughput dropped from 146.67 to 124.30 tok/s. Measure prefill cost before evaluating separate phase policies.
- The fixed QC7 + Head8 pair already reached 146.12 tok/s at batch size 8. Selection added only 0.23%. Batch 4 selected the preset pair itself. The evidence cannot attribute the gain over BF16 to the MILP alone.
- Each method predicted robust KL before measuring the same candidates. The additive model with measured interaction corrections achieved MAEs of 0.000462, 0.000438 and 0.000413 across the three batch sizes. The dynamic Metric Head recorded 0.000614, 0.000643 and 0.000610. Both used the same measurement pool. Independent searches at equal budgets remain untested. See predictions for [B1](b1-predictions.csv), [B4](b4-predictions.csv) and [B8](b8-predictions.csv).
- At batch size 1, dynamic merging reached 59.10 tok/s. Compensation at ranks 8, 16 and 32 ranged from 58.44 to 59.70, versus 59.41 for BF16. Merging or pruning 128 channels per layer across the model already increased PPL by more than 1.8%. These results give little support for more aggressive structural compression.

## Rebuild the report

After the [full experiment](../../UNIFIED.md), run the following from the repository root. Keep the original timelines, local model and data caches. The command writes to the review directory without rerunning inference.

```bash
OUT="$PWD/artifacts/unified-full" bash experiments/transformer_pareto/run.sh unified/compare.py
```

[Historical end-to-end measurements](../../../recoverable_kv/FLAGSHIP.md) · [Steady decode and KV accounting](../../../recoverable_kv/RESIDENCY.md). Each run uses request means for TTFT and TPOT and request percentiles for P95, followed by the median across five runs. The worst gap is the maximum across all five runs. SGLang at batch size 8 lacked a 64-step window with every request active. KV figures report assigned capacity. Peak PyTorch allocation covers only memory tracked by PyTorch.
