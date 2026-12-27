# TransformerPareto · Llama 3.2-3B

Run [Phase 2 on output length, prefix quality and precision selection](phase2/) with `phase2.sh` from the repository root.

Run [joint search and ablations](UNIFIED.md) with `unified.sh` from the repository root.

This research backend extends the Llama implementation, offline scheduler and CUDA Graph support in [KVPareto](https://github.com/hanklin9188/KVPareto) with interchangeable model components. The goal is to maximize end-to-end output throughput for a batch under quality constraints. The standard serving API does not automatically apply the selected configurations. [Local results](RESULTS.md)

## Quick start

Start at the repository root with one idle GPU and port 2333 available to a single process. Each candidate reloads the original weights. The commands default to the local `nanovllm` environment and Hugging Face cache. Choose a new output path for a new study and reuse it to resume the same study.

```bash
cd experiments/transformer_pareto
export OUT="$PWD/../../artifacts/tp-core-quick"
bash run.sh -m unittest discover tests
bash pipeline.sh quick core
cat "$OUT"/selection-b1-quick.json
cat "$OUT"/report-b1-quick.md
```

On a new machine, install this repository and compatible versions of CUDA, PyTorch, Triton, FlashAttention, Transformers, tokenizers, PyArrow, NumPy and SciPy with `milp`. Set `PY` to your Python executable, `LARGE` to a local snapshot of Llama-3.2-3B **base**, and `DATA` to the raw WikiText-2 directory containing `wikitext-{train,validation,test}.arrow`. See `run.sh` for defaults. The measurements used an RTX 4080 SUPER 16 GB, PyTorch 2.8.0+cu128 and Transformers 4.57.6. The backend supports a single GPU, BF16, 28 layers and tied vocabulary weights.

| Suite | Configurations | Purpose |
|---|---:|---|
| confirm | 4 | BF16, QC7, W8 vocabulary and W8 MLP |
| factorial | 4 | BF16, QC7, MLP W8 and QC7 + MLP W8 in a fixed 2 × 2 design |
| core | 16 | Main ablations for per-layer width reduction, layer selection, quantization and joint compression |
| geometry | 8 | BF16 and QC7 plus three fixed-width sensitivity controls under each of two KV settings |
| all | 64 | All predefined candidates, covering four widths, two weight precisions, component combinations and Metric Head controls |

```bash
# Smaller study with five timed runs
OUT="$PWD/../../artifacts/tp-confirm" bash pipeline.sh full confirm

# Separate the individual and interaction effects of KV and MLP compression
OUT="$PWD/../../artifacts/tp-interaction" bash pipeline.sh full factorial

# Evaluate the Metric Head in isolation
OUT="$PWD/../../artifacts/tp-metric" bash pipeline.sh quick geometry

# Check disk and GPU capacity before loading the full matrix of models sequentially
OUT="$PWD/../../artifacts/tp-all" BATCHES="1 4 8" BUDGET=16000 TTFT=10000 bash pipeline.sh full all
```

The pipeline records modes and batch sizes separately. Change `OUT` when you change the suite, hardware, model, data, budget or code version. Rerun the same command after an interruption to reuse completed JSON and calibration files. Out-of-memory errors and missing files stop the run so failed configurations remain visible. `BUDGET` filters measured peak usage after execution and cannot prevent OOM. Load only trusted calibration files.

## Run individual stages

```bash
export OUT="$PWD/../../artifacts/tp-manual"
bash run.sh study.py prepare
bash run.sh study.py search --mode full --batch 1 --suite core --budget 16000 --ttft 10000
bash run.sh study.py test --mode full --batch 1
bash run.sh study.py test --mode full --batch 1 --all-test
```

1. **Calibrate on training data.** [calibrate.py](compression/calibrate.py) samples SwiGLU activations every fourth position before each down projection over 8,064 training tokens. It fits on the first half and estimates proxy distortion on the second. It writes `activations.pt` and `bank.pt`. QC7 reuses [calibrated Mask 59](../recoverable_kv/LLAMA_QC.md) without searching page settings again.
2. **Compress the network structure.** [layout.py](compression/layout.py) ranks channels by activation energy, optionally weighted by the corresponding down-projection weight norm. For each removed channel j, choose the retained channel i with the highest absolute cosine similarity. Set α = ⟨zᵢ,zⱼ⟩ / ⟨zᵢ,zᵢ⟩ and add αwⱼ to wᵢ. Remove the corresponding rows from the gate and up projections and columns from the down projection. The pruning control uses the same removed channels with α = 0.
3. **Allocate width by layer.** [allocate.py](search/allocate.py) uses a MILP to remove 0, 128, 256, 512 or 1,024 channels from each layer, with a total of 128 × units. It minimizes a layer-normalized sum of weighted squared channel residuals on held-out data. The proxy omits channel interactions, so the final evaluation checks full-model logits. `adaptive_prune` and `adaptive_output` share the allocation.
4. **Quantize weights.** [weights.py](compression/weights.py) packs symmetric 4-bit or 8-bit weights in groups of 128 with BF16 scales. Triton dequantizes inside the matrix multiplication with BF16 inputs and FP32 accumulation. Attention includes QKV and O. The MLP includes gate, up and down projections. The embedding and LM head share compressed weights. RMSNorm, RoPE, residuals and head counts remain unchanged. `mixed` quantizes only the MLP layers selected by the MILP. `joint` uses INT8 for all listed weights and removes 128 channels per layer. `weights` provides the unpruned control. The kernel uses weight-only quantization and makes no claim of native INT4 Tensor Core arithmetic.
5. **Apply the policy.** [worker.py](evaluation/worker.py) applies the fixed configuration in a separate process after loading weights and before warmup and graph capture. Runs use identical greedy sampling, reset the prefix cache and retain timing traces. Throughput excludes loading, offline calibration, graph capture and tokenization. The LM head remains outside the original engine graph.
6. **Select a complete configuration.** [choose.py](search/choose.py) assigns one binary variable to each measured configuration and constrains their sum to one. It maximizes validation throughput in output tokens/s and verifies the result by enumeration. This selects the fastest eligible measured row without assuming additive KL or claiming optimality outside the menu. The test split is read only after selection is frozen. Default tests cover BF16, QC7 and the winner. `--all-test` adds every ablation. Keep the winner fixed when inspecting test results.

## Metric Head

[metric.py](compression/metric.py) targets the layer chosen under the initial 128-channel budget. On short training sequences it freezes BF16 weights, samples from the model distribution and differentiates the sampled log probability with respect to MLP outputs. The top 16 directions of the uncentered gradient second moment form V. A 64-dimensional random projection and ridge regression estimate squared coefficients, clipped at zero. For each channel the method computes

```math
s_j(h)=\epsilon\|w_j\|^2+\sum_k c_k(h)^2(v_k^\top w_j)^2,\qquad
\alpha_{ij}=\frac{\sum_t s_j(h_t)z_{it}z_{jt}}{\sum_t s_j(h_t)z_{it}^2}.
```

`neutral` uses weight norms, `static` uses fixed mean squared coefficients and `dynamic` uses input-dependent coefficients. All variants use the same layer, width and first 1,024 calibration positions. The coefficients affect offline merging only. This local empirical Fisher approximation avoids building the full model Jacobian. Measured combinations capture effects across components.

## Measurement protocol

| Setting | quick | full |
|---|---:|---:|
| Warmups / timed runs per configuration | 1 / 1 | 2 / 5 |
| Scoring windows per split | 1 | 8 |
| Teacher-forced positions per window | 32 | 128 |
| Synthetic three-digit retrieval questions per split | 1 | 8 |

- Each performance request has 8,064 input and 128 output tokens. End-to-end timing includes prefill, packing and decode. Steady throughput uses a [64-step fixed-concurrency window](../recoverable_kv/RESIDENCY.md) after all first tokens arrive. TTFT is the median across runs of the latest first token. `peak_mib` uses peak PyTorch allocation in the worker. NVML measures the whole device separately. `model_mib` counts unique parameter and buffer storage. `kv_mib` comes from the engine cache.
- Quality probes teacher-force the same reference continuation one request at a time. PPL is the exponential of mean NLL. KL compares the full vocabulary distribution from BF16 to the candidate. Agreement measures top-1 matches. The worst of the overall and leave-one-window-out means must satisfy PPL increase ≤ 0.5% and KL ≤ 0.002. At most 5% of BF16 retrieval hits may be lost. With only eight questions this requires zero losses and cannot establish population risk below 5%. These probes cover a subset of WikiText-2 and a narrow retrieval task.
- The quick and full samples overlap. Configurations run sequentially with one checkpoint and fixed text prefixes. For publication, use fresh data, rotate execution order and repeat across seeds and workloads. Quality scores at different batch sizes are dependent.
- Each split produces `summary.csv` with quality, timing, five-run ranges, memory and pass flags. `contrasts.csv` contains paired differences. A negative `interaction_kl = KL(QC7 + X) − KL(QC7) − KL(X)` only means observed KL was below the additive prediction. A single run cannot establish significance. Compare pruning with merging at equal width, then layer allocations at equal budgets, then check whether Joint passes every threshold.
