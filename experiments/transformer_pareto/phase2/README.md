# URTC Phase 2 · When does compression save time under quality constraints?

In [Phase 1](../results/unified/), adding an INT8 MLP to QC7 at batch size 8 raised steady decode throughput from 485.79 to 592.61 tok/s but reduced end-to-end throughput from 146.67 to 124.30 tok/s. Phase 2 asks whether short runs can identify a good precision policy for a known output budget, while catching early distortion that a long continuation average might hide.

## Run the study

Run this command in the configured local environment. Phase 2 stores its results separately from Phase 1.

```bash
cd ~/projects/URTC && conda activate nanovllm && bash phase2.sh
```

Rerunning the command resumes completed work. Open `artifacts/phase2-full/review/index.html` during the run. The report updates after each batch size and external framework. After stopping, use `bash phase2.sh --report-only` to refresh it. The `review` directory holds details and CSVs, and `jobs` holds job records. Missing measurements and OOMs appear at the top of the report without historical substitutions. A full run can take overnight. Reserve about 9 GiB for the six teacher distributions alone.

Defaults target a local Llama 3.2-3B snapshot, WikiText-2, PyTorch 2.8.0+cu128 and SM89. See [run.sh](../run.sh) and [phase2.sh](../../../phase2.sh) for paths. On other machines, prepare compatible isolated environments and set `PY`, `VL`, `SG` and `TRT` to their Python executables. The reference setup used vLLM 0.26.0, SGLang 1.0.0 and TensorRT-LLM 1.3.0 with CUDA 13, Open MPI 4.1.8 and Nsight Systems 2025.6.3. Weights, caches, tools and environments stay outside version control. Use a new absolute `PHASE2_RUN` path after changing the model, code or study settings.

## Hypothesis and derivation

Assume a fixed batch with equal input lengths, simultaneous arrivals and $L$ output tokens per request. For configuration $c$, let $P_c$ be the time until the last request receives its first token. Let $D_c$ be the mean batch time per subsequent generation step. A 128-token run gives

$$
D_c=(T_c(128)-P_c)/127,\qquad \widehat T_c(L)=P_c+(L-1)D_c.
$$

$P_c$ includes scheduling and packing. $D_c$ includes sampling and delivery. In this first-order model for offline batches, if $D_b<D_a$, the shortest integer length where $b$ is predicted to take no longer than $a$ is

$$
L^*=1+\max\left(0,\left\lceil\frac{P_b-P_a}{D_a-D_b}\right\rceil\right).
$$

The [Phase 1 timelines](../results/unified/) for QC7 and QC7 + MLP8 give estimates near 76, 235 and 554 tokens. These fits use 8,064 input and 128 output tokens. The latter two crossings exceed the remaining output budget in an 8K context. Phase 2 refits the model with 7,168 input tokens. Each input length has its own thresholds.

### Timing variation, prefix quality and the number of deployed policies

Each configuration has three short validation runs. For every observed pair $(P,D)$, predict time at length $L$ and take the minimum and maximum as $[l_{cL},u_{cL}]$. The sustained lead for $b$ starts at the first length after the last occurrence of $u_{bL}>l_{aL}$. Leave it blank if $b$ is still behind at 1,024. These empirical ranges have no statistical coverage guarantee.

Let $C$ contain the configurations that pass the aggregate validation margins. Assuming every time lies in its range, the worst relative time loss of configuration $c$ is

$$
R_{cL}=\max\left(0,\frac{u_{cL}}{\min_{j\in C,\ j\ne c}l_{jL}}-1\right).
$$

The worst case over the Cartesian product of the intervals occurs when the selected time reaches its upper bound and the alternatives reach their lower bounds. If the selection remains fastest or is the only candidate, the loss is zero. All configurations that pass the aggregate margins remain comparators, so additional prefix safeguards can cost time.

Use continuation checkpoints $H=\{32,128,256,512,1024\}$. Set $A_{cL}=1$ when the configuration passes the aggregate constraints and both cumulative prefix KL and relative PPL increase stay within the validation margins for every $h\in H$ with $h\le L$. If distortion is too high in the first 128 tokens, later predictable tokens cannot restore eligibility. This safeguard covers only the measured checkpoints.

For a worst-case time loss limit $r$, the following set-cover MILP tests feasibility.

$$
\sum_c z_c\le K,\qquad
\sum_{c:A_{cL}=1,\ R_{cL}\le r}z_c\ge1\quad(\forall L\in H),\qquad z_c\in\{0,1\}.
$$

Test the finite values of $R_{cL}$ in increasing order. Any feasible routing policy must cover every length with its selected configurations. Conversely, a feasible cover provides at least one candidate for each length. The first feasible value therefore minimizes worst-case loss exactly for this discrete pool and timing model. Actual GPU times can differ, and unmeasured configurations may be better. The test records interval violations and ranking reversals.

$K$ limits the number of offline configurations to maintain and defaults to 2. The benchmark loads one configuration at a time and excludes reload costs between configurations. Both sets of projection weights in a phase-specific policy remain resident and count toward peak memory. CUDA Graph captures the decode branch. Prefill uses a separate branch. This implementation targets offline workloads with fixed output lengths. Unknown stopping times and online policy switching remain untested.

## Measurements and ablations

- Collect training inputs and outputs for all 28 MLP layers. Compute local relative squared quantization error and take the worse of the two phases. `safe7` and `safe14` select low-error layers. `first7` is a fixed-position control. Local errors only generate candidates.
- Controls include BF16, QC7, KV192 K8/V8, KV224 K8/V4 and an INT8 tied vocabulary matrix. `ai` and `mi` use INT8 weights and BF16 activations for attention and MLP, respectively. `af` and `mf` use E4M3 W8A8. `split` uses FP8 prefill and INT8 decode for the MLP, `asplit` applies that split to attention, and `dual` retains BF16 prefill. Native FP8 uses dynamic per-tensor scaling in Triton and `torch._scaled_mm`. `af__mf` quantizes only linear layers inside transformer blocks. See [policies.py](policies.py).
- Phase 2 excludes further searches over INT4 weights, neuron pruning and merging, low-rank compensation and the Metric Head. V4 in the KV policy remains an existing control. Single components and fixed pairs run first. Three MILP rounds then propose additive policies and policies corrected for measured interactions. Both use the same measurement pool, so these searches are dependent.
- The main study uses batch sizes 1, 4 and 8 with 8,064 input and 128 output tokens. Report medians of 5 runs after 2 warmups. Record `fixed` for preset candidates, `plain` for all candidates and `winner` for all candidates with safety margins. Freeze each batch policy before testing. Batch sizes 12 and 16 reuse the batch 8 policy for performance-only capacity stress tests.
- The main quality probe uses eight continuations of 128 positions. A second probe starts after token 65,536 in the same split, using two windows of 7,168 + 1,024 tokens with prefix scores. Use the worst of the overall and leave-one-out estimates in each group. Limits are ΔPPL ≤ 0.5%, KL ≤ 0.002, BF16 retrieval hit loss ≤ 5%, PyTorch allocation ≤ 16,000 MiB and median latest TTFT ≤ 10 seconds. Validation tightens the first two limits by 10% to 0.45% and 0.0018. The samples are too small for population risk guarantees. Standard test windows overlap Phase 1. The additional windows are specific to this quality study. Single-request teacher forcing leaves concurrent output fidelity untested.
- Independently replay each output length on test data for every policy that clears validation margins. Use the longest replay to obtain batch completion times at each token and check predicted sustained leads. Report these curves separately from fixed-length replays.
- External comparisons cover vLLM with BF16, FP8 KV, FP8 weights or both FP8 weights and KV, SGLang with BF16 or FP8 weights, and TensorRT-LLM BF16. All use the same model and input tokens, greedy sampling and no prefix cache. A batch 1 logits processor aligns external continuations. External frameworks have no retrieval risk ranking and may switch execution backends. NVML samples every 20 ms. Native KV figures count actual allocations separately from external pool estimates. Independent Nsight runs verify output hashes.
- Replay the arrival times and input and output lengths of 16 Azure requests using local text. Run three replays at each of the original and 4× arrival rates. Compare QC7 and validation-selected policies under offline and interactive scheduling. Interactive scheduling requires KV compression. External engines use their own schedulers. This experiment is independent of fixed-length routing.

## When to reject the hypothesis

Start with `strategy.csv`. Strategies `short`, `decode` and `winner` use the short-output choice, the fastest marginal decode policy and the main end-to-end winner, respectively. `one` limits deployment to one configuration, `nominal` ignores timing variation, and `two` includes variation without prefix checks. `prefix` adds cumulative prefix limits. Inspect `complete`, `audited`, `prefix_failures` and `measured_worst_pct`. If `two` does not reduce the worst loss of `one`, the data do not justify maintaining a second configuration. Prefer the simpler policy if prefix checks cost speed without reducing quality failures. Repeated `stable_violation` entries in `crossings.csv` challenge the linear timing model. The best observed test time serves only as a comparison denominator and never feeds back into selection.
