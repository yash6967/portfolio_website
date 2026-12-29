# Experiment 02 — Quantization Quality & Reasoning Evaluation

## Portfolio summary

How does weight quantization change Qwen2.5-1.5B-Instruct's language-model fidelity and math accuracy on an 8 GB consumer GPU? Compare F16 with Q4_K_M, IQ3_M and IQ2_XXS using llama.cpp, WikiText-2 and GSM8K. Performance and memory measurements are the next stage.

**Key finding** — Q4_K_M was closest to F16 on WikiText-2. Its GSM8K result depends on answer extraction. IQ3_M and IQ2_XXS scored substantially lower on both GSM8K metrics. These results apply to this model and evaluation setup.

## Environment and reproducibility

- Reported hardware: NVIDIA RTX 5060 8 GB, Ubuntu on WSL2.
- Model family: Qwen2.5-1.5B-Instruct, GGUF served by llama.cpp.
- Numerical evaluation: WikiText-2 raw test split, context 512, `-ngl 99`.
- Task evaluation: lm-evaluation-harness 0.4.13, GSM8K task v3.0, five training examples, greedy generation via `local-completions`, no chat template, harness `max_length=8192`.
- Server settings for the task runs: `-ngl 99 -c 8192 -np 1`. Batch size and request concurrency were both 1.
- Record exact GGUF hashes, model provenance, llama.cpp commit, GPU/driver details and commands from the original artifacts before publishing. The server model file determines the quantization; the harness model name identifies the shared tokenizer.

## Full WikiText-2 perplexity

| Model | PPL | Tool-reported uncertainty | Change vs F16 |
|---|---:|---:|---:|
| F16 | 10.1808 | 0.07116 | Reference |
| Q4_K_M | 10.7070 | 0.07544 | +5.17% |
| IQ3_M | 11.3567 | 0.07827 | +11.55% |
| IQ2_XXS | 31.2465 | 0.24081 | +206.92% |

Lower PPL indicates better next-token prediction on the same corpus and tokenizer. Percent change is `(PPL_quant / PPL_F16 - 1) * 100`.

## Full WikiText-2 KL divergence

Saved F16 reference logits were compared with each quantization on the same text.

| Model | Mean KLD | Tool uncertainty | Median KLD | Top-token agreement | RMS delta p |
|---|---:|---:|---:|---:|---:|
| Q4_K_M | 0.055216 | 0.000235 | 0.037178 | 87.405% | 6.196% |
| IQ3_M | 0.125606 | 0.000527 | 0.083194 | 82.307% | 9.888% |
| IQ2_XXS | 1.161310 | 0.002989 | 0.854710 | 52.504% | 30.090% |

KLD measures differences between token probability distributions. Lower is closer to the reference. Top-token agreement measures how often both models prefer the same next token on the reference text. RMS delta p summarizes changes in the probability of the observed token. These metrics do not directly measure reasoning accuracy. Tool uncertainty estimates do not capture variation across datasets.

IQ3_M and IQ2_XXS had approximately 2.27 and 21.03 times the mean KLD of Q4_K_M respectively. An earlier eight-chunk pilot is stored separately in `results/kl/`; the table above uses `results/kl/full/`.

## GSM8K math reasoning

All four models were evaluated on the same 1,319 test questions.

| Model | Strict accuracy | Flexible accuracy |
|---|---:|---:|
| F16 | 39.73% | 49.20% |
| Q4_K_M | 44.43% | 46.78% |
| IQ3_M | 27.67% | 30.71% |
| IQ2_XXS | 0.99% | 1.21% |

Strict matching extracts the number after `####`. Flexible extraction uses a broader numeric pattern and can select a later number in a continuation. Q4_K_M improved on strict scoring while declining on flexible scoring. Both metrics are reported because formatting affects the comparison.

## Paired GSM8K statistics

Each difference is quantized accuracy minus F16 accuracy in percentage points (pp). The paired bootstrap used 5,000 resamples, seed 42. McNemar tests use paired correctness outcomes. Intervals are pointwise and p-values are unadjusted for multiple comparisons.

| Model | Filter | Delta pp | 95% CI pp | Lost | Gained | McNemar p |
|---|---|---:|---|---:|---:|---:|
| Q4_K_M | Strict | +4.70 | [1.82, 7.51] | 158 | 220 | 0.0016684 |
| Q4_K_M | Flexible | -2.43 | [-5.08, 0.15] | 174 | 142 | 0.081015 |
| IQ3_M | Strict | -12.05 | [-15.09, -9.10] | 290 | 131 | 6.48e-15 |
| IQ3_M | Flexible | -18.50 | [-21.46, -15.54] | 339 | 95 | 3.23e-33 |
| IQ2_XXS | Strict | -38.74 | [-41.40, -36.09] | 517 | 6 | 2.04e-144 |
| IQ2_XXS | Flexible | -47.99 | [-50.72, -45.26] | 642 | 9 | 1.19e-176 |

Lost means F16 correct and quantized wrong; gained means the reverse. The Q4 flexible interval includes zero and does not establish equivalence. IQ3_M and IQ2_XXS show large reductions under both filters. A Q4 response included the correct `#### 240000` followed by extra generated text containing `4`, which the flexible filter selected. Inspect raw samples when interpreting results.

## Stage tracker

| Stage | Status |
|---|---|
| 1. WikiText-2 perplexity | Complete |
| 2. Full KL divergence | Complete |
| 3. Standardized benchmarks | GSM8K complete; other benchmarks deferred |
| 4. Paired analysis | GSM8K complete; remaining analysis deferred |
| 5. Matched speed and memory | Throughput, sampled memory and short-prompt TTFT complete |
| 6. KV-cache precision | Retrieval sweep, timings and sampled memory complete |
| 7. Speculative decoding | Pending |
| 8. Charts and portfolio page | Pending |

ARC-Challenge, ARC-Easy, HellaSwag, WinoGrande, PIQA, MMLU, IFEval and BIG-Bench Hard are deferred for later consideration. Do not present them as evaluated.

## Stage 5 — Performance measurements

### Model file sizes

Reported by `ls -lh` in the llama.cpp directory. Values are rounded, and describe disk storage rather than peak GPU memory.

| Model | GGUF file size (human-readable) |
|---|---:|
| F16 | 2.9G |
| Q4_K_M | 941M |
| IQ3_M | 741M |
| IQ2_XXS | 488M |

Collect exact byte counts for compression ratios and record peak GPU memory separately.

### F16 throughput baseline

`llama-bench` build `eb182d85c` on RTX 5060 CUDA, i7-14700, 14 CPU threads, `-ngl 99 -p 512 -n 128 -r 5`. Batch 2048, microbatch 512, F16 KV, depth 0. The two tests run separately.

| Model | Prompt processing pp512 (tok/s) | Generation tg128 (tok/s) | Generation speedup vs F16 |
|---|---:|---:|---:|
| F16 | 3481.26 ± 49.95 | 107.76 ± 0.62 | 1.00x |
| Q4_K_M | 12905.64 ± 670.89 | 245.99 ± 0.69 | 2.28x |
| IQ3_M | 13454.68 ± 683.61 | 233.27 ± 0.99 | 2.16x |
| IQ2_XXS | 14096.41 ± 803.79 | 248.92 ± 1.27 | 2.31x |

Values are mean ± standard deviation across five repetitions. Raw output is `results/performance/{f16,q4_k_m,iq3_m,iq2_xxs}.json`. The benchmark reports model sizes of 3,087,718,400, 980,097,536, 770,713,088 and 505,066,496 bytes respectively. GPU memory was sampled in a separate run.

### Sampled GPU memory

| Model | Idle MiB | Peak MiB | Increase MiB | Peak reduction vs F16 |
|---|---:|---:|---:|---:|
| F16 | 0 | 3504 | 3504 | Reference |
| Q4_K_M | 0 | 1392 | 1392 | 60.27% |
| IQ3_M | 0 | 1192 | 1192 | 65.98% |
| IQ2_XXS | 0 | 940 | 940 | 73.17% |

`nvidia-smi` sampled device-wide memory every 100 ms during separate `llama-bench` runs with the same test settings. Samples include model loading and both microbenchmarks. Device-wide measurements can include other processes and miss brief peaks; zero reported idle is a device counter reading. These are sampled benchmark peaks, not server memory at 8192 context. Logs are in `results/memory/`.

### Short-prompt streaming latency

| Model | Median TTFT ms | P95 TTFT ms | Median E2E ms |
|---|---:|---:|---:|
| F16 | 13.00 | 13.27 | 643.94 |
| Q4_K_M | 13.08 | 13.49 | 640.20 |
| IQ3_M | 13.15 | 13.40 | 640.38 |
| IQ2_XXS | 13.21 | 13.58 | 648.16 |

Client-observed first-text latency via llama-server `/completion`, with prompt `Explain how quantization reduces the memory usage of a large language model.`, cache reuse disabled, temperature 0, seed 42, and a 64-token output cap. Two warm-ups and ten measured requests per model; server context 2048, one slot. P95 is a rough estimate from ten requests. Actual output lengths were not recorded by the script, so E2E comparisons can reflect different lengths. This short-prompt test showed similar median TTFT across formats. Raw samples are in `results/ttft/`.

### Stage 5 interpretation

Q4_K_M achieved 2.28x F16 decode throughput and a 60.27% reduction in sampled peak device memory. Its flexible GSM8K accuracy was 2.43 percentage points lower, with a paired 95% CI of [-5.08, 0.15] pp. IQ2_XXS decoded at 2.31x F16 but scored 1.21% on flexible GSM8K. The measurements favor Q4_K_M as a practical balance for this setup. Longer prompts and production concurrency remain untested.

Q4_K_M decoded about 2.28x faster than F16 in the depth-zero microbenchmark while retaining much more GSM8K accuracy than IQ3_M or IQ2_XXS. IQ2_XXS was slightly faster in this test and had very low GSM8K accuracy. These timings do not establish end-to-end serving speed or performance at long context depths.

Existing measurements reviewed from `~/inference-under-load/README.md` and `experiments/01-baseline.md` include a single-repetition llama.cpp microbenchmark for a smaller 494M Q4_K_M model (13 prompt tokens at 469.31 tok/s and 64 generation tokens at 255.92 tok/s). The vLLM BF16 and Transformers measurements use different engines and timing boundaries. These results provide context, but do not supply a matched four-model GGUF comparison for this experiment. No matching Stage 5 output was found in `llm_eval/results/performance` during the review.

Use `llama-bench` with identical prompt and generation lengths, GPU offload and repetitions for all four GGUF files. Record prompt processing and token generation throughput separately. Measure peak GPU memory and request-level time to first token separately using `llama-server`. Record file sizes and runtime configuration. Combine measured performance with the quality results above.

## Remaining experiments

- KV cache — use Q4_K_M as the primary fixed target after its stronger measured quality–performance balance. Compare F16, Q8_0 and Q4_0 cache precision at matched context lengths from 512 to 16,384 tokens. Measure retrieval accuracy, memory and speed. An IQ3_M repeat is optional for studying interactions with weight precision.
- Speculation — compare the same target with and without Qwen2.5-0.5B draft decoding. Record acceptance, throughput, latency, memory and output quality.
- Portfolio — build `experiment-2.html` using the visual style of `experiment-1.html`. Include charts, methods, limitations and reproducibility commands. Label pending measurements until completed.

## Stage 7 — Speculative decoding plan

Compare Q4_K_M target with Q8_0 KV cache against the same target with a Qwen2.5-0.5B-Instruct Q4_K_M draft. Start with a matched greedy-generation pilot, record actual output lengths, timings and output agreement, and capture draft acceptance from server logs. Sweep draft lengths and workloads after validating the pilot. Measure additional device memory separately. Results pending.

Initial pilot: baseline 189.66 tok/s and 685.96 ms median E2E; requested draft 5 run 192.70 tok/s and 675.30 ms, with 15/15 exact outputs matching. The log showed draft model loading but no acceptance counters. Installed source only prints draft acceptance when drafted tokens are nonzero and does not infer simple drafting from a regular GGUF. Treat the speculative speedup as unverified. Repeat with explicit `--spec-type draft-simple` and verify nonzero draft counts before comparison.

### Verified draft-5 pilot

| Configuration | Median decode tok/s | Median E2E ms |
|---|---:|---:|
| Baseline | 189.66 | 685.96 |
| Explicit draft-simple, max 5 | 132.03 | 981.14 |

The verified draft run was 0.696x baseline decode throughput with 43.0% higher median E2E latency. Across 15 measured requests, excluding warm-up, logs reported 1,365 accepted / 2,643 generated draft tokens (51.65%). Exact output agreement was 6/15. Three repeats per prompt are not independent prompts. The benchmark ignored EOS and forced up to 128 tokens. Greedy output divergence needs investigation using natural stopping and matched settings before interpreting correctness. Outputs and log: `results/speculation/{baseline,draft5_verified}.json` and `draft5_verified.log`.

## Stage 6 — KV-cache retrieval pilot

Q4_K_M weights, Flash Attention on, context capacity 16,896, one server slot. Synthetic vault-code retrieval used 512- and 2,048-token prompts with the fact at 10%, 50% and 90% of the filler. Three seeded codes were reused across positions and lengths. Exact six-digit output was required. Prompt hashes matched across cache formats.

| Key/value cache | 512 tokens | 2,048 tokens | Total |
|---|---:|---:|---:|
| F16/F16 | 9/9 | 9/9 | 18/18 |
| Q8_0/Q8_0 | 9/9 | 9/9 | 18/18 |
| Q4_0/Q4_0 | 0/9 | 0/9 | 0/18 |

### Mixed-cache follow-up

| Keys | Values | Exact matches |
|---|---|---:|
| Q4_0 | F16 | 0/18 |
| F16 | Q4_0 | 18/18 |

The saved mixed-cache prompt hashes matched the F16 reference for all 18 cases. The Q4-key run produced repetitive text in inspected samples. Failure was associated with the Q4_0 key configuration on this build. This does not establish whether quantization error, a backend issue or another implementation detail caused it. Test alternate attention paths where supported and verify server startup settings before generalizing. Files: `results/kv_cache/k4_v16.json` and `results/kv_cache/k16_v4.json`.

### Flash Attention off control

| Keys | Values | Requested Flash Attention | Exact matches |
|---|---|---|---:|
| F16 | F16 | Off | 18/18 |
| Q4_0 | F16 | Off | 0/18 |

Both 512- and 2,048-token lengths failed at all three positions with Q4_0 keys. The F16 control passed. The failure persisted with Flash Attention requested off. Verify actual backend settings from startup logs; the cause remains unresolved. Outputs: `results/kv_cache/f16_no_fa.json` and `results/kv_cache/k4_v16_no_fa.json`.

Q4_0 outputs were repetitive text in inspected samples. This is a pilot observation for this build and configuration. Investigate key and value quantization separately and verify runtime settings before attributing the failure to cache precision generally. Repeated codes and simple filler limit the independence and breadth of the pilot. Full length sweep and memory/speed comparison remain pending.

Raw outputs and prompt hashes are in `results/kv_cache/{f16,q8_0,q4_0}.json`.

## Stage 6 — Full context sweep

Q4_K_M weights and Flash Attention enabled for all three cache formats. Context capacity 16,896, one slot. Five prompt lengths, three fact positions and five seeded trials per cell gave 75 cases per format. Each format received matching prompt hashes for all 75 cases; each had 75 distinct codes. Exact six-digit response required. Synthetic repeated filler limits generalization.

| Prompt tokens | F16 K/V | Q8_0 K/V | Q4_0 K/V |
|---|---:|---:|---:|
| 512 | 15/15 | 15/15 | 0/15 |
| 2,048 | 15/15 | 15/15 | 0/15 |
| 4,096 | 15/15 | 15/15 | 0/15 |
| 8,192 | 15/15 | 15/15 | 0/15 |
| 16,384 | 15/15 | 15/15 | 0/15 |
| Total | 75/75 | 75/75 | 0/75 |

Median server-reported prompt processing throughput across the 15 cases at each length (tokens/s):

| Prompt tokens | F16 | Q8_0 | Q4_0 |
|---|---:|---:|---:|
| 512 | 12366.25 | 11934.73 | 11986.70 |
| 2,048 | 12255.91 | 11825.44 | 11746.35 |
| 4,096 | 11624.77 | 11211.90 | 11095.91 |
| 8,192 | 10436.89 | 9949.58 | 9893.93 |
| 16,384 | 8463.42 | 8181.14 | 8107.76 |

At 16,384 tokens median server prompt time was 1935.86 ms (F16), 2002.65 ms (Q8_0) and 2020.78 ms (Q4_0). Median generation rates were 151.01, 127.53 and 133.83 tokens/s respectively. Interpret generation rates cautiously: F16 and Q8_0 typically produced 7 tokens, while Q4_0 hit the 32-token limit and failed retrieval. These timings are descriptive, not a matched-length decode benchmark.

Q8_0 matched F16 on this synthetic task through 16k. Q4_0 failed throughout on this build; the earlier mixed-cache controls associate failure with Q4_0 keys. The underlying cause remains unresolved. Raw files: `results/kv_cache/{f16,q8_0,q4_0}_sweep.json`.

### Sampled device memory at 16k

| KV cache | Idle MiB | Peak MiB | Reduction vs F16 peak |
|---|---:|---:|---:|
| F16 | 0 | 1614 | Reference |
| Q8_0 | 0 | 1398 | 216 MiB (13.38%) |
| Q4_0 | 0 | 1282 | 332 MiB (20.57%) |

`nvidia-smi` sampled device-wide memory every 100 ms through startup and three 16k requests per configuration. The server used a 16,896-token capacity and one slot. Peaks include weights, KV and runtime buffers; the percentages describe total sampled device memory, not isolated KV savings. Brief peaks may be missed. Startup logs did not expose separate KV allocation sizes at the recorded verbosity. Logs: `results/kv_memory/`. Q8_0 passed all three memory-run requests; Q4_0 failed all three.

## Stage 7 — Speculative decoding

Initial forced-length pilot: baseline 189.66 tok/s, draft 5 explicitly enabled 132.03 tok/s, 51.65% draft acceptance (1,365/2,643 excluding warm-up), 6/15 exact outputs. This run ignored EOS. An earlier draft run without explicit `--spec-type draft-simple` lacked acceptance counters and is unverified.

### Natural-stopping follow-up

| Configuration | Median decode tok/s | Median E2E ms |
|---|---:|---:|
| Baseline | 129.25 | 1002.66 |
| Draft-simple, max 5 | 130.48 | 990.84 |

With EOS stopping enabled, 15/15 outputs matched. Observed throughput increased 0.96% and median E2E latency fell 1.18%. This small pilot does not establish a reliable speedup. Five prompts were each repeated three times, with a 128-token cap. Verify acceptance and compare other draft lengths before concluding. Raw results: `results/speculation/{baseline_natural,draft5_natural}.json`.

### Natural-stopping draft-length comparison

| Configuration | Median decode tok/s | Median E2E ms | Exact agreement vs baseline |
|---|---:|---:|---:|
| Baseline | 129.25 | 1002.66 | Reference |
| Draft 2 | 124.65 | 1041.70 | 0/15 |
| Draft 5 | 130.48 | 990.84 | 15/15 |
| Draft 8 | 98.20 | 1316.58 | 3/15 |

Draft 2 accepted 969/1635 proposed tokens (59.27%); draft 8 accepted 1260/4164 (30.26%), excluding one warm-up per log. Draft 5 natural acceptance has not yet been aggregated. Draft 2 and 8 outputs differed from baseline on most or all cases, with early text differences. Each prompt's three repetitions were internally identical. Investigate greedy divergence and verify server settings before recommending a draft length. Five prompts and repeated runs provide limited evidence. Raw artifacts: `results/speculation/draft{2,5,8}_natural.json`, with draft 2 and 8 server logs.

The first differing characters occurred early in the responses. Draft 5 matched all baseline outputs on this small natural-stopping test. The source of draft 2 and 8 divergence remains unresolved; numerical differences or implementation behavior can contribute. Draft 5 is a candidate for further testing, with memory overhead still pending.

### Loaded-idle memory check

| Configuration | Device memory after server load |
|---|---:|
| Baseline | 1192 MiB |
| Draft 5 | 1656 MiB |

The observed loaded-idle difference was 464 MiB (38.93% of baseline). Earlier sampled peaks both reached 1660 MiB; those device-wide samples cannot isolate draft allocation. The loaded-idle readings are an approximate configuration-level overhead, including runtime buffers. Draft 5 offered a small, unconfirmed speed advantage on five prompts while requiring additional memory.

### Preliminary memory sampling

Device-wide sampled peaks were 1,660 MiB for both baseline and draft 5. Baseline samples also spent most time at 1,192 MiB. Equal observed peaks do not establish zero draft overhead. Verify clean server startup, actual draft offload and device readings at loaded idle and during inference in a controlled repeat. Files: `results/speculation/{baseline,draft5}_memory.txt`.

## Artifact map

WSL root `~/inference_benchmarks/llm_eval/`.

- `results/perplexity/*.log` — PPL logs
- `results/kl/full/*.log` — full KL results
- `results/kl/*.log` — pilot KL results
- `results/harness/{f16,q4_k_m,iq3_m,iq2_xxs}/gsm8k_full/` — result JSON and sample JSONL
- `results/gsm8k_paired_analysis.json` — paired statistics
- `scripts/analyze_gsm8k.py` — paired analysis script
- `EXPERIMENT_02_NOTES.md` — WSL research notes

Large `.kld` reference files can be regenerated from the matching F16 model, corpus and llama.cpp configuration. Preserve logs and model provenance if removing them.
