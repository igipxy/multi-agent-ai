# Phase 1 measurements — Axioo Hype 7 AMD X8

Captured 11 October 2026. Phase 1 is **verified** by `src/verify_phase1.py`; Phase 2 has not started. The four local GGUF files, both inference backends, their SHA-256 hashes, and every required result type passed the evidence check. These are measurements on this laptop, not published benchmark scores.

## Machine and method

- Ryzen 7 6800H, 8 cores / 16 threads; two 8 GiB DDR5-4800 modules. Windows reports 13.75 GiB usable out of 16 GiB installed. Radeon 680M-class integrated GPU, AMD driver `32.0.21045.5002`; Vulkan execution was verified. Hardware evidence: [hardware.json](results/hardware.json).
- llama.cpp WinGet build **b11540**, commit **`1e6f04a75`**. CPU used `-ngl 0`; Vulkan used `-ngl 99`. Both used 8 CPU threads, 512 prompt tokens, 128 generated tokens, 3 repetitions, and flash attention off. Throughput is the `llama-bench` arithmetic mean; its three raw samples and standard deviation are saved.
- Local chat tests used `llama-server`, context 2048, one slot, no prompt cache, and a short prompt. Startup-to-health includes process startup and initialization. First-token latency is measured to the first **visible answer text** over loopback HTTP. The first request, two immediate repeats, and two requests after 3 seconds idle are recorded separately.
- The ten-question smoke test used temperature 0.7, top-p 0.8, seed 42, and maximum 64 output tokens. The Qwen3 checkpoints used their non-thinking prompt control; Qwen3.5 used `enable_thinking=false` in its chat template. This is the closest practical behavior match, though the templates differ. Scores are exact matches, including the instruction to return only the answer.
- Peak process working set was sampled during `llama-bench`. GPU shared/dedicated figures were sampled from Windows WDDM in **separate** generation runs; they are lower bounds and are **not added** to process working set. The 680M uses system RAM, not an extra memory pool. No defensible power or performance-per-watt measurement is available yet.

## Measured throughput and quality

`pp` = prompt processing tokens/s; `tg` = generated tokens/s. Working set is the peak of the benchmark process, in MiB. The score is a small diagnostic count, not a general capability rank.

| Model / GGUF | Parameters | File | CPU pp / tg | Vulkan pp / tg | Peak working set CPU / Vulkan | Smoke score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3 0.6B Q8 | 596.0M | 610 MiB | 871.56 / 45.02 | 1338.65 / 52.01 | 1297 / 1381 MiB | 1/10 |
| Qwen3 1.7B Q4_K_M | 1720.6M | 1056 MiB | 442.25 / 21.57 | 601.19 / 29.46 | 1739 / 1773 MiB | 4/10 |
| Qwen3.5 2B hybrid Q4_K_M | 1881.8M | 1222 MiB | 485.04 / 21.12 | 556.10 / 24.51 | 2263 / 2227 MiB | 7/10 |
| Qwen3 4B Q4_K_M | 4022.5M | 2382 MiB | 190.86 / 9.88 | 262.78 / 14.39 | 3298 / 3359 MiB | 8/10 |

The paired CPU and Vulkan throughput records are [0.6B](results/20261011T064533Z_vulkan.json), [1.7B](results/20261011T065541Z_vulkan.json), [hybrid 2B](results/20261011T071338Z_vulkan.json), and [4B](results/20261011T065030Z_vulkan.json); each has an identically dated `_cpu.json` companion. Raw samples, exact flags, model hash, parameter count, and process memory are in those files. The complete answer and scoring records are [0.6B](results/20261011T070128Z_quality.json), [1.7B](results/20261011T070206Z_quality.json), [hybrid 2B](results/20261011T071435Z_quality.json), and [4B](results/20261011T070246Z_quality.json).

### Actual response latency

All values below are seconds. `warm TTFT` is the median of requests 2–3, after the initial request. `idle TTFT` is the median of requests 4–5, after 3 seconds without a request. This short-prompt test cannot prove the roadmap's 256-token-prompt TTFT target.

| Model | CPU startup / warm TTFT | Vulkan startup / first TTFT / warm TTFT / idle TTFT |
| --- | ---: | ---: |
| Qwen3 0.6B | 2.63 / 0.30 | 1.45 / 0.16 / 2.19 / 2.24 |
| Qwen3 1.7B | 2.48 / 0.47 | 3.31 / 0.26 / 2.37 / 2.37 |
| Qwen3.5 hybrid 2B | 3.55 / 0.45 | 3.08 / 0.21 / 0.39 / 0.40 |
| Qwen3 4B | 4.76 / 1.45 | 5.13 / 0.55 / 3.28 / 3.29 |

Raw records: [0.6B](results/20261011T070004Z_vulkan_latency.json), [1.7B](results/20261011T070339Z_vulkan_latency.json), [hybrid 2B](results/20261011T071526Z_vulkan_latency.json), and [4B](results/20261011T070409Z_vulkan_latency.json); each has a separate CPU latency record. The three Qwen3 models show an approximately 2-second **server dispatch gap** on repeated Vulkan requests in this build. The logs show time between slot availability and launch; the precise cause is unproven. It persisted in exploratory tests without prompt caching and with altered batching settings. It is a local runtime finding, not an intrinsic property of the model architecture. The hybrid did not show the same gap.

### WDDM GPU memory samples

| Model | Shared peak sample | Dedicated peak sample | Samples |
| --- | ---: | ---: | ---: |
| Qwen3 0.6B | 1025 MiB | 134 MiB | 7 |
| Qwen3 1.7B | 1535 MiB | 164 MiB | 7 |
| Qwen3.5 hybrid 2B | 1646 MiB | 160 MiB | 18 |
| Qwen3 4B | 3072 MiB | 174 MiB | 16 |

The records are [0.6B](results/20261011T071008Z_gpu_memory.json), [1.7B](results/20261011T070920Z_gpu_memory.json), [hybrid 2B](results/20261011T071601Z_gpu_memory.json), and [4B](results/20261011T070848Z_gpu_memory.json). These are per-process Windows counters during separate runs, sampled about once per second. Short peaks may be missed. On an integrated GPU, even the WDDM “dedicated” allocation occupies physical system memory.

## Interpretation and decision

**Provisional best practical candidate: Qwen3.5 2B Q4_K_M on Vulkan.** It exceeds the 20 generated tokens/s engineering target (24.51) while its sampled benchmark process working set is about 2.17 GiB, and its repeated short-prompt TTFT is about 0.39 seconds. Its 7/10 smoke score is one question below 4B while being roughly 70% faster at decoding and using about one-third less benchmark working set. Those are actual measurements; **the 7/10 versus 8/10 difference does not establish comparable intelligence**. The 4B model is the stronger quality reference for the next, much larger held-out evaluation. The 0.6B is a fast runtime control, not a good current assistant on these ten tasks.

The best choice is therefore to prioritize **Path B**, a clearly attributed optimized derivative, for a useful offline assistant. Keep **Path A** as a small 3–10M-parameter educational and architectural research track. Training a competitive multi-billion-parameter model from scratch on this laptop is not a realistic objective. The first original research experiment should use a matched tiny-model control, and any useful optimization must be remeasured on the deployed backend.

### Limits and next evidence needed

1. Ten hand-written prompts are too few and too simple to quantify intelligence, reasoning, or instruction following. Exact match also marked a 4B response wrong because it included correct arithmetic plus extra prose. Freeze a larger English/Indonesian set and inspect errors before selecting a permanent base.
2. One benchmarking session is sensitive to thermal and background-load changes. An earlier 0.6B exploratory run was faster than its saved reproducible run. Re-run close decisions in alternating model order, at least five times, with temperature and plugged-in state recorded.
3. The TTFT table uses a short prompt. Measure 256-token and 2k-context chat turns before accepting the warm-TTFT target or longer-context memory claims.
4. Working set, WDDM counters, and file bytes describe different things. Whole-system peak RAM, actual power, and joules/token remain **unmeasured**. No performance-per-watt conclusion is justified.
5. No 7B/8B or 12B/14B checkpoint was run. A 7B/8B Q4 model may fit in 13.75 GiB usable RAM at limited context, but speed and paging are unknown. A 12B/14B Q4 model is a poor laptop-first target because its weight bytes, cache, runtime buffers, OS, and shared GPU allocations compete for the same 16 GiB physical RAM.

The [Qwen3.5 model card](https://huggingface.co/Qwen/Qwen3.5-2B) describes its dense hybrid architecture and [its GGUF conversion](https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/blob/main/Qwen3.5-2B-Q4_K_M.gguf) is attributed to Unsloth. Qwen's [0.6B](https://huggingface.co/Qwen/Qwen3-0.6B-GGUF), [archived 1.7B revision](https://huggingface.co/Qwen/Qwen3-1.7B-GGUF/tree/7fb011e9aee6e4dc7adf8430df9ea8de6a466aa3), and [4B Q4](https://huggingface.co/Qwen/Qwen3-4B-GGUF/blob/main/Qwen3-4B-Q4_K_M.gguf) identify the other checkpoints. AMD's [Windows ROCm matrix](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/compatibility/compatibilityryz/windows/windows_compatibility.html) does not list this 680M, so CPU PyTorch is the realistic training baseline; the working Vulkan path is for llama.cpp inference.

## Recheck the phase gate

From the workspace parent folder, run:

```powershell
py -3.14 .\outputs\ultra-efficient-llm-lab\src\verify_phase1.py
```

It hashes all four weights and checks the hardware snapshot, the eight throughput files, eight latency files, four quality files, and four WDDM files. A `PASS Phase 1 evidence` line is required before treating this report as verified. Phase 2 remains unopened until this gate has been met; it was met on 11 October 2026.
