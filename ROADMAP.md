# Ultra-efficient local LLM: research roadmap

## Research question and decision rule

Which model and inference configuration gives the best **quality, response latency, and memory use** on this specific Axioo Hype 7 X8? A proposed improvement succeeds only if it wins a controlled comparison against the unchanged base model on the same hardware. Parameter count alone is not a quality score. Report a Pareto frontier: configurations that no other configuration beats on quality, speed, and memory at once.

**Primary path:** adapt and optimize an Apache-2.0 open-weight model. **Parallel learning path:** build a tiny model from scratch to understand tokenization, training, and architecture research. A locally trained tiny model will not match the practical quality of a model pretrained on far more data and compute.

## Phase 1 — Environment and baseline (verified)

**Objective:** prove the actual laptop can run local models and capture a reproducible CPU/Vulkan baseline.

**Knowledge:** quantized weights still need runtime buffers and a KV cache; the 680M shares system memory. Prompt throughput, decode throughput, and user-visible first-token latency answer different questions.

**Tools:** Windows PowerShell, installed Python `py -3.14`, official llama.cpp WinGet build, official Qwen GGUF weights. No Python packages are required.

**Implementation:** record hardware and drivers; hash each model; benchmark 512-token prompt and 128-token decode with 8 CPU threads and three repetitions; run CPU (`-ngl 0`) and Vulkan (`-ngl 99`) at identical settings; separately measure server startup and streaming TTFT; run a ten-task exact-answer smoke test; sample WDDM GPU memory during a separate generation run.

**Expected outputs:** `results/hardware.json`, timestamped throughput, latency, quality, and WDDM memory JSON. Raw llama-bench rows and actual responses are preserved. Watts remain null until a reliable meter is available.

**Test:** both backends complete without crash; a response is generated; the reported model hash matches the downloaded file; scripts compile and results contain finite throughput and latency values.

**Common problems:** fresh PowerShell may not see WinGet's PATH update; `python` is a broken Microsoft Store alias on this machine, so use `py -3.14`; a wrong GGUF filename causes a 404; GPU work can be slower under thermal or background load; Windows working set is not total RAM; server queue delays can inflate TTFT.

**Exit criterion:** baseline files and their limitations are inspected. This gate passed on 11 October 2026 using `src/verify_phase1.py`; the measured interpretation is in `MEASUREMENTS.md`. Phase 2 has not started.

## Phase 2 — Controlled local assistant behavior

The project priority changed after Phase 1: build a useful, locally configurable assistant first, and preserve intelligence while measuring over-refusal. The tiny from-scratch teaching model remains planned under Phase 6 as an architecture control. [PHASE2.md](PHASE2.md) contains the detailed six-milestone plan, current evidence, and gates.

**2.1 Behavior baseline:** freeze English/Indonesian prompts, inspect the unmodified checkpoint, and score exact answers separately from human-reviewed open responses. This initial stage is implemented, but the small test set is diagnostic rather than a final capability benchmark.

**2.2 Local configuration:** editable system prompt and persona JSON, privacy-first localhost chat, model switching through a config path. Keep sampling fixed in comparisons.

**2.3 Training feasibility:** calculate weight and optimizer memory floors, check actual Windows CPU library support, and time a short dry run only if it fits without paging. A GGUF inference quantization is not a training checkpoint.

**2.4 Fine-tuning experiment:** only after a reliable baseline and reviewed licensed data exist. Choose a small-model LoRA teaching trial if the 2B CPU trial is impractical.

**2.5 Controlled evaluation:** paired base/adapter comparison on held-out prompts, with over-refusal, factual errors, format, coherence, speed, latency, and memory reported separately.

**2.6 Efficient deployment:** package the winning local model or adapter, user settings, source notices, and a loopback-only chat/API. Build a web UI only after the behavior is measured.

**Phase 2 exit criterion:** a configured assistant is preferred only when human-reviewed legitimate-request behavior improves without a material accuracy or instruction-following regression. The current prompt experiments did not meet this criterion; no expensive training has begun.

## Phase 3 — Path B: useful custom derivative

**Objective:** build a clearly attributed derivative of a capable Apache-2.0 open-weight model.

**Knowledge:** base versus instruct weights, GGUF quantization versus trainable full-precision weights, LoRA adapters, license notices, dataset rights, and evaluation leakage.

**Tools:** Qwen model card and license, llama.cpp, CPU PyTorch and PEFT only if a timed small trial proves feasible. Current bitsandbytes documentation lists a Windows CPU backend, but compatibility and performance with this hybrid checkpoint are unverified on this laptop. Radeon 680M remains absent from AMD's Windows ROCm list.

**Implementation:** select the Phase 1 quality/speed winner; archive its unmodified measurements; prepare a narrow high-quality task dataset; try a short CPU LoRA run on the smaller model first. If full fine-tuning is too slow, focus on quantization, prompts, and inference configuration while keeping the adaptation claim precise. Export and benchmark the derivative if training succeeds.

**Expected outputs:** provenance and license file, dataset manifest, training configuration if applicable, adapter or GGUF, and before/after measurements.

**Test:** compare on held-out prompts absent from tuning data; no regression beyond the predeclared quality tolerance; speed and RAM are measured on the same backend.

**Common problems:** mistaking a re-quantized checkpoint for newly pretrained weights, unsupported GPU training wheels, catastrophic forgetting, teacher-generated data with unclear rights.

**Exit criterion:** a documented derivative whose change and measured benefit are specific and repeatable.

## Phase 4 — Compression and runtime optimization

**Objective:** find the best point on the quality/speed/memory frontier.

**Knowledge:** bits per weight, mixed quantization, KV cache growth, memory bandwidth, prompt versus decode bottlenecks, thermal throttling.

**Tools:** llama.cpp GGUF quantizer and benchmark; identical evaluation prompts and sampling.

**Implementation:** compare Q8, Q5, Q4, and selected Q3; then test thread counts, CPU/Vulkan placement, context lengths, flash attention, KV cache types, and memory mapping separately. Test speculative decoding only if a suitable draft is available and its overhead is measured.

**Expected outputs:** one row per configuration, with model hash, binary commit, exact flags, quality, throughput, TTFT, memory, and measurement conditions.

**Test:** repeat close decisions in alternating order, at least five times, while plugged in and at comparable thermal conditions. A candidate must beat the base outside run-to-run noise.

**Common problems:** 3-bit sometimes runs slower than 4-bit due to kernels; iGPU offload uses shared RAM; longer context can consume much more memory; speculative decoding can lose on small models.

**Exit criterion:** one recommended configuration and a documented Pareto frontier.

## Phase 5 — Rigorous quality evaluation

**Objective:** replace the smoke test with meaningful task coverage.

**Knowledge:** held-out sets, exact match versus semantic scoring, uncertainty intervals, contamination, paired evaluation, human blind review.

**Tools:** a small frozen English/Indonesian test suite and selected public benchmark subsets with versioned licenses. Use a local judge only where its errors are audited by humans.

**Implementation:** separate factual QA, extraction, instruction following, arithmetic/reasoning, and user tasks; keep prompt template and sampling fixed; report per-category results and confidence intervals rather than one opaque score.

**Expected outputs:** versioned question set, raw answers, scoring code, error analysis, and confidence intervals.

**Test:** manually inspect a sample of scored cases and rerun seeds where sampling matters.

**Common problems:** exact match penalizes a correct answer in extra prose; a model can score well on a small test by chance; training data can leak into evaluation.

**Exit criterion:** quality differences are credible enough to drive model selection.

## Phase 6 — Original architecture experiments

**Objective:** test new ideas on matched tiny models before attempting a larger derivative.

The from-scratch 3–10M-parameter teaching model originally planned as Phase 2 belongs here. Its tokenizer, held-out loss, checkpoint reload, and matched training-token budget will form the architecture control.

For each idea, register a hypothesis, predicted speed/memory/quality change, implementation cost, and falsification rule. First candidates: (1) GQA or MQA reduces KV memory at longer context but may lower quality; (2) a local/global attention mix reduces context work but may hurt long-range retrieval; (3) shared or low-rank blocks cut weight bytes but may reduce capacity; (4) adaptive layer skipping cuts easy-token compute but incurs gating overhead and may damage consistency. Train controls and variants on the same tokens and CPU budget. A Python-only recurrent kernel is unlikely to improve real laptop inference without a compiled backend.

**Exit criterion:** a repeated improvement over a matched control on a declared objective, or an honest negative result.

## Phase 7 — Offline deployment

**Objective:** make the chosen model usable through a local chat page and loopback API.

Use `llama-server` first: it already exposes an OpenAI-compatible API and a web UI. Add a custom interface only for a concrete missing need. Package model provenance, configuration, startup script, license notices, and local-only documentation. Verify that inference works after the download network is disconnected.

The user later requested one-click desktop chat before the behavior gate closed. The [native Windows app](desktop/README.md) reuses the same server and model, and was verified as a separate usability milestone; it does not change the Phase 2 research criteria.

**Exit criterion:** another local Windows session can launch the model, use the chat UI/API, and reproduce a smoke test.

## Target metrics (engineering goals, not predictions)

Phase 1 measured 24.51 generated tokens/second for the 2B hybrid and 14.39 for the 4B reference on Vulkan. For the practical candidate, preserve at least 20 tokens/second and seek a warm **256-token-prompt** TTFT below 2 seconds with no paging at 2k context. The current 0.39-second TTFT used a much shorter prompt and does **not** meet that evidence requirement. Reaching 20 tokens/second for this 4B model would need about a 39% gain; treat that as a stretch experiment, not an expected outcome. A candidate optimization should deliver at least 15% more decode speed **or** 20% less peak memory with quality within a predeclared tolerance, after repeat runs. Power per watt remains unscored until a reliable meter or supported sensor is available.

## Source trail

- [AMD Windows ROCm support matrix](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/compatibility/compatibilityryz/windows/windows_compatibility.html)
- [llama.cpp Windows installation](https://github.com/ggml-org/llama.cpp/blob/master/docs/install.md) and [llama-bench options](https://github.com/ggml-org/llama.cpp/blob/master/tools/llama-bench/llama-bench.cpp)
- [Qwen3 0.6B model](https://huggingface.co/Qwen/Qwen3-0.6B-GGUF) and [Qwen3 4B Q4 model](https://huggingface.co/Qwen/Qwen3-4B-GGUF/blob/main/Qwen3-4B-Q4_K_M.gguf)
- [GQA paper](https://arxiv.org/abs/2305.13245), [Mamba paper](https://arxiv.org/abs/2312.00752), [Mamba hybrid study](https://arxiv.org/abs/2406.07887)
- [llama.cpp quantization](https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/README.md) and [perplexity evaluation](https://github.com/ggml-org/llama.cpp/blob/master/tools/perplexity/README.md)
