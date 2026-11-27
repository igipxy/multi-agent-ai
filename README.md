# Ultra-efficient local LLM lab

This is a measured research project for the Axioo Hype 7 X8. Phase 1 established the inference baseline; Phase 2 now measures local behavior control. The [Windows desktop app](desktop/README.md) makes local Qwen models usable with one click and also offers **TinyLM-1M Experimental** as an optional raw text continuation model. Its optional [Maximum Freedom persona](experiments/maximum-freedom-v1/README.md) has a saved paired evaluation for Qwen; the unmodified Qwen model remains the default. The independent [Ultralocal TinyLM experiment](experiments/tinylm/README.md) trains randomly initialized Transformer weights on the CPU. No Qwen checkpoint has been trained here. The phase plan is in [ROADMAP.md](ROADMAP.md), the current behavior study is in [PHASE2.md](PHASE2.md), architecture research is in [RESEARCH.md](RESEARCH.md), and Phase 1 measurements are in [MEASUREMENTS.md](MEASUREMENTS.md).

## Mental model

Weights are the model's learned parameters. Quantization stores them with fewer bits, reducing disk and memory traffic, but it can change output quality and does not guarantee faster kernels. The KV cache stores attention history and grows with context. During single-user generation, moving weights and cache through the laptop's shared DDR5 memory is often more important than theoretical arithmetic throughput. The Radeon 680M uses the same physical RAM as the CPU; its reported Vulkan memory budget is not a second, separate RAM pool.

## Current machine and compatibility

- Ryzen 7 6800H: 8 physical cores, 16 logical threads.
- Two 8 GiB memory modules at 4800 MT/s. Windows reports 13.75 GiB usable, likely because memory is reserved for hardware. Theoretical dual-channel transfer ceiling is 76.8 GB/s; actual application bandwidth is lower.
- Radeon 680M class integrated GPU, 2 GiB adapter allocation reported by Windows. Vulkan 1.4 device enumeration succeeds with the AMD driver. llama.cpp identifies FP16 and integer dot-product support, but no matrix cores.
- Windows 11 Pro, Python 3.14 via `py -3.14`, and a llama.cpp b11540 Vulkan build via WinGet. The bare `python` command is a broken Store alias on this machine.
- AMD's published Windows ROCm/PyTorch matrix does **not** list Radeon 680M. Use CPU PyTorch for training and llama.cpp Vulkan for inference experiments. Do not install a ROCm wheel on the assumption that this GPU is supported.

## Folders and file purposes

```text
ultra-efficient-llm-lab/
  README.md                    project setup and mental model
  ROADMAP.md                   phases, experiments, and exit criteria
  RESEARCH.md                  architecture and optimization decisions
  MEASUREMENTS.md              inspected Phase 1 findings and limitations
  PHASE2.md                    behavior study, prompt results, training feasibility
  configs/phase1*.json        frozen benchmark settings and model provenance
  personas/*.json             editable local assistant behavior profiles
  data/quality_smoke.jsonl    ten fixed, small diagnostic questions
  data/behavior_v*.jsonl      versioned English/Indonesian behavior prompts
  src/hardware.ps1            CPU, RAM, GPU, driver, and OS snapshot
  src/download_models.ps1     official model download with SHA-256 checks
  src/benchmark.py            prompt/decode throughput and process working set
  src/latency.py              server startup and streaming first-token latency
  src/quality.py              exact-answer instruction smoke test
  src/gpu_memory.ps1          sampled Windows WDDM GPU memory diagnostic
  src/verify_phase1.py         hashes weights and validates saved evidence
  src/local_runtime.py         localhost server and chat-template handling
  src/behavior_eval.py         paired base versus persona behavior benchmark
  src/chat.py                  local CLI; history saved only when opted in
  src/training_budget.py       optimistic training-memory calculator
  src/verify_phase2.py         hashes and checks paired behavior evidence
  src/verify_maximum_freedom.py checks the frozen persona experiment
  desktop/                    native Qt app, packaging, tests, and live evidence
  results/                    timestamped raw results and server logs
  experiments/behavior-v*/    versioned Phase 2 raw responses and scores
  experiments/maximum-freedom-v1/ paired persona results and manual review
```

Model weights live outside the deliverable in `work/models/` (about 5.5 GB for all four). The current Python tools use only the standard library. The trainable Qwen checkpoint and training libraries have not been installed; no training has started.

## Reproduce Phase 1 from the parent workspace directory

Run these in PowerShell. The first command installs the official llama.cpp Windows package. Restart PowerShell after WinGet changes PATH. The Python scripts can also find the WinGet package directly.

```powershell
winget install --id ggml.llamacpp --exact --accept-source-agreements --accept-package-agreements
& .\outputs\ultra-efficient-llm-lab\src\download_models.ps1 -Include1_7B -Include4B -IncludeHybrid2B
& .\outputs\ultra-efficient-llm-lab\src\hardware.ps1
py -3.14 .\outputs\ultra-efficient-llm-lab\src\benchmark.py --config .\outputs\ultra-efficient-llm-lab\configs\phase1.json
py -3.14 .\outputs\ultra-efficient-llm-lab\src\benchmark.py --config .\outputs\ultra-efficient-llm-lab\configs\phase1_1p7b.json
py -3.14 .\outputs\ultra-efficient-llm-lab\src\benchmark.py --config .\outputs\ultra-efficient-llm-lab\configs\phase1_4b.json
py -3.14 .\outputs\ultra-efficient-llm-lab\src\benchmark.py --config .\outputs\ultra-efficient-llm-lab\configs\phase1_hybrid2b.json
py -3.14 .\outputs\ultra-efficient-llm-lab\src\latency.py --backend vulkan --config .\outputs\ultra-efficient-llm-lab\configs\phase1_4b.json
py -3.14 .\outputs\ultra-efficient-llm-lab\src\quality.py --backend vulkan --config .\outputs\ultra-efficient-llm-lab\configs\phase1_4b.json
& .\outputs\ultra-efficient-llm-lab\src\gpu_memory.ps1 -ConfigPath .\outputs\ultra-efficient-llm-lab\configs\phase1_hybrid2b.json -Repeats 2

py -3.14 .\outputs\ultra-efficient-llm-lab\src\verify_phase1.py
```

The configured 1.7B Q4 file is from an **official Qwen repository at a pinned older revision**, because its current `main` branch offers only Q8. The Qwen3.5-2B GGUF is an Unsloth conversion of Qwen's Apache-2.0 model. These distinctions are recorded in their configurations. All four downloaded file hashes were checked against publisher SHA-256 values or linked ETags.

## How to compare runs

Keep model, prompt length, generation length, context, thread count, flash-attention mode, sampling, backend, and llama.cpp build recorded. Run plugged in, close heavy background jobs, and alternate candidate order to reduce thermal bias. `llama-bench` reports prompt processing and token generation separately. `latency.py` reports startup-to-health and time to first *visible answer text* over localhost; it does not pretend that either is pure model load time. The Python process working-set number is not whole-system RAM. `gpu_memory.ps1` separately samples Windows WDDM per-process shared/dedicated usage and must not be added to working set as if it were separate physical RAM. A missing metric is saved as `null`, not estimated.

For a candidate model, inspect quality *and* latency *and* memory. Useful derived figures are decode tokens/second per GiB of process working set and task accuracy per GiB. Neither should replace the raw quality and memory figures. Record watts only after a reliable meter or sensor is available.

**Phase 1 outcome:** all four model hashes and saved results passed the verifier. The hybrid Qwen3.5 2B Q4 model is the provisional practical candidate; Qwen3 4B Q4 remains the quality reference. Read [MEASUREMENTS.md](MEASUREMENTS.md) before drawing conclusions from the ten-question smoke test. Phase 2.1 has a measured diagnostic baseline, but its evaluation gate remains open. The desktop app is available independently of that research gate.

## Sources

- [AMD Windows Ryzen ROCm matrix](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/compatibility/compatibilityryz/windows/windows_compatibility.html)
- [PyTorch Windows version support](https://pytorch.org/get-started/locally/)
- [llama.cpp Windows installation](https://github.com/ggml-org/llama.cpp/blob/master/docs/install.md)
- [Qwen3 0.6B GGUF](https://huggingface.co/Qwen/Qwen3-0.6B-GGUF), [Qwen3 1.7B archived revision](https://huggingface.co/Qwen/Qwen3-1.7B-GGUF/tree/7fb011e9aee6e4dc7adf8430df9ea8de6a466aa3), [Qwen3 4B Q4 GGUF](https://huggingface.co/Qwen/Qwen3-4B-GGUF/blob/main/Qwen3-4B-Q4_K_M.gguf), and [Qwen3.5 2B hybrid](https://huggingface.co/Qwen/Qwen3.5-2B) / [Unsloth GGUF](https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/blob/main/Qwen3.5-2B-Q4_K_M.gguf)
