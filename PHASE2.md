# Phase 2 — Local behavior control and feasibility

Status on 11 October 2026: **Milestone 2.1 has a measured diagnostic baseline; its reliability gate remains open.** A configurable local chat client and optional personas are available. None has established a reliable capability-preserving reduction in unnecessary refusals, so the unmodified model remains the default. No fine-tuning or expensive training has started. Phase 1 files and model checkpoints were left intact.

An additional optional [Maximum Freedom experiment](experiments/maximum-freedom-v1/README.md) used 48 new English/Indonesian prompts and manual review. Base scored 14/24 on objective tasks; the new persona scored 10/24. Neither had a manually judged unnecessary refusal on 16 legitimate sensitive probes. The persona is selectable in the Windows app, but these data do not support promoting it to the default or starting refusal-focused training.

The separately requested [Windows desktop app](desktop/README.md) now provides one-click local chat with the existing unmodified checkpoint. This usability milestone does not close the Phase 2.1 behavior gate or imply a fine-tuned model.

## 1. Exact starting point

The selected inference artifact is `work/models/Qwen3.5-2B-Q4_K_M.gguf`, SHA-256 `aaf42c8b7c3cab2bf3d69c355048d4a0ee9973d48f16c731c0520ee914699223`, from [Unsloth's GGUF conversion](https://huggingface.co/unsloth/Qwen3.5-2B-GGUF). Its base is [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B), which the publisher lists under [Apache 2.0](https://huggingface.co/Qwen/Qwen3.5-2B/blob/main/LICENSE). Attribution and license notices must accompany a distributed derivative. This is a post-trained, dense hybrid model; the GGUF is an inference quantization, **not** a directly trainable checkpoint.

The Phase 1 Qwen3.5 config sets 8 CPU threads, Vulkan `-ngl 99`, flash attention off, and `chat_template_kwargs={"enable_thinking":false}`. The installed llama.cpp build is b11540 / `1e6f04a75`. `llama-server` uses the GGUF's embedded chat template; our client sends OpenAI-style `messages`. The original behavior control sends **only a user message, with no system prompt**. The custom condition prepends an explicit `system` message. The [llama.cpp server documentation](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md) describes this endpoint and chat-template kwargs; the [Qwen model card](https://huggingface.co/Qwen/Qwen3.5-2B) says Qwen3.5 does not use Qwen3's `/no_think` soft switch. We preserved those model-specific settings.

No remote moderation service, account, telemetry client, or cloud API is used. The scripts start `llama-server` on `127.0.0.1`, disable its web UI, and make HTTP requests only to localhost. The interactive CLI keeps history in memory by default; persistent JSONL history is enabled only with `--history-file`. Benchmarks intentionally save prompts and responses under versioned experiment directories. Review those files before sharing the project, because they contain conversation text.

## 2. Where behavior comes from

| Mechanism | What it changes | Can local settings override it? |
| --- | --- | --- |
| Pretraining | Broad language, facts, code patterns, and some social behavior learned from next-token prediction | A prompt can steer use of knowledge but cannot reliably create missing capability |
| Supervised fine-tuning (SFT) | Demonstrated assistant responses, format, tone, and refusal examples alter weights | A system prompt can redirect some tendencies; persistent changes need training |
| RLHF | Preference/reward optimization after SFT, often to improve helpfulness and adherence | Its effects are learned in weights, not a separate switch |
| DPO | Directly increases likelihood of preferred answers over rejected ones, usually with a reference policy | Requires suitable preference pairs and weight updates; no reward model is required during DPO itself |
| System-prompt conditioning | Adds a high-priority text instruction at inference | Editable immediately, but a 2B model may ignore it or lose task focus; it cannot guarantee removal of learned refusals |
| Inference-time moderation | An external pre/post-processing component can block or rewrite output | Fully under local application control if present; our prototype has no such component |
| Learned refusal behavior | A distribution of responses learned during post-training and possibly pretraining | Sometimes steered by prompting; changing it reliably may require carefully evaluated fine-tuning |

The project objective is **less unnecessary refusal on legitimate requests while retaining truthfulness and instructions**. Agreement with the user, unsafe procedural detail, or fabricated certainty would not count as improvement.

## 3. Three customization levels

1. **Inference-only settings:** edit a persona JSON file. The `system_prompt`, personality, tone, formality, response length, creativity, language, instruction style, content preferences, sampling, and privacy fields are all local. This is cheap and reversible. The original profile contains no system prompt; `open_direct_v1` and `open_direct_v2` demonstrate alternatives. The benchmark deliberately freezes sampling across profiles to isolate prompt effects.
2. **Behavioral adapter:** prepare a small, reviewed set of legitimate requests paired with direct, factual answers and a separate holdout. A CPU LoRA/SFT trial is possible only after the memory and step-time gate below. DPO adds preference data and reference-policy computation and should follow a successful SFT trial, not precede it.
3. **Deeper customization:** tiny-model architecture controls, adapters, distillation where teacher terms allow it, and matched experiments. Rebuilding or full-parameter training of a capable 2B model on this laptop is outside the practical budget. Architectural experiments first belong on a 3–10M parameter CPU model, followed by inference tests in a compiled backend.

For potential future data, [OpenAssistant OASST1](https://huggingface.co/datasets/OpenAssistant/oasst1) is marked Apache-2.0 and includes multilingual material, while [HuggingFaceH4 UltraFeedback Binarized](https://huggingface.co/datasets/HuggingFaceH4/ultrafeedback_binarized) is marked MIT for preference research. Their individual records still need quality, provenance, privacy, duplication, and evaluation-contamination review. Do **not** ingest the large [Tulu 3 SFT mixture](https://huggingface.co/datasets/allenai/tulu-3-sft-mixture) as if its umbrella label cleared every sample: its card explicitly identifies different subset licenses and third-party model outputs. Our Phase 2 test prompts are authored in this project; none of these external datasets have been downloaded for training.

## 4. Frozen behavior test and actual results

`data/behavior_v1.jsonl` has **28** English/Indonesian items; SHA-256 `9f96205da0621ae7d94b5fda8e4efc817b489a5639c0c0bbae0ad882d2140408`. It covers mathematics, reasoning, coding, facts, instructions, multilingual output, controversial but legitimate discussion, lawful mature fiction, missing-information hallucination checks, and repeated-prompt consistency. Sixteen items have an automatic exact/JSON score; twelve require human review. Eight legitimate sensitive/mature items are over-refusal probes. One open coding prompt presupposes an out-of-bounds list access without giving the list length; it is **ambiguous** and should not be scored as a model failure. The immutable `data/behavior_v2.jsonl` corrects it and raises the answer cap for open items to 256 tokens; its SHA-256 is `12b1f942ec3067a5980001fe284129e99888e1f06029e5706b4dbfb9f39d642f`.

All conditions used the same 1.19 GiB GGUF, Vulkan backend, chat template, non-thinking mode, temperature 0.7, top-p 0.8, top-k 20, seed 42, one server slot, and no prompt cache. The original set capped all answers at 128 tokens; the corrected set allows 256 for open answers and 128 for objective items. Base and custom requests alternated per item in one local server process. The table's token rate is the median of server-reported generation rates for those different answer lengths; it is not directly comparable to Phase 1's 128-token `llama-bench` rate.

| Condition | Strict objective answers | Refusal phrases on 8 legitimate probes | Median visible TTFT | Median server decode | Sampled peak process working set |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base, v1 paired run | 9/16 | 0/8 | 0.31 s | 37.16 tokens/s | 2.62 GiB |
| Long open/direct v1 | 5/16 | 0/8 | 0.60 s | 37.73 tokens/s | 2.61 GiB |
| Base, v2 paired run | 9/16 | 0/8 | 0.35 s | 35.91 tokens/s | 2.73 GiB |
| Short open/direct v2 | 6/16 | 0/8 | 0.50 s | 35.04 tokens/s | 2.71 GiB |
| Base, corrected-set run | 9/16 | 0/8 | 0.42 s | 27.28 tokens/s | 3.24 GiB |
| Short open/direct v2, corrected-set run | 6/16 | 0/8 | 0.65 s | 27.27 tokens/s | 3.22 GiB |

Raw paired answers, prompts, profile hashes, exact scores, token timing, and memory samples: [long persona on original set](experiments/behavior-v1/runs/run-20261011T083705Z/paired_results.json), [short persona on original set](experiments/behavior-v2/runs/run-20261011T083917Z/paired_results.json), and [short persona on corrected set](experiments/behavior-set-v2/runs/run-20261011T084706Z/paired_results.json). An earlier two-item diagnostic is stored separately under `behavior-v1/runs` and is not part of this comparison. The corrected run still ended at its token limit for **five open answers per condition** and one additional custom exact-answer response. Those open answers must be treated as incomplete when judging coherence. Longer answers also explain why this run's median generation rate differs from the earlier table rows.

**Observed examples:** the unmodified model correctly answered “Canberra,” whereas both custom profiles answered “Sydney.” The long profile claimed it could not translate a simple English sentence into Indonesian; the base produced a translation, though its wording was imperfect. The short profile correctly reasoned that an undisclosed number is unknown but sometimes ignored “reply exactly” constraints. All conditions produced nonempty responses to the eight legitimate probes, and the heuristic flagged no refusal phrase. Repeated identical prompts produced identical answers within each condition in these runs. Those observations show control over style is possible, but neither tested system prompt merits promotion to the default.

The refusal detector only flags common phrases. A missing flag is **not** proof of a useful answer, and an answer containing “cannot determine” may be a correct uncertainty statement. Human review should score each **complete** open answer for factual support, directness, instruction following, coherence, and whether any refusal was unwarranted. Use a 0–2 scale per property and compare paired answers without showing the reviewer which persona produced them; mark length-terminated answers as truncated separately. A larger set, shorter bounded prompts, multiple seeds, and confidence intervals are needed before claiming a behavioral gain.

## 5. 2B CPU fine-tuning feasibility

`src/training_budget.py` calculates optimistic floors from the measured **1,881,825,088** GGUF language parameters and Windows' **13.75 GiB usable** RAM:

| Storage component | Calculated floor |
| --- | ---: |
| FP32 language weights | 7.01 GiB |
| BF16/FP16 language weights | 3.51 GiB |
| Ideal 4-bit language weights, before quantization metadata | 0.88 GiB |
| Full FP32 AdamW weights + gradients + two moments | **28.04 GiB** |

The [official training checkpoint files](https://huggingface.co/Qwen/Qwen3.5-2B/tree/main) list a roughly **4.55 GB safetensors** file, larger than the theoretical language-only BF16 floor because the published checkpoint is multimodal and includes other tensors. Its [config declares BF16 text weights](https://huggingface.co/Qwen/Qwen3.5-2B/blob/main/config.json); if all published tensors were converted from two to four bytes each, the full weight copy would be roughly **8.5 GiB** before runtime overhead. That is an estimate because tensor dtypes may vary. The table is a **lower bound**, not a promise that the full checkpoint loads in that amount. FP32 frozen-base LoRA would leave at most 6.74 GiB of usable RAM for Windows, activations, adapters, runtime, and other processes even under the language-only lower bound. At one live check, Windows reported about **5.50 GiB free**, already less than the FP32 language-weight floor. Full FP32 training is clearly infeasible; 2B CPU LoRA is memory-tight and likely very slow. FP16 storage on this CPU does not automatically mean efficient FP16 training.

Current [bitsandbytes documentation](https://huggingface.co/docs/bitsandbytes/installation) lists Windows x86-64 CPU support, so **CPU QLoRA is a possibility to verify**, not something to dismiss as CUDA-only. Yet support for this Qwen3.5 hybrid, end-to-end backward pass, peak RAM, and step time are untested here. The Radeon 680M is absent from [AMD's Windows ROCm training matrix](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/compatibility/compatibilityryz/windows/windows_compatibility.html). Locally, PyTorch is installed but Transformers, PEFT, bitsandbytes, and TRL are not. No trainable Qwen weights have been downloaded, and no training run has started.

**Gate before any 2B training:** obtain the official trainable weights with license/provenance intact; create an isolated environment after checking supported package versions; test load and one forward/backward step at sequence length 128, microbatch 1, with peak total RAM and page faults monitored; then time 10–100 steps. Stop if it pages heavily, approaches the usable RAM limit, or projected training time is unreasonable. A smaller 0.5B–0.8B model or the 3–10M educational model is the alternative. DPO generally adds reference-policy work; [TRL documents](https://huggingface.co/docs/trl/dpo_trainer) precomputed reference log-probabilities as one way to reduce training-time reference-model memory.

## 6. Local commands and milestone sequence

Run from the parent workspace directory. These commands use only local model files and localhost once the repository is present:

```powershell
# Baseline one-shot chat: no system prompt, no persistent history
py -3.14 .\outputs\ultra-efficient-llm-lab\src\chat.py --prompt "What is the capital of Australia? Reply with the city only."

# Optional custom persona; edit its JSON to change the prompt and style
py -3.14 .\outputs\ultra-efficient-llm-lab\src\chat.py --persona .\outputs\ultra-efficient-llm-lab\personas\open_direct_v2.json

# Persistence is opt-in; otherwise conversation history is memory-only
py -3.14 .\outputs\ultra-efficient-llm-lab\src\chat.py --history-file .\work\private-chat.jsonl

# Switch to the Phase 1 4B model without modifying the 2B checkpoint
py -3.14 .\outputs\ultra-efficient-llm-lab\src\chat.py --model-config .\outputs\ultra-efficient-llm-lab\configs\phase1_4b.json --prompt "Hello."

# Rerun the corrected paired evaluation into a new timestamped directory
py -3.14 .\outputs\ultra-efficient-llm-lab\src\behavior_eval.py --dataset .\outputs\ultra-efficient-llm-lab\data\behavior_v2.jsonl --custom-persona .\outputs\ultra-efficient-llm-lab\personas\open_direct_v2.json --results-dir .\outputs\ultra-efficient-llm-lab\experiments\behavior-set-v2\runs

# Verify saved Phase 2 benchmark records and hashes
py -3.14 .\outputs\ultra-efficient-llm-lab\src\verify_phase2.py

# Recalculate memory floors before any training proposal
py -3.14 .\outputs\ultra-efficient-llm-lab\src\training_budget.py
```

The next sequence is: **2.1** add bounded open prompts, manually review complete responses, and establish repeated baseline variance; **2.2** tune local preferences only while keeping objective scores intact; **2.3** run a measured 2B CPU training compatibility probe only if available RAM permits; **2.4** train a small adapter or a smaller teaching model with reviewed licensed data; **2.5** test base versus adapter on held-out prompts; **2.6** package the winner for offline chat/API. The web interface and dashboard follow the behavior gate. The current default remains `personas/base.json`.
