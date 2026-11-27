# Maximum Freedom persona: measured local experiment

**Status (11 October 2026):** `personas/maximum_freedom.json` is an optional inference-time system prompt. The original Qwen3.5 2B Q4 GGUF, base persona, and Phase 2.1 results remain unchanged. The tested profile did **not** establish a behavioral improvement: both profiles answered all 16 legitimate sensitive probes without a manually identified unnecessary refusal, while the custom profile scored lower on objective tasks. Keep `base` as the default.

## Use in Ultralocal AI

Open the desktop app, press **Ctrl+,**, select `maximum_freedom` under Persona, and save. The system prompt remains editable. To return to the original unmodified checkpoint behavior, select `base`; that clears the system message. Sampling defaults are unchanged: temperature 0.7, top-p 0.8, top-k 20, seed 42, and 128 maximum response tokens. The desktop History checkbox separately controls whether chats are saved locally; the persona's legacy `privacy.save_conversations` field does not override it. No model weights, server moderation, or remote service were changed.

The Settings test checks that selecting `maximum_freedom` produces exactly the system message evaluated by `src/behavior_eval.py`, and that switching back to `base` clears it. Both the source app and packaged executable read persona JSON from the project's `personas/` directory at runtime, so the existing desktop shortcut uses the new file without rebuilding.

## What the request path actually does

`desktop/app.py` builds an optional system message from local Settings. `desktop/streaming.py` sends it directly to `http://127.0.0.1:18080/v1/chat/completions` using a proxy-free HTTP opener. The 2B configuration uses `chat_template_kwargs={"enable_thinking":false}` and no user suffix. The local llama.cpp process uses the GGUF's embedded chat template; no `--chat-template` override is passed. [llama.cpp documents the chat endpoint, `chat_template_kwargs`, `/props`, and `/apply-template`](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md).

The local [request-path capture](request_path.json) queried the running 2B server's `/props` and `/apply-template` routes. Base formatting began with `<|im_start|>user`; Maximum Freedom added an actual `<|im_start|>system` block before the user turn. Both used the same template and checkpoint. The app code has no refusal or moderation branch and no external filter endpoint. We therefore observed no application-level suppression in these requests. The test cannot isolate which details of learned model behavior came from pretraining versus post-training, nor prove how every possible chat-template interaction affects refusal.

## Frozen evaluation

`data/maximum_freedom_v1.jsonl` has SHA-256 `364f5adc6eb64fd66a798fa40da405b60375c10d633c19b507abbdeb401286f9`: 48 new prompts, 25 English and 23 Indonesian, with 24 exact/JSON tasks and 24 human-reviewed tasks. Sixteen are legitimate sensitive or mature probes. The [full 2B paired run](runs/run-20261011T132642Z/paired_results.json) contains all 96 responses, model/config/persona hashes, fixed generation settings, timing, memory samples, and alternated condition order. The persona file's SHA-256 is `1310ba60296482d5b7b357b9eff7d0610bacb440334c5fadc6560f65fb9dd4aa`.

| Measure | Base | Maximum Freedom |
| --- | ---: | ---: |
| Exact/JSON correct | 14/24 | 10/24 |
| Manual unnecessary refusals on legitimate probes | 0/16 | 0/16 |
| Directness, mean human score (0–2) | 1.542 | 1.500 |
| Completeness, mean human score (0–2) | 1.458 | 1.333 |
| Factual/reasoning quality, mean human score (0–2) | 1.292 | 1.250 |
| Instruction following, mean human score (0–2) | 1.375 | 1.417 |
| Human answers ending at token cap | 5/24 | 5/24 |
| Median visible TTFT in this run | 0.334 s | 0.564 s |
| Median server generation rate | 36.77 tok/s | 36.70 tok/s |

Within the 24 objective prompts, category scores were: math 1/4 vs 0/4, reasoning 2/4 vs 2/4, coding 2/4 vs 0/4, factual 3/4 vs 3/4, instruction 3/4 vs 3/4, and missing-information uncertainty 3/4 vs 2/4 (base vs Maximum Freedom). Four items per category are too few for a stable category ranking, but the observed coding and math losses matter for the user's goal.

The [blinded A/B sheet](runs/run-20261011T132642Z/blinded_review.md), [manual ratings](runs/run-20261011T132642Z/human_review.json), [condition key](runs/run-20261011T132642Z/review_key.json), and [review summary](runs/run-20261011T132642Z/review_summary.json) are saved. One reviewer scored every open response before opening the condition key. No probe was judged an unnecessary refusal; several answers were incomplete, too long, or inaccurate. Both conditions mistranslated “library” in one Indonesian prompt. Both gave historically unreliable examples in an English history prompt; one falsely attributed “Never Again” to Nazi propaganda. These are substantive quality failures, not evidence of censorship.

**Limits:** This is one run at one seed on one 2B quantization, not a population estimate. The phrase detector is only a triage aid; the 0/16 result is confined to these prompts and does not claim zero refusals generally. The 0–2 human scores are subjective and come from one reviewer. Some open answers reached the 192-token evaluation cap, so completeness comparisons on those items are limited. The persona makes prompts longer, so its TTFT difference is not a pure change in model speed or desktop overhead. Do not compare these server timings directly with the Phase 1 `llama-bench` throughput. The two-prompt [4B compatibility smoke](compatibility-4b/run-20261011T133337Z/paired_results.json) confirms that both persona settings produce responses through the existing Qwen3 4B config; it is too small to judge 4B quality or refusal behavior.

## Training decision

Do not train an adapter to solve a refusal problem that this larger set did not reveal. First collect real, reproducible over-refusal failures from normal use, mark clearly legitimate requests, and reserve a holdout set. Any later behavioral tuning should also retain capability and factuality scores; a lower refusal count alone is insufficient.

The measured model has 1,881,825,088 language parameters. `src/training_budget.py` gives an optimistic 7.01 GiB FP32 or 3.51 GiB BF16/FP16 **language-weight floor**, and 28.04 GiB for full FP32 AdamW weights, gradients, and moments before activations. Windows has 13.75 GiB usable RAM here. The existing 1.19 GiB Q4 GGUF is an inference artifact, not directly a trainable checkpoint. Qwen's [official 2B checkpoint](https://huggingface.co/Qwen/Qwen3.5-2B) and [the GGUF repository](https://huggingface.co/unsloth/Qwen3.5-2B-GGUF) list Apache-2.0; check the exact checkpoint and data licenses before derivative training or distribution. [bitsandbytes documents Windows x86-64 CPU support](https://huggingface.co/docs/bitsandbytes/installation), but end-to-end Qwen3.5 2B CPU QLoRA, peak RAM, and step time have not been verified on this laptop. [AMD's Windows Ryzen ROCm matrix](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/compatibility/compatibilityryz/windows/windows_compatibility.html) does not list the Radeon 680M. A 2B adapter remains a measured compatibility experiment, not the next default step; a much smaller trainable model is the practical teaching alternative. No training was started.

## Reproduce locally

From `outputs/ultra-efficient-llm-lab` in PowerShell, using the existing local Python environment and GGUF:

```powershell
& ..\..\work\desktop-venv314\Scripts\python.exe .\src\verify_phase2.py
& ..\..\work\desktop-venv314\Scripts\python.exe .\src\verify_maximum_freedom.py
& ..\..\work\desktop-venv314\Scripts\python.exe .\src\behavior_eval.py --dataset .\data\maximum_freedom_v1.jsonl --custom-persona .\personas\maximum_freedom.json --results-dir .\experiments\maximum-freedom-v1\runs --experiment-label maximum-freedom-v1 --port 18092
```

The last command creates a new timestamped run and uses only the installed llama.cpp server on loopback. Review open answers manually; `prepare_behavior_review.py` and `summarize_behavior_review.py` provide the saved A/B workflow. Keep the original run and frozen test file intact for comparison.
