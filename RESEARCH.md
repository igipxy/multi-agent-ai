# Architecture and optimization choices for this laptop

The performance bottleneck is not a single number. In autoregressive decoding the model reads much of its weights for every new token, while longer context also increases KV traffic. The Ryzen 7 6800H and Radeon 680M share two DDR5-4800 channels. Moving work to Vulkan may help compute and batching, but it does not add dedicated high-bandwidth VRAM. A method is attractive here only when its implementation has efficient **Windows CPU or Vulkan kernels**, its full state fits the usable RAM, and quality remains good.

## Architecture candidates

| Candidate | Potential benefit | Laptop-specific judgment |
| --- | --- | --- |
| Dense Transformer | Mature training and GGUF inference; easy to benchmark | Best practical starting point and control |
| GQA / MQA | Fewer KV heads reduce cache bytes and long-context memory bandwidth | Strong design choice for a *new* model; benefit is smaller at short context. Already built into many available base models; cannot simply toggle a trained MHA checkpoint to MQA without adaptation |
| Sliding/local attention | Caps attention work and cache to a window | Useful for long context, but can lose distant information. Test only where the model was trained for it or in a controlled tiny-model experiment |
| Mamba/SSM | Recurrent state can avoid a growing full attention cache | Research candidate. CPU/Vulkan kernel maturity and recurrent-state behavior matter more than asymptotic notation for short laptop chats |
| Transformer/SSM hybrid | Combines retrieval from attention with bounded-state layers | Promising research comparison after a supported checkpoint and GGUF runtime are verified; not the first custom implementation |
| MoE | Low *active* parameter count for a larger total capacity | All experts still consume storage/RAM, and routing/irregular accesses can hurt a shared-memory iGPU; poor first choice for 16 GiB |
| Layer/parameter sharing | Reduces weight bytes and potentially bandwidth | Worth a tiny-model ablation; repeated layers may reduce model capacity, and inference kernels may not exploit shared storage perfectly |

The [GQA paper](https://arxiv.org/abs/2305.13245) supports the KV-head trade-off. [Mamba](https://arxiv.org/abs/2312.00752) motivates recurrent sequence processing, and a [matched Mamba/Transformer study](https://arxiv.org/abs/2406.07887) reported promising hybrid results at 8B scale; that is evidence for a hypothesis, not evidence of speed on this 680M. [Gemma 2](https://arxiv.org/abs/2408.00118) is an example of interleaved local/global attention. The [Qwen3.5-2B model card](https://huggingface.co/Qwen/Qwen3.5-2B) specifies 18 Gated DeltaNet and 6 attention layers; this small checkpoint is a hybrid dense model, not one of the larger MoE variants.

## Compression and adaptation

| Method | Expected effect | Decision here |
| --- | --- | --- |
| Q8 weights | Near-original precision with roughly half FP16 storage | Good quality reference, especially on a small model |
| Q5/Q4 weights | Large storage and bandwidth reduction | Start with Q4_K_M for a useful model, then test Q5 if quality loss matters |
| Q3/Q2 weights | Smaller files | Use only after paired quality and speed tests; decoding may become slower if dequantization/kernel support is weak |
| KV-cache quantization | Saves cache memory at longer context | Later controlled test with the installed llama.cpp flags; monitor quality and prompt/decode speed |
| Quantization-aware training | Can recover some very-low-bit quality | Tiny-model research only initially; full 4B QAT is not a sensible laptop-first step |
| LoRA | Trains a small adapter while base weights remain fixed | A small CPU trial may be feasible; time 100 steps before committing |
| QLoRA | Low-bit base during adapter training | Current bitsandbytes documentation lists a Windows CPU backend, but this Qwen3.5 hybrid and its training speed have not been validated here. The 680M is not a supported ROCm training device in AMD's Windows matrix |
| Knowledge distillation | Transfer behavior from a stronger teacher | Useful if the teacher's terms permit it and held-out tests show a gain; local teacher generation may be slow |
| Structured pruning | Removes whole channels/blocks that dense kernels can exploit | Potentially useful after retraining; unstructured sparsity alone often does not speed dense CPU/Vulkan kernels |
| Low-rank factorization | Replaces a large matrix with smaller factors | Helps only when rank reduction preserves quality and runtime executes the factors efficiently |
| Vocabulary/embedding design | Smaller embeddings and output head | Important for tiny models, but an undersized vocabulary increases token count and runtime work |

Quantization is not a synonym for speed. Its actual benefit depends on the selected block format and kernels. The [llama.cpp quantizer](https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/README.md) documents formats, and its [perplexity tool](https://github.com/ggml-org/llama.cpp/blob/master/tools/perplexity/README.md) can check language-modeling degradation. A quality task set is also required because perplexity alone misses instruction behavior.

## Inference options in priority order

1. **GGUF and llama.cpp CPU/Vulkan:** confirmed working on this laptop. Use its exact build commit as part of every result.
2. **Threads and batch settings:** test 6, 8, 12, and 16 generation threads; more threads can lose to overhead, memory contention, or thermal limits. Keep prompt and decode settings recorded separately.
3. **Context length and KV cache:** begin at 2k context. Increase only for real use cases; cache size and TTFT rise with longer prompts. Test `--cache-type-k` and `--cache-type-v` only after a quality baseline.
4. **Flash attention:** the installed binary supports `-fa on|off|auto`. Leave it fixed during model comparison, then benchmark it as one independent variable.
5. **Memory mapping:** the installed build supports `--load-mode` choices. Mapping can improve startup/storage behavior, but working set and cold/warm file-cache effects need separate reporting.
6. **Speculative decoding:** may accelerate a larger target with a small draft, but loads another model and can be a net loss on small targets. Measure accepted drafts, added memory, TTFT, and final throughput before keeping it.

The [llama.cpp benchmark source](https://github.com/ggml-org/llama.cpp/blob/master/tools/llama-bench/llama-bench.cpp) confirms the current benchmark flags. The [official releases](https://github.com/ggml-org/llama.cpp/releases) include Windows CPU and Vulkan builds. AMD's [Windows Ryzen ROCm matrix](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/compatibility/compatibilityryz/windows/windows_compatibility.html) does not list Radeon 680M, so PyTorch ROCm is not part of the current plan.

## First original-research tests

- **GQA ratio:** hypothesis: halving KV heads lowers long-context memory and improves decode speed with little quality loss. Downside: less attention expressivity. Complexity: medium. Feasible on a 3–10M parameter CPU model. Test equal parameters, data, training tokens, and 256/1024 context; compare held-out loss, retrieval, bytes, and tokens/s.
- **Adaptive layer skipping:** hypothesis: easy tokens can use fewer layers. Downside: wrong skips can compound errors; gating overhead may erase savings. Complexity: medium to high. Feasible as a tiny-model experiment. Measure actual layers used, quality by difficulty, and wall-clock speed with the gate included.
- **Local/global attention mix:** hypothesis: fewer full-attention layers lower long-context cost. Downside: missed distant dependencies. Complexity: medium. Feasible on a tiny model; useful on the deployed checkpoint only if its trained architecture supports it. Test long-range retrieval and short-chat quality at fixed training budget.
- **Shared block weights:** hypothesis: reuse reduces model bytes and memory traffic. Downside: less independent capacity. Complexity: low to medium. Train a matched control with equal compute and compare validation loss plus actual GGUF or compiled inference speed.

Only call an idea an improvement after it wins a paired, repeated comparison. Negative results are valuable because they narrow the laptop's real design space.
