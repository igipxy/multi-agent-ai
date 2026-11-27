# Architecture and tokenizer

Each input token is mapped to a learned embedding and added to a learned position embedding. Each pre-LayerNorm block applies multi-head causal self-attention, a residual connection, a two-layer GELU feed-forward network, and another residual connection. A final LayerNorm feeds an output projection tied to the input embedding matrix. The code uses PyTorch's `scaled_dot_product_attention(is_causal=True)`; a unit test changes future tokens and confirms that earlier logits stay unchanged.

For next-token training, `data.py` constructs inputs `x = tokens[i:i+T]` and targets `y = tokens[i+1:i+T+1]`. Cross-entropy is the negative log probability of the correct next token averaged over the batch and sequence. Perplexity is `exp(cross_entropy)`. These are token-level metrics, dependent on this tokenizer; compare only compatible corpora and tokenizers.

The tokenizer uses Hugging Face `tokenizers` to train **new** byte-level BPE merges from each dataset's training split. Byte-level encoding preserves English, Indonesian, whitespace, punctuation, and Unicode round trips. The vocabulary contains `<|endofdoc|>`, `<|system|>`, `<|user|>`, and `<|assistant|>`; only the end-of-document token is used in current pretraining. The manifest records tokenizer SHA-256 and exact vocabulary size, and checkpoint loading rejects a mismatched tokenizer. A token-by-token generated suffix can still end in an incomplete UTF-8 byte sequence, rendered as a replacement symbol; ordinary encode/decode of complete text round trips exactly.

| Config | Layers | Width | Heads | FFN | Vocabulary | Context | Actual trainable parameters |
|---|---:|---:|---:|---:|---:|---:|---:|
| TinyLM-1M | 2 | 128 | 4 | 512 | 4,096 | 128 | 937,472 |
| TinyLM-5M | 4 | 256 | 4 | 1,024 | 8,192 | 256 | 5,322,240 |
| TinyLM-10M | 6 | 320 | 8 | 1,280 | 8,192 | 256 | 10,101,760 |

These are conventional baseline choices, not a new architecture. The `ModelConfig` dataclass isolates dimensions for future controlled comparisons. Change one architectural feature at a time and hold training tokens, data split, tokenizer, evaluation prompts, CPU settings, and measurement method constant.
