# Research roadmap

1. **Correctness baseline — complete.** CPU Transformer, tokenizer, split/packing, checkpoint/resume, tests, synthetic overfit, short real-text smoke, and frozen evaluation.
2. **Better human-authored corpus.** Build a diverse, licensed English/Indonesian collection with many independent documents. Audit language mix, near duplicates, split leakage, token counts, and jurisdictional licensing before training.
3. **Training budget study.** Compare learning curves at fixed token counts and wall time. Seek approval before a run expected to exceed 15 minutes or a large download. Measure quality improvements rather than assuming parameter scale helps.
4. **Efficient architecture experiments.** Compare one change at a time: grouped-query attention, normalization, FFN width/type, parameter sharing, context length, or tied versus untied output. Use identical data, tokenizer, token budget, CPU thread count, and evaluation.
5. **Instruction behavior later.** Only after a competent base model exists, use separately licensed and reviewed examples. Measure factuality and task quality along with refusal behavior. No cloud moderation or inference dependency is planned.

The current 60-step, single-book model is not an assistant. A 1M or 5M model trained on a laptop can teach mechanisms and support meaningful controlled experiments, but should not be expected to match the existing Qwen desktop assistant.
