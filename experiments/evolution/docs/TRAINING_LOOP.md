# Controlled training loop

The controller records `IDLE → PREPARING_DATA → VERIFYING_DATA → READY_TO_TRAIN → TRAINING → EVALUATING → AWAITING_APPROVAL → PROMOTED/REJECTED`. Errors and interrupts become `FAILED` or `CANCELLED`. State and configuration hashes are saved atomically. Completed cycles cannot be replayed. `--resume` only loads a compatible checkpoint during the training stage; tokenizer, dataset and configuration identities must match.

Current reviewed settings are 120 CPU FP32 optimizer steps, batch 16, eight CPU threads, AdamW at 3e-4 with warmup/cosine decay, gradient clipping at one, at most 480 training seconds, at most 2 GiB process RSS and a disk-space precheck. Assistant answer and end token carry task loss; context and question are masked. A small general prose term is mixed in, and actual processed prose tokens are logged. This is one pilot variant; task-only versus mixed training is not yet a controlled two-arm comparison.

Checkpoints are atomically saved by TinyLM's existing checkpoint module. The run logs loss, token counts, elapsed time, RAM, and checkpoint hashes. Early cap or interruption cannot promote a partial candidate. Promotion to the research registry is separate from desktop deployment.
