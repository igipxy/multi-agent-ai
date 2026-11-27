# Data and training

## Data integrity

`prepare_data.py` validates nonempty documents, removes exact duplicate documents after trimming surrounding whitespace, shuffles with a recorded seed, and splits at document level (80/10/10). It trains the tokenizer on train documents only. Each split is packed with an end-of-document token into a separate little-endian `uint16` stream. The manifest records source, license, source hash, config hash, tokenizer hash, document hashes, split hashes, sizes, and counts. Training memory maps the token files instead of loading them entirely into RAM.

The local synthetic generator is for mechanical debugging and deliberate memorization. The bounded Alice source is human-authored and listed as public domain in the USA by [Project Gutenberg](https://www.gutenberg.org/ebooks/11); check local law before redistribution. Splitting its 12 chapters gives a clear document boundary, but chapters from one book share style and story. Its one-chapter validation/test sets are weak estimates of generalization. Source format and license should be reviewed again before adding other corpora.

TinyStories was deliberately excluded from the initial experiment: its [official dataset card](https://huggingface.co/datasets/roneneldan/TinyStories) identifies GPT-generated text, contrary to the no-teacher-data requirement. It lists `cdla-sharing-1.0` and multi-gigabyte scale. No TinyStories download or training code is silently invoked.

For future instruction examples, `src/instruction_data.py` validates one JSON object per line with nonempty `user`, `assistant`, `language` (`en`, `id`, or `mixed`), `source`, and `license` strings. Run `python -m src.instruction_data path.jsonl` to validate a local file. This schema is prepared only; current pretraining does not load it, and no instruction tuning has occurred.

## Optimizer and resume

The CPU loop uses FP32, AdamW, warmup plus cosine learning-rate decay, gradient accumulation, global norm clipping, finite-loss/gradient checks, periodic validation and checkpoints, deterministic seeds and sampling, and a strict 900-second per-command ceiling. Outputs use a new run directory; a checkpoint is first written to a temporary file and then renamed atomically. Checkpoints include weights, optimizer, scheduler, step, configuration, dataset and tokenizer identity, and Python/NumPy/PyTorch/sampling RNG states. Resume rejects a changed config or dataset identity. CPU resume is tested against an uninterrupted run for bitwise-equal weights.

To resume a run, keep the same config and manifest, and set a later **total** optimizer step:

```powershell
& $tinyPy -m src.train --config .\configs\tiny_1m.yaml --manifest .\data\processed\alice-my-v1\manifest.json --resume .\results\runs\alice-my-smoke-v1\step_000060.pt --stop-step 80 --max-wall-seconds 300
```

The `max_steps` in the YAML fixes the schedule; changing it is intentionally rejected on resume. Runs beyond that schedule require a new config and run. With the existing 100-step configs, the example above can continue to 80 or 100 steps only. Avoid training on validation/test data or retraining the tokenizer with held-out documents. The code does not guarantee exact determinism across PyTorch versions or different hardware.
