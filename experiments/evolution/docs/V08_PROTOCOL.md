# v0.8: pair-preserving contrastive question learning

This is a **single bounded research comparison**, not desktop deployment. Both TinyLM-5M arms start from the unchanged v0.3 foundation checkpoint and bilingual tokenizer, with fresh AdamW state and the same sampled task rows, order, prose windows, 240 steps, learning-rate schedule and eight CPU threads. They differ only in an auxiliary answer-ranking loss. No Qwen suggestions are admitted to this run; previous teacher proposals were not reliably schema-valid, and the deterministic data already provides independently checked labels.

## Pair data and splits

`v08_data.py` reuses the reviewed v0.7 sentence grammars through a backward-compatible generator hook and writes first-class `*_pairs.jsonl` records. Strong-distractor and single-fact groups are assigned in adjacent English/Indonesian indices to avoid v0.7's English-only periodic sampling. Pair records include context, facts, both questions and answers, language, row IDs, targets and verification version. Rule labels, distinct correct answers, same-context constraints, group separation, reserved combinations/templates/names, row hashes and pair hashes are checked before training.

Train and validation use separate seeds. Diagnostic and sealed confirmation splits are generated before any training. The controller evaluates only validation and diagnostic splits until eligibility is established. It never gives confirmation rows to the teacher or training sampler.

Each optimizer step samples **six complete pairs**, three English and three Indonesian, plus four single-fact/missing-information controls. A fixed 25% of processed input tokens is general prose from the existing licensed v0.3 corpus. Replay is additive: it removes no member of a task pair. Both arms use exactly the same plan and prose RNG. The batch verifier requires all twelve paired rows and six complete groups at every step. Actual task/prose tokens, answer supervision, pair count, repeated groups, and negative-scoring tokens are logged separately.

## Loss and hypothesis

For each task row, the ordinary next-token cross-entropy ignores all user, prompt and role-prefix labels (`-100`). It includes assistant answer and end-of-document labels. For each paired question, the negative answer is the **other** fact's correct answer: incorrect for this question, without changing the prompt.

Let `s(a|p)` be the mean log probability of the answer-sequence tokens, including the document terminator, under prompt `p`. Length normalization avoids automatically preferring a shorter answer. The v0.8 auxiliary loss is `lambda * mean(softplus(-(s(correct|p)-s(incorrect|p))))` with temperature 1. Candidate A has `lambda=0`; B has `lambda=0.5`. Both use `L_answer_CE + 0.25*L_prose`, and B adds the auxiliary term. Positive and negative scores are differentiable and use the **same prompt**. B performs an extra forward pass for twelve negative sequences per step, so the arms are matched for task/prose tokens and answer supervision, **not for compute**. Forced-choice ranking is evaluated separately from free generation.

## Frozen selection gates

The thresholds in `configs/v08_promotion.yaml` are fixed before training: checkpoint/dataset integrity, complete runs, 2 GiB process RAM cap, passing regressions, English and Indonesian prose-loss increases each at most +0.30, validation question-switch pair accuracy at least 30% with Wilson 95% lower bound at least 24%, answerable strong-distractor accuracy at least 65%, answerable validation accuracy at least 65%, ranking pair accuracy at least 65% and mean normalized log-probability margin at least +0.10, five percentage points above first/last-color heuristics, and at most 15% unknown predictions on answerable cases. The 30% pair target is well above v0.7's best 9%, but remains a research gate rather than a claim that 5M parameters can reach it. These authored-task heuristics are only local controls; a rule-based lexical extractor is also reported.

Integrity and prose retention are checked **before** any task ranking. At most one eligible candidate opens the sealed confirmation set. Confirmation repeats pair, answerable, distractor and ranking gates. If none is eligible, no model is promoted and confirmation stays sealed. Research registry state never updates Ultralocal AI.

The controller runs a five-step smoke for each arm and records a conservative runtime projection, RAM, checkpoint disk estimate and free disk **before** the full runs. Each individual run has a hard 600-second wall cap, below the user's 15-minute approval threshold. It refuses reused experiment IDs and does not schedule recurring jobs.

## Reproduction on this Windows installation

From `experiments/evolution`:

```powershell
$py = 'C:\Users\Administrator\Documents\Codex\2026-10-11\project-build-my-own-ultra-efficient\work\tinylm-venv314\Scripts\python.exe'
& $py -m pytest tests -q
& $py -m src.v08_run
```

Use a new versioned ID for a new run; the existing run directory is deliberately immutable. Exact model and dataset hashes, raw predictions, training curves, state transitions and decisions are saved under `experiments/<id>/`.
