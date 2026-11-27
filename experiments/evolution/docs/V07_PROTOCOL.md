# v0.7 question-aware grounding protocol

The unchanged v0.3 TinyLM-5M checkpoint is the parent of every arm. The v0.6 checkpoints are diagnostic references only. This experiment asks whether the student can answer two different questions about one context while retaining the v0.3 English and Indonesian prose distributions.

## Frozen evidence and leakage control

`v07_data.py` deterministically writes training, validation, six diagnostic test splits, and a sealed confirmation split from separate seeds. Each fact group produces two versions of one context and two target questions per version. The verifier checks exact labels, one-attribute fact changes, same-context question pairs, split separation by entity/object group, held-out names, held-out object/color combinations, held-out templates, unique prompts, and SHA-256 hashes. Validation and confirmation each have 200 question-switch pairs. Confirmation is generated and hashed before training, then the controller does not pass it to the model or teacher until after selection.

The generator uses project-authored English/Indonesian grammar with rule-derived labels. This is controlled synthetic language; success would establish a narrow binding skill, not open-domain understanding. Local Qwen may propose only canonical template variants with unchanged structured facts; arbitrary paraphrases are quarantined.

## Training and selection fixed before candidate runs

All arms use the same starting checkpoint, tokenizer, 240 optimizer steps, learning rate 0.0003, eight CPU threads, fresh AdamW state, 16 sampled rows per step, and identical full sampling plans. Every sampled question pair enters the plan together. The four equal-length curriculum stages raise the number of strong-distractor pairs from zero to three of six sampled pairs. Stage 1 samples no missing-information rows; subsequent stages use two of 16. This schedule is staged, not a separate shuffled-learning arm.

Arm A trains on tasks only. Arm B substitutes 4 of 16 examples with an equal number of general-prose input tokens (nominal 25%). Arm C substitutes 2 of 16 (nominal 12.5%). The actual task/prose token counts are logged. Because input lengths and loss masks differ, equal processed-token counts are **not** equal compute or equal supervised answer-token counts. A five-step smoke run precedes all arms. A measured runtime projection must remain below 15 minutes per arm; a hard 600-second wall cap and 2 GiB process-RSS cap apply.

The substitution currently takes a prefix of the shuffled 16-row plan. This can remove only one member of a sampled pair in B/C; `v07_pair_coverage.py` measures the realized within-batch partner coverage. This is a documented design limitation of the v0.7 comparison and should be changed in a separately versioned paired-mix experiment.

Numerical gates are frozen in `configs/v07_promotion.yaml`: English and Indonesian prose-loss increases each at most 0.30; validation question-pair correctness at least 60% with Wilson 95% lower bound at least 50%; strong-distractor accuracy at least 65%; answerable accuracy at least 70%; at least five percentage points above both first- and last-attribute heuristics; answerable unknown rate at most 15%. Valid checkpoints, unmodified frozen data, completed runs, bounded RAM, and passing regressions are mandatory. Retention is checked **before** any task ranking. At most one eligible arm opens confirmation, where the pair, distractor, and answerable gates are applied again. If none qualifies, confirmation stays sealed and no model is promoted.

These thresholds are research gates rather than claims that the architecture can meet them. The simple lexical extraction reference may be very strong on authored templates; it is reported but is not treated as a fair learned-model promotion floor. All exact, normalized, pair, language, heuristic, invalid, prose, raw-output and throughput evidence is saved in the versioned run directory.

`v07_exact_audit.py` separately computes literal answer accuracy after removing only the generated `<|endofdoc|>` terminator. This definition was fixed before candidate outputs were inspected. The core evaluator's raw-string `exact_correct` deliberately includes that terminator and therefore measures a stricter serialization match; the terminator-stripped audit is the meaningful literal answer metric. Neither value is used to change the predeclared normalized promotion gates.

## Reproduce on this Windows installation

From `experiments/evolution` in PowerShell, after reviewing the versioned ID and budgets:

```powershell
$py = 'C:\Users\Administrator\Documents\Codex\2026-10-11\project-build-my-own-ultra-efficient\work\tinylm-venv314\Scripts\python.exe'
& $py -m pytest tests -q
& $py -m src.v07_run
```

The controller rejects an already used run ID. It is a single foreground cycle, with no background scheduler. Research registry state does not alter the Ultralocal AI desktop default.
