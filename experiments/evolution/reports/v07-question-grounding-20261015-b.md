# Ultralocal Evolution v0.7 — v07-question-grounding-20261015-b

## Decision

**REJECTED.** Selection: none eligible. Sealed confirmation: never opened. Research registry status does not change the desktop model.

## Frozen data and predeclared gates

The dataset manifest SHA-256 is `9d5ffd534ce937e982d936df44856ae9b7e01d3ecf7f22fe8a438bf0c526884d`. Training and evaluation seeds, generated rows, pair counts and per-split SHA-256 hashes:

| Split | Rows | Question pairs | Fact-swap pairs | SHA-256 |
|---|---:|---:|---:|---|
| train | 1044 | 400 | 200 | `a981d11415e7d37da2c1ae604ac63ee09f9fba806859397607200a4baf58b5b0` |
| validation | 523 | 200 | 100 | `49deb37319c45754b9cd4069b451b9c891fa476171f3282ae8a74be2f295a504` |
| test_id | 156 | 60 | 30 | `3dd0bd1917eae5ab0a4f132b467930137ef51c744a7f058907bab293e8622af6` |
| test_combinations | 158 | 60 | 30 | `3cbdc4f16360fb7d99aaa2543e014d8f8db4e1b246696da1714723da30b7224d` |
| test_names | 158 | 60 | 30 | `9093a2a786e3e21cee9661f4d97fa1e67ecd5047dc078fd64e0c9506be0104a6` |
| test_templates | 156 | 60 | 30 | `b3f209ba75db0630c21ef9783998be9a0aca09c7a072354f08d1e33ec892d61a` |
| test_distractors | 157 | 60 | 30 | `4c4a456985e4667c4dff7f92c03f948f04c38fedd2934c3aacb11bda574606f2` |
| confirmation | 515 | 200 | 100 | `ae3dae4882e61bca8842e73f8544cc98069fa6293dfdfb885a03802d114f1e23` |

The authored bilingual templates and rule-derived labels are synthetic. Exact prompts and multi-fact entity/object groups do not cross splits. The teacher saw only training rows. Held-out names, templates and object/color combinations were verified before training. Success on these templates would be narrow controlled grounding, not broad comprehension.

Teacher requests: 2; accepted: 0; rejected/quarantined: 2. Raw requests and reasons are saved separately.

An earlier setup attempt (`v07-question-grounding-20261015-a`) stopped before training because the teacher sampler selected two English rows and then could not find an Indonesian row in that short list. The sampler was corrected and this separate `-b` run was started. The failed attempt's frozen baseline evidence remains in its own directory.

Selection gates were frozen before training: prose-loss increase ≤0.30 in each language, validation question-pair accuracy ≥60% with Wilson lower bound ≥50%, strong distractors ≥65%, answerable accuracy ≥70%, ≥5 percentage points above first and last color heuristics, and answerable unknown rate ≤15%. Integrity, RAM, completed training and regression tests are mandatory. Retention is checked before task ranking. Details are in `configs/v07_promotion.yaml` and `docs/V07_PROTOCOL.md`.

## Diagnostic before new training

| Checkpoint | Validation | Same-context question pairs | Strong distractors | English loss | Indonesian loss |
|---|---:|---:|---:|---:|---:|
| v0.3 foundation | 0/523 (0.0%) | 0/200 (0.0%) | 0/125 (0.0%) | 6.349 | 6.616 |
| v0.6 A rejected | 295/523 (56.4%) | 9/200 (4.5%) | 58/125 (46.4%) | 9.022 | 9.095 |
| v0.6 B rejected | 284/523 (54.3%) | 9/200 (4.5%) | 56/125 (44.8%) | 6.511 | 6.851 |

The v0.6 A checkpoint changed its normalized answer on only 25/200 question-switch pairs, while first/last-attribute heuristics obtained 209/523 and 191/523 individual answers. The new split therefore supports a question-target failure. Raw output, first-answer-token probability, entropy and prompt-token counts are in `v06_a_validation.json`. The mask test confirms prompt labels are ignored and answer labels retained; these observations alone do not prove which internal attention pattern caused the error.

## Bounded training and performance

The five-step smoke lasted 3.44 s; its conservative per-arm projection was 330.5 s against a 600 s hard cap. The three arms used the same original v0.3 checkpoint, tokenizer, seed, ordered sampled rows, fresh AdamW state and 240-step schedule. The curriculum moved from ordinary two-fact questions to stronger distractors while retaining single-fact and missing-information controls.

The pretraining budget file recorded a 682 MiB smoke peak, a 2 GiB hard RSS cap, 61 MiB estimated checkpoint storage per arm, and approximately 52.6 GiB free disk. Its conservative total training projection was 992 seconds for all three arms combined; **the per-arm** approval threshold was the governing limit.

The preserved TinyLM-5M architecture has **5,322,240 parameters** (4 decoder layers, 256-dimensional embeddings, 4 attention heads, 8,192-token vocabulary, 256-token context). Training used CPU FP32 and eight threads. No Qwen weights, pretrained embeddings, or new tokenizer were loaded into the student.

| Arm | Task tokens | Prose tokens | Total tokens | Time | Tokens/s | Peak RSS MiB | Checkpoint MiB | EN loss | ID loss |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| a | 184,318 | 0 | 184,318 | 61.1 s | 3017 | 818 | 61.0 | 8.850 | 8.566 |
| b | 137,982 | 46,336 | 184,318 | 68.8 s | 2679 | 770 | 61.0 | 6.524 | 6.845 |
| c | 161,035 | 23,283 | 184,318 | 65.9 s | 2798 | 784 | 61.0 | 6.574 | 6.889 |

Processed input tokens are matched; the arms differ in model-pass shapes and number of supervised answer tokens, so this is token-matched rather than compute-matched.

A post-run [pair-coverage audit](../experiments/v07-question-grounding-20261015-b/pair_coverage_audit.json) found that the mixed arms' replacement of the last sampled rows sometimes removed just one member of a question pair. Within-batch partner coverage was 2,880/2,880 task pair rows for A, 1,554/2,146 (72.4%) for B, and 2,166/2,514 (86.2%) for C. This **confounds the prose-ratio comparison**: lower pair accuracy in B/C cannot be attributed to prose replay alone. The actual run is preserved as executed. A future paired-mix sampler should replace complete pairs and rebalance singles/missing rows without changing total tokens.

| Arm | Validation answer loss, step 1 | Step 120 | Step 240 | Median generation tokens/s | Model load time |
|---|---:|---:|---:|---:|---:|
| a | 7.814 | 0.600 | 0.361 | 219.0 | 0.138 s |
| b | 7.822 | 0.759 | 0.480 | 214.5 | 0.146 s |
| c | 7.819 | 0.708 | 0.458 | 218.0 | 0.144 s |

Inference rates are medians over short greedy answer generations in this run, not a controlled comparison to the Qwen desktop backend. Checkpoint SHA-256 values and full learning curves are in each arm's `summary.json` and `train.jsonl`.

## Held-out evaluation

| Model | Validation | Question pairs | Fact-swap pairs | Strong distractors | Answerable | EN / ID validation |
|---|---:|---:|---:|---:|---:|---|
| a | 315/523 (60.2%) | 18/200 (9.0%) | 30/100 (30.0%) | 86/157 (54.8%) | 215/423 (50.8%) | 165/273 (60.4%) / 150/250 (60.0%) |
| b | 288/523 (55.1%) | 11/200 (5.5%) | 22/100 (22.0%) | 84/157 (53.5%) | 188/423 (44.4%) | 158/273 (57.9%) / 130/250 (52.0%) |
| c | 282/523 (53.9%) | 9/200 (4.5%) | 18/100 (18.0%) | 84/157 (53.5%) | 182/423 (43.0%) | 147/273 (53.8%) / 135/250 (54.0%) |

The JSON files preserve every raw generation, token IDs, uncertainty interval, split score, error count, and first/last/unknown/most-common/lexical heuristic score. The lexical reference uses authored grammar and may exceed the student; it is a diagnostic control.

| Held-out category | A | B | C |
|---|---:|---:|---:|
| test_id | 86/156 (55.1%) | 77/156 (49.4%) | 83/156 (53.2%) |
| test_combinations | 94/158 (59.5%) | 73/158 (46.2%) | 76/158 (48.1%) |
| test_names | 89/158 (56.3%) | 76/158 (48.1%) | 75/158 (47.5%) |
| test_templates | 83/156 (53.2%) | 70/156 (44.9%) | 77/156 (49.4%) |
| test_distractors | 86/157 (54.8%) | 84/157 (53.5%) | 84/157 (53.5%) |
| test_distractors_answerable | 56/127 (44.1%) | 54/127 (42.5%) | 54/127 (42.5%) |
| test_distractors_missing | 30/30 (100.0%) | 30/30 (100.0%) | 30/30 (100.0%) |

| Validation reference | Correct / 523 |
|---|---:|
| always_unknown | 100/523 |
| most_common | 73/523 |
| first_attribute | 209/523 |
| last_attribute | 191/523 |
| lexical_extraction | 423/523 |

Question-switch pair Wilson 95% intervals: A 0.058–0.138, B 0.031–0.096, C 0.024–0.083. These intervals describe sampling uncertainty within the authored template population, not general-world language ability.

| Model | English pairs correct / changed | Indonesian pairs correct / changed |
|---|---:|---:|
| v0.6 A | 4/100 / 9/100 | 5/100 / 16/100 |
| v0.6 B | 5/100 / 19/100 | 4/100 / 14/100 |
| v0.7 A | 7/100 / 19/100 | 11/100 / 27/100 |
| v0.7 B | 9/100 / 23/100 | 2/100 / 23/100 |
| v0.7 C | 5/100 / 25/100 | 4/100 / 16/100 |

These are 100 pairs per language on the frozen validation split. [The pair audit](../experiments/v07-question-grounding-20261015-b/language_pair_audit.json) includes Wilson intervals. An answer change alone does not count as a correct pair.


Terminator-stripped literal answer counts on validation: A 315/523, B 288/523, C 282/523. The core evaluator's raw-string exact field includes the generated end-of-document token; the separate literal audit removes only that token.

## Retention-first selection

- Arm a: ineligible; first failed gate: english_retention; English/Indonesian prose deltas: +2.501 / +1.950; all failures: english_retention, indonesian_retention, question_pairs, question_pair_lower_bound, strong_distractors, answerable.
- Arm b: ineligible; first failed gate: question_pairs; English/Indonesian prose deltas: +0.175 / +0.229; all failures: question_pairs, question_pair_lower_bound, strong_distractors, answerable.
- Arm c: ineligible; first failed gate: question_pairs; English/Indonesian prose deltas: +0.225 / +0.273; all failures: question_pairs, question_pair_lower_bound, strong_distractors, answerable.

No candidate passed validation eligibility; the sealed confirmation set was not evaluated.

## Raw examples and reproducibility

Arm a, same context: `<|user|>Context: A red box belongs to Ari. A green shoe belongs to Hana. A black box belongs to Bima.
Question: What color is Ari's box?
Answer:<|assistant|>` → expected `red`, raw `black<|endofdoc|>`; alternate question `<|user|>Context: A red box belongs to Ari. A green shoe belongs to Hana. A black box belongs to Bima.
Question: What color is Hana's shoe?
Answer:<|assistant|>` → expected `green`, raw `black<|endofdoc|>`.

Arm b, same context: `<|user|>Context: A red box belongs to Ari. A green shoe belongs to Hana. A black box belongs to Bima.
Question: What color is Ari's box?
Answer:<|assistant|>` → expected `red`, raw `black<|endofdoc|>`; alternate question `<|user|>Context: A red box belongs to Ari. A green shoe belongs to Hana. A black box belongs to Bima.
Question: What color is Hana's shoe?
Answer:<|assistant|>` → expected `green`, raw `black<|endofdoc|>`.

Arm c, same context: `<|user|>Context: A red box belongs to Ari. A green shoe belongs to Hana. A black box belongs to Bima.
Question: What color is Ari's box?
Answer:<|assistant|>` → expected `red`, raw `black<|endofdoc|>`; alternate question `<|user|>Context: A red box belongs to Ari. A green shoe belongs to Hana. A black box belongs to Bima.
Question: What color is Hana's shoe?
Answer:<|assistant|>` → expected `green`, raw `black<|endofdoc|>`.

Regression tests: evolution exit 0, tinylm exit 0, desktop exit 0.

The unchanged v0.3 foundation, v0.6 checkpoints, frozen older evaluations and desktop default remain intact. Each new checkpoint is stored under this run and registered separately.

The source v0.3 checkpoint still hashes to `52e044a21bb89236c2e4e6d75549b5beb65b0669e06be4a01b87a25d8c6f2bd5`. Candidate checkpoint SHA-256 values: A `7ecd35ce0e8138b230f04c3c152ebc443f671fafbb1ca384d630d6c53e1f916e`, B `1b9bee57a87bc6ba7198162b646a930194ce2775e142b078e019c06df5bf185a`, C `b1c37451dbe4b4e93ce984b1edcf366ce2184b448f13b0c57edd35b3dff4ea8a`. All three are marked `rejected` in the research registry.

From `experiments/evolution` in PowerShell:

```powershell
$py = 'C:\Users\Administrator\Documents\Codex\2026-10-11\project-build-my-own-ultra-efficient\work\tinylm-venv314\Scripts\python.exe'
& $py -m pytest tests -q
& $py -m src.v07_run
```

The controller refuses to rerun an existing ID. A reproduction must use a new versioned ID. Teacher sampling can vary even with fixed seed; requests and hashes are recorded. The training corpus uses authored templates rather than natural text, so held-out template transfer remains limited.

## Recommended v0.8 experiment

Fix the mixed-arm sampler so it substitutes **whole question pairs**, then rerun a smaller paired-mix comparison from v0.3 under the same frozen validation method and a new sealed confirmation set. Use an explicit auxiliary contrastive objective that rewards the correct answer for each question and penalizes giving the same answer to both, while replaying bilingual prose at a fixed, logged ratio. Predeclare a paired-question target and prose-retention gate before training. Keep the training budget bounded and compare against a simple lexical extractor: it scores 423/523 here, showing that these authored examples are easy for a rule that actually binds person, object, and color. If a 5M decoder still cannot approach that control on genuinely unseen structures, test capacity or tokenizer limitations before adding more template repetitions.
