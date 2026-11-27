# Ultralocal Evolution v0.8 — v08-contrastive-20261015-a

## Decision

**REJECTED**. Validation selected no eligible candidate; confirmation was kept sealed. Research registry status does not deploy a desktop model.

## Frozen data, provenance and pair integrity

Row manifest SHA-256: `c1d4b3a1f5ecb63fea40ba91ccdc92e507acf8fde3bb69b01ecd45e4290a33ce`. Pair manifest SHA-256: `4d6ecf7d11eb79aa7182e375e066bbda9e794016181c7ea7cb71f74096e337f7`. The bilingual grammar is project-authored, labels come from structured facts, and general prose replay uses the existing licensed v0.3 corpus. No teacher-generated examples were used. Train seed 808; evaluation seed 1808.

| Split | Rows | Question pairs | Row SHA-256 | Pair SHA-256 |
|---|---:|---:|---|---|
| train | 1048 | 400 | `2b344b59460ba23fe1668eb8ee8d331d35989e7b035a83dfe4abb032def8f543` | `ec1f3fe52f60b740dadac0c3361c275b44054a096ae9b44fdfd676eae6058ea4` |
| validation | 519 | 200 | `321dade7d124c0e26fecc5416cac7c058bfe493fc5c1936d5725162f5c5ee229` | `5dd8c8e481e67d81d814495ef4950f153c837c09fe795acffe7f8623d5abb249` |
| test_id | 157 | 60 | `2b28086a544b63af4a5b8b9ac0de9e09938d2c8ee3476343c546a1c10ed04d6a` | `858a58dad4eb3f7a90836783cc05b4d218d99b14a3aeb0e746ebc762a3966f35` |
| test_combinations | 157 | 60 | `9f62d1450a4512ce94163fd6e0ddc2074970b968f1aa2d5811336fce9d1554f5` | `8c455456af458ec6454156234138c424f546554b884b7848ddf57bf6493a1b56` |
| test_names | 158 | 60 | `38ffd0ede9734d728d79ee641dbd27a5f4004394713a00c9924ff3dd5191269c` | `a0840d79ceb4c9891886e5454171231f302293f82f8b40475e59e3542d12051b` |
| test_templates | 157 | 60 | `df313f81944084a95a6d404587a34d0ebc707b1f481801086ffa318372a64ed4` | `9543cb635f5321c82abc16d3f7b038d74454f242f94cac553df240a1c403959a` |
| test_distractors | 158 | 60 | `b72af33e70d690fbbe7b7282eef532b051812dc607d5858fe96f1759fff2d47d` | `e599c40efc6570369eb13d6764dd3efa4d6e20d13f471ec780e84829b6d57355` |
| confirmation | 520 | 200 | `169b30c96a540427536ceadc0b8da08d0596095dc0e1e76f177645b818cf1761` | `ccc44a805e283f2bed05488c694a4518f1535f11bcb6ae05b5130bc500c18ba8` |

Training rows: {'en': 524, 'id': 524}. Each 16-row optimizer batch contained six complete pairs (three per language) and four single-fact/missing-information controls. Prose replay was additive, so no pair member was removed. Verification checked label derivation, distinct answers, exact and fact-group split separation, held-out names/combinations/templates, frozen hashes, tokenizer and context bounds.

## Objective and predeclared gates

Candidate A used masked assistant-answer CE and 25% bilingual prose replay. Candidate B used exactly the same task rows, ordering, optimizer initialization and prose schedule, plus a 0.5-weight softplus ranking loss on the mean answer-token log-probability margin. The negative answer is the other fact's answer under the same prompt. The terminator is scored consistently. Candidate B performs an extra negative-answer forward pass; token matching is not compute matching.

Predeclared validation gates: valid unmodified data/checkpoints, completed training, regressions passing, peak process RSS ≤2 GiB, English and Indonesian prose loss increases each ≤0.30, both-question free-generation correctness ≥30% with Wilson lower bound ≥24%, answerable strong distractors ≥65%, answerable validation ≥65%, both-question ranking ≥65%, mean ranking margin ≥+0.10, ≥5 points above first/last color heuristics, and answerable unknown predictions ≤15%. See `configs/v08_promotion.yaml`.

## Pilot and training measurements

Five-step pilot durations: A 3.73 s; B 4.53 s. Conservative per-arm projections: A 357.6 s; B 434.5 s, with a 600 s hard cap. The model has 5,322,240 parameters and uses CPU FP32 with eight threads.

| Arm | Steps | Task tokens | Prose tokens | Negative scoring tokens | Answer labels | Complete pairs | Time | Peak RSS MiB | Checkpoint MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 240 | 184,978 | 61,660 | 0 | 12,309 | 1,440 (100%) | 81.2 s | 839 | 61.0 |
| B | 240 | 184,978 | 61,660 | 145,553 | 12,309 | 1,440 (100%) | 122.0 s | 930 | 61.0 |

Measured input-token language audit, identical for both arms: task English 92,518, Indonesian 92,460; prose English 35,292, Indonesian 26,354, ambiguous 14. Prose language is classified by exact 16-token prefix; this cannot establish the language of every token in a mixed or cross-document window. Supervised answer tokens were English 5,369, Indonesian 6,940.

Final training and held-out answer loss: A train 0.350, validation 0.400; B train 0.369, validation 0.435.

Full training and held-out answer-loss curves are in each arm's `train.jsonl` and `summary.json`. Negative scoring tokens represent extra model work and are excluded from the matched task/prose processed-token budget. Arm A sampled 382 unique pair groups and repeated group selections 1058 times; Arm B sampled 382 unique pair groups and repeated group selections 1058 times. These repetitions are optimizer exposures, not additional unique training facts.

## Independent validation and generalization

| Model | Individual validation | Both questions | Fact swaps | Answerable validation | Strong distractor answerable | Ranking pairs | Mean ranking margin |
|---|---:|---:|---:|---:|---:|---:|---:|
| v0.3 | 0/519 (0.0%) | 0/200 (0.0%) | 0/100 (0.0%) | 0/419 (0.0%) | not measured on test split | 5/200 (2.5%) | -0.006 |
| A | 303/519 (58.4%) | 20/200 (10.0%) | 30/100 (30.0%) | 203/419 (48.4%) | 51/128 (39.8%) | 29/200 (14.5%) | +0.049 |
| B | 309/519 (59.5%) | 31/200 (15.5%) | 35/100 (35.0%) | 209/419 (49.9%) | 47/128 (36.7%) | 45/200 (22.5%) | +0.077 |

Forced-choice ranking is distinct from free generation: a positive ranking margin does not by itself mean the model can produce the answer. The ranking files retain both raw margins and the wrong answer used for each prompt.

| Model | EN pairs both correct | ID pairs both correct | EN rank pairs | ID rank pairs |
|---|---:|---:|---:|---:|
| v0.3 | 0/100 | 0/100 | 3/100 | 2/100 |
| A | 14/100 | 6/100 | 17/100 | 12/100 |
| B | 15/100 | 16/100 | 20/100 | 25/100 |

Exact answer after removing only the generated `<|endofdoc|>` terminator (post-training descriptive audit, not used for selection): v0.3 EN 0/260, ID 0/259; A EN 164/260, ID 139/259; B EN 161/260, ID 148/259.

| Frozen diagnostic split | A free generation | B free generation | A pair ranking | B pair ranking |
|---|---:|---:|---:|---:|
| test_id | 95/157 (60.5%) | 98/157 (62.4%) | 4/60 | 13/60 |
| test_combinations | 83/157 (52.9%) | 72/157 (45.9%) | 2/60 | 3/60 |
| test_names | 98/158 (62.0%) | 97/158 (61.4%) | 5/60 | 10/60 |
| test_templates | 87/157 (55.4%) | 87/157 (55.4%) | 3/60 | 12/60 |
| test_distractors | 81/158 (51.3%) | 77/158 (48.7%) | 2/60 | 8/60 |

Validation heuristic controls (individual answers): always_unknown 100/519, most_common 72/519, first_attribute 205/519, last_attribute 186/519, lexical_extraction 419/519. The lexical extractor uses the authored grammar and is a strong task-specific control; first/last-color and unknown are trivial shortcuts.

Question-pair Wilson 95% intervals: A 0.066–0.149, B 0.111–0.212.

## Bilingual prose retention and selection

| Model | English loss / perplexity | Indonesian loss / perplexity | English Δ | Indonesian Δ |
|---|---:|---:|---:|---:|
| v0.3 | 6.349 / 572 | 6.616 / 747 | +0.000 | +0.000 |
| A | 6.505 / 668 | 6.822 / 918 | +0.156 | +0.206 |
| B | 6.512 / 673 | 6.825 / 921 | +0.163 | +0.209 |

Arm A: ineligible; first failed gate `question_pairs`; all failed gates: question_pairs, question_pairs_wilson, strong_distractors, answerable, ranking_pairs, ranking_margin. Median short-answer inference: 164.2 tokens/s. Checkpoint SHA-256: `a8967f76e2a2cf462a3a3b63e5e02a5d3247275ddffcae0683e8d8aceaa7daea`.

Arm B: ineligible; first failed gate `question_pairs`; all failed gates: question_pairs, question_pairs_wilson, strong_distractors, answerable, ranking_pairs, ranking_margin. Median short-answer inference: 163.8 tokens/s. Checkpoint SHA-256: `439509c67ec837c8903ad55a64ec85f112a05a046cc3396937f428dbe240e928`.

No candidate met validation eligibility; the sealed confirmation questions and answers were not used for model evaluation.

## Raw outputs, tests and limitations

Arm A, shared context: "<|user|>Context: Eka carries a black bag. Fajar carries a green book. Iwan carries a red box.\nQuestion: What color is Iwan's box?\nAnswer:<|assistant|>" → expected 'red', raw 'red<|endofdoc|>'; second question "<|user|>Context: Eka carries a black bag. Fajar carries a green book. Iwan carries a red box.\nQuestion: What color is Fajar's book?\nAnswer:<|assistant|>" → expected 'green', raw 'black<|endofdoc|>'.

Arm B, shared context: "<|user|>Context: Eka carries a black bag. Fajar carries a green book. Iwan carries a red box.\nQuestion: What color is Iwan's box?\nAnswer:<|assistant|>" → expected 'red', raw 'red<|endofdoc|>'; second question "<|user|>Context: Eka carries a black bag. Fajar carries a green book. Iwan carries a red box.\nQuestion: What color is Fajar's book?\nAnswer:<|assistant|>" → expected 'green', raw 'black<|endofdoc|>'.

Raw prose continuations, v0.3: 'The small dog walked' → ' the first to the first the first the the first the the first the the the first the first the the the first the'; 'Pada pagi hari' → ', dan "S-S-S.\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n'
Raw prose continuations, A: 'The small dog walked' → ', the the the the the the the the the the the the the the the the the the the the the the the'; 'Pada pagi hari' → ', dan "\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n'
Raw prose continuations, B: 'The small dog walked' → ', the the the the the the the the the the the the the the the the the the the the the the the'; 'Pada pagi hari' → ', dan "\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n'

Regression suites: evolution exit 0, tinylm exit 0, desktop exit 0. The original checkpoint hash and frozen dataset hashes were verified before registry updates. Earlier v0.3–v0.7 artifacts and the desktop default were not changed.

This is a controlled authored-template task. Strong forced-choice ranking could coexist with weak generation. Some apparent gains may be template or color-position shortcuts; held-out templates, combinations and lexical baselines bound that interpretation. One run per arm cannot determine the variance across optimization seeds. The +0.30 prose gates remain mandatory even if contrastive ranking improves.

## Reproduction and next experiment

From `experiments/evolution`:

```powershell
$py = 'C:\Users\Administrator\Documents\Codex\2026-10-11\project-build-my-own-ultra-efficient\work\tinylm-venv314\Scripts\python.exe'
& $py -m pytest tests -q
& $py -m src.v08_run
```

The frozen configuration and gates are in `configs/v08_experiment.yaml` and `configs/v08_promotion.yaml`; rerunning requires a new versioned ID because the controller refuses to overwrite this run. The model still misses most changed-question pairs despite ranking gains, and B regressed relative to A on held-out object/attribute combinations and strong distractors. A useful next study would vary the *structure* of target questions and distractors in a newly frozen split, then repeat the controlled A/B comparison across multiple seeds with the same prose-retention gates. More copies of these templates alone would be weak evidence of transferable question understanding.
