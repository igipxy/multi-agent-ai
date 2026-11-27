# Experiment ledger

This ledger reconstructs history from files in this non-Git checkout. “Promoted” means research-registry promotion only; none of the research candidates below changed the desktop default.

| Version | Purpose and evidence | Outcome |
| --- | --- | --- |
| v0.1 | Original CPU TinyLM implementation: decoder-only Transformer, byte-level BPE, packing, checkpoint/resume, synthetic and Alice smoke work | Mechanism validated; 1M single-book 60-step checkpoint is a raw continuation experiment, not an assistant |
| v0.2 | Bounded language pilot using books/dialogue probes and frozen 104-question evaluation | Insufficient coherence and contextual ability; no desktop promotion |
| v0.3 | Bilingual MIRACL/Wikipedia foundation, 8,192-token BPE, 5M model | Baseline checkpoint `step_000403.pt` preserved; training evidence, not a capable assistant |
| v0.4 | Controlled bilingual contextual QA; pretrained vs random 5M | Format/unknown-prior learning and catastrophic prose forgetting; strict color grounding failed; both research candidates rejected |
| v0.5 | One bounded local Qwen3.5 teacher / TinyLM student cycle | Rejected: weak contextual retrieval, below heuristic, failed attribute and EN/ID prose gates |
| v0.6 | Grounded counterfactual pairs; task-only vs task+prose | Neither promoted: task arm grounded better but forgot prose; mixed arm retained prose but grounded less |
| v0.7 | Question-grounding variants with retention-first selection | All A/B/C rejected; no confirmation opened; task or retention gates failed |
| v0.8 | Contrastive/ranking experiment | Both A/B rejected; free-generation question, distractor, answerable, and ranking gates failed |
| v0.9 | 5M/20M/50M controlled scaling on fixed data | 5M remained control. 20M/50M did not improve both language losses and were slower; `new_model_recommended=false`; confirmation closed |
| v0.10 | New bilingual foundation/corpus architecture and bounded smoke checkpoints | Historical short probes only; no eligible selection or desktop deployment |
| v0.10b | Corpus expansion/recovery, book-level holdouts, reproducible tokenizer, frozen EN/ID selection and confirmation, short CPU readiness probes | Engineering complete; only 1,806,824 unique training tokens; 5M target open; no long training/checkpoint/promotion/desktop change |
| proposed v0.10c | Licensed Indonesian narrative and everyday-language expansion, source rights and quality audit | Next recommended task; not started |

## Key checkpoint ledger

| Identity | Path | SHA-256 | Status |
| --- | --- | --- | --- |
| Desktop TinyLM-1M | `experiments/tinylm/results/runs/alice-smoke-audit-20261012/step_000060.pt` | `82e906dc73402af11c4a281563945f9cff6f5e80c2bd56770b47797eb72c1c0b` | experimental desktop option only |
| v0.3 5M foundation | `experiments/tinylm/results/runs/v03-miracl-5m-20261012/step_000403.pt` | `52e044a21bb89236c2e4e6d75549b5beb65b0669e06be4a01b87a25d8c6f2bd5` | baseline in research registry |
| v0.9 5M | `experiments/evolution/scaling_v09/checkpoints/v09-scaling-20261015-a-5m/step_000195.pt` | `9f7972c7ae27a223461f4f8746e264653ff0575a037990498b4ea872a268752b` | historical diagnostic |
| v0.9 balanced 5M | `experiments/evolution/scaling_v09/checkpoints/v09-scaling-20261015-a-balanced-5m/step_000195.pt` | `ab44c213e522c7d7da0d23cb153fd71a6ec218642fd0ee3657d082f11af256cc` | scaling control |
| v0.9 balanced 20M | `experiments/evolution/scaling_v09/checkpoints/v09-scaling-20261015-a-balanced-20m/step_000195.pt` | `814c4a0cd6d2351523d9957814a08384fe82638bce76288a117dede3d6dd1e0d` | not selected |
| v0.9 balanced 50M | `experiments/evolution/scaling_v09/checkpoints/v09-scaling-20261015-a-balanced-50m/step_000195.pt` | `f1c9e6fa4ea02ab679d2ac5f4e18ed8689d6f83a3a763b8226b139af5dd5ec27` | not selected |

`PROJECT_MANIFEST.json` inventories all checkpoint files, not only this short list.

## Promotion rejection ledger

- v0.5: failed `validation_above_heuristic`, `final_attribute_accuracy`, `prose_en`, and `prose_id`.
- v0.6: chosen task arm passed grounding gates but failed both language prose-retention gates; mixed arm was not the selected grounding winner.
- v0.7: arm A failed retention and grounding gates; B/C retained prose but failed question-pair, distractor, and answerable gates. Confirmation remained closed.
- v0.8: both arms retained prose but failed free-generation question pairs, Wilson lower bound, distractors, answerable accuracy, ranking pairs, and ranking margin. Confirmation remained closed.
- v0.9: 20M and 50M failed the predeclared practical/model-quality eligibility checks. 5M remained the control; no new model was recommended.
- v0.10/v0.10b: short probes are feasibility evidence only. No selection was eligible because the corpus target and diversity requirements were not met.

## v0.10b measured baseline

| Model | Parameters | Training tok/s | Peak RSS | 8-token decode tok/s |
| --- | ---: | ---: | ---: | ---: |
| 5M | 5,322,240 | 4,538 | 561,516,544 B | 165.5 |
| 20M | 20,989,440 | 1,331 | 819,040,256 B | 67.9 |
| 50M | 48,459,776 | 818 | 1,363,578,880 B | 29.3 |

Only three warmed optimizer steps per model were timed. These numbers cannot establish learning quality or a winning architecture.

## v0.10c approval gates

Before any training proposal:

1. Reach a documented corpus target or explicitly revise it with user approval.
2. Add meaningful Indonesian narrative and everyday/conversational language rather than more encyclopedia-only text.
3. Record source URL/version, acquisition bounds, file hashes, attribution, license/terms, jurisdiction caveats, human-authorship uncertainty, and redistribution notes.
4. Audit encoding, extraction damage, language, exact/near duplicates, boilerplate, and unsafe split leakage.
5. Group all chunks from one article/book/conversation into one split.
6. Train a tokenizer only on the final training partition and verify deterministic hash reproduction.
7. Keep existing confirmation tracks sealed; decide whether a new corpus version requires a newly frozen, separately sealed protocol before training.
8. Present time/RAM/disk estimates and request permission for any long run or large download.
