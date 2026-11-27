# Verified Milestone 1 measurements

Measured on the Ryzen 7 6800H, Windows 11, CPU-only PyTorch 2.13.0, Python 3.14.2, eight PyTorch threads. These are short runs on one laptop, not general hardware claims. The process working set includes Python and PyTorch. Data and run evidence are in the ignored `data/processed/` and `results/runs/` directories.

| Measurement | TinyLM-1M synthetic overfit | TinyLM-1M Alice smoke | TinyLM-5M synthetic probe |
|---|---:|---:|---:|
| Parameters | 937,472 | 937,472 | 5,322,240 |
| Steps | 61 | 60 | 8 |
| Training tokens | 31,232 | 30,720 | 16,384 |
| Initial fixed-batch loss | 8.3698 | 8.3429 | 9.0829 |
| Final fixed-batch loss | 0.4676 | 6.0366 | 7.9282 |
| Last training loss | 0.4903 | 6.0437 | 8.1635 |
| Last periodic validation loss | 7.5126 | 6.2331 | 8.0623 |
| Training throughput, including periodic evaluation | 15,914 tok/s | 18,251 tok/s | 4,824 tok/s |
| Peak process working set | 388,743,168 B (370.7 MiB) | 387,112,960 B (369.2 MiB) | 560,062,464 B (534.1 MiB) |
| Checkpoint size | 11,298,115 B (10.78 MiB) | 11,298,115 B (10.78 MiB) | 63,943,747 B (60.98 MiB) |

The synthetic overfit was intentionally trained on one fixed 128-token window. A reload check measured 128/128 **teacher-forced next-token predictions** correct on that exact window. Its validation loss is high because it did not learn the other synthetic documents. This is a pipeline correctness test, not language-model quality.

The separate **30-step TinyLM-1M CPU benchmark** used ordinary random-window sampling on synthetic data. Its mean/median step times were **0.02540/0.02484 s**, and end-to-end training throughput was **18,104 tokens/s**. Peak process working set was **388,255,744 B**, checkpoint size **11,298,115 B**, model initialization **0.01347 s**, checkpoint load **0.03545 s**, and median of three 32-token greedy decodes **1,051.1 tokens/s**. This is the requested 20–50-step benchmark, separate from the overfitting exercise.

The Alice corpus was a bounded 174,311-byte download: 10 training chapters (32,564 tokens), one validation chapter (4,096 tokens), and one test chapter (3,241 tokens). The trained byte BPE vocabulary is 4,096. Full-split evaluation of its step-60 checkpoint measured:

| Split | Cross-entropy | Perplexity | Evaluated target tokens |
|---|---:|---:|---:|
| Train | 5.8095 | 333.44 | 32,512 |
| Validation | 6.1209 | 455.29 | 3,968 |
| Test | 6.2503 | 518.17 | 3,200 |

For the Alice smoke run, mean training-step time was 0.02596 s and median was 0.02563 s for 512 tokens per step; model initialization took 0.01334 s and checkpoint load took 0.03974 s. Three local greedy 32-token decodes had a median of **937.3 tokens/s**. This tiny-model, short-context measurement does not predict speed or quality of the existing Qwen app. The saved frozen samples are exact, including repeated newlines and Unicode replacement characters. English-only, 60-step training gives no evidence of Indonesian ability.

## Runtime estimates, not measurements

At the observed end-to-end throughput, **10 million optimizer tokens** would take about **9.1 minutes for 1M** and **34.5 minutes for 5M**; **100 million** would take about **1.52 hours** and **5.76 hours**, respectively. These are arithmetic projections from very short runs, exclude preparation and interruptions, and assume enough diverse licensed data, unchanged settings, and stable thermals. The 5M estimate is especially uncertain because its probe ran only eight steps and used a different context/batch. No long training was started. Repeating the 32k-token Alice set many times would not substitute for 10 million unique training tokens.

Test command: `& $tinyPy -m unittest discover -s tests -v` - **9 tests passed** after adding a check that evaluation preserves the model's training/evaluation mode. Synthetic overfit, Alice smoke, and 5M probe summaries/logs/checkpoints are stored under `results/runs/`. No test failures remain in the final run.

## Fresh verification on 2026-10-12

The original results above were preserved. Independent, versioned reruns used the same configs and prepared data. All three completed successfully. Values below are measured; small throughput differences from earlier runs are expected on a thermally variable laptop.

| Measurement | Synthetic overfit audit | 30-step synthetic benchmark audit | 60-step Alice smoke audit |
|---|---:|---:|---:|
| Initial fixed-window loss | 8.3698 | 8.3698 | 8.3429 |
| Final fixed-window loss | 0.4676 | 5.2825 | 6.0366 |
| Last training loss | 0.4903 | 6.0591 | 6.0437 |
| Last periodic validation loss | 7.5126 | 6.4709 | 6.2331 |
| End-to-end training tokens/s | 13,098 | 13,743 | 14,134 |
| Peak process working set | 388,411,392 B | 388,460,544 B | 388,415,488 B |
| Final checkpoint size | 11,298,115 B | 11,298,115 B | 11,298,115 B |

The overfit checkpoint reloaded and achieved 128/128 teacher-forced next-token matches on the same fixed training window. This confirms memorization, not generalization. A separate CLI generation call also produced a 16-token continuation.

The synthetic benchmark rerun had mean/median step times of 0.03307/0.03301 s and median 32-token greedy generation of 843.4 tokens/s. The Alice rerun had mean/median step times of 0.03317/0.03377 s and median 32-token greedy generation of 824.2 tokens/s. The Alice full-split losses were 5.8095 train, 6.1209 validation, and 6.2503 test; the corresponding perplexities were 333.44, 455.29, and 518.17. Its exact frozen generations are in `results/runs/alice-smoke-audit-20261012/evaluation.json`.

At the fresh 1M benchmark's 13,743 tokens/s, 10 million optimizer tokens project to about 12.1 minutes and 100 million to about 2.0 hours. At the earlier eight-step 5M probe's 4,824 tokens/s, those budgets project to about 34.5 minutes and 5.8 hours. These are estimates, not long-run measurements, and exclude dataset preparation and possible thermal slowdown.
