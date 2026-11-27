# Corpus decision for the next scaling run

The completed v0.9 pilot uses the existing frozen v0.3 corpus: 426 distinct training articles, 826,806 packed tokens, 453,953 English and 372,853 Indonesian training tokens. Its tokenizer was trained only on those training articles. This is a valid controlled early scaling comparison, but the mainly encyclopedic writing does not meet the larger, more diverse foundation-corpus objective.

Local files inspected on 2026-10-15:

| Source | Local size | Role | License and limitation |
|---|---:|---|---|
| MIRACL 2019 Wikipedia English/Indonesian | 826,806 packed train tokens | Existing bilingual explanations | MIRACL metadata Apache-2.0; underlying Wikipedia prose carries attribution/share-alike terms. See v0.3 manifest and source URLs. |
| DailyDialog train/validation/test archives | 1,935,190 / 180,450 / 178,601 bytes compressed | Modern English dialogue | Original dataset card says CC BY-NC-SA 4.0 and research use. Keep any derivative research-only; do not silently use for a distributable commercial app. |
| Four local Project Gutenberg books | 174,311 / 272,338 / 237,232 / 25,952 bytes | Narrative variety | Check each title's copyright status in the relevant jurisdiction and preserve source attribution. Mostly older literary style; not a substitute for modern Indonesian. |

No new corpus was assembled for the controlled v0.9 pilot because that would require a new tokenizer and would change the comparison after the evaluation and initial configuration were frozen. A new corpus version should split by source document or conversation first, deduplicate and scan near duplicates, train one new tokenizer on **training only**, hash all splits, and run all three sizes again from random initialization. The corpus should add independently sourced modern Indonesian prose and dialogue with explicit reuse rights. Do not compare losses across old and new tokenizers as if they were on the same token scale.

Sources: [MIRACL corpus](https://huggingface.co/datasets/miracl/miracl-corpus), [DailyDialog card](https://huggingface.co/datasets/li2017dailydialog/daily_dialog), [Project Gutenberg license](https://www.gutenberg.org/policy/license.html).
