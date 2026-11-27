# Ultralocal Evolution v0.10e — contemporary Indonesian books and work-level evaluation

**Date:** 2026-10-20  
**Status:** bounded acquisition, rights review, corpus integration, and CPU compatibility verified. **No model training, checkpoint promotion, or desktop change.**

## Decision

The approved Let's Read slice produced a valid but small contemporary Indonesian addition. The **final research corpus** is `datasets/local-v10e-letsread-v4-20261020`, manifest SHA-256 `c7c1e66146536bd02f7731d0b5c7ef347df0530f88202418676c341a992582e1`. Seven admitted training books contribute **3,577 once-through tokens under the retained v0.10d training tokenizer**. Under the frozen v0.10c accounting tokenizer they contribute **3,589**, bringing the comparable total from **1,999,384 to 2,002,973**. The corpus remains **87.97% encyclopedic** by comparable token accounting and **2,997,027 tokens short** of the 5M target. This slice is not grounds for a long scaling study or model-size choice.

## Baseline preservation

The v0.10d baseline remains `datasets/local-v10d-djamin-scan-v2-20261019`, manifest SHA-256 `f36bf43e1254ed11b38e5d487057b7c6f9c9c6981125d9866d161ba43a91caaa`. Its seven sections of *Si Djamin dan Si Djohan* form one work, preserving 1918 orthography. The Indonesian edition is scan-linked and attributed to Merari Siregar; the unnamed Dutch source remains unresolved for redistribution outside local research. No old text, tokenizer, validation/test split, checkpoint, registry record, or Ultralocal AI setting was overwritten. Draft v0.10e v1-v3 corpus versions are retained as audit evidence; **v4** corrects genre labels and keeps both new evaluation partitions strictly narrative. The old validation and test JSONL files in v4 are byte-identical to v0.10d.

## Acquisition and source rights

The first approved [StoryWeaver](https://storyweaver.org.in/en/open-content) slice stopped on HTTP 401, with zero reader responses persisted. The user then approved a **separate** [Let's Read Indonesian slice](https://www.letsreadasia.org/search/s?lId=6260074016145408&limit=20): at most 12 public story previews, 5 MB transfer, 40 requests, with per-book CC BY 4.0 text rights and attribution. The public catalog and individual [book page](https://www.letsreadasia.org/book/40797f85-7ac1-4bc1-a9d3-281e56564459?bookLang=6260074016145408) show that licenses vary by book. Noncommercial and no-derivatives catalog entries were excluded.

Two catalog JSON responses and **12** public book previews were saved. The journal records **23** requests and **3,557,131** budgeted bytes against the caps; these totals include a conservative 7-request/500 KB debit for early exploratory reads whose exact transfer was not captured. Archived raw files total **3,057,131 bytes**. Two initial preview requests used translated IDs and returned 404; the public endpoint required each `masterBookId`. They were not retried as an access bypass. Each response has a fixed SHA-256 in `v10e/acquisitions/letsread-20261020/verified_downloads.json` (manifest SHA-256 `3a5e7fad2ed43f94fe9e908ed29369510494c9a9c9ccd8b3411c9223f058a036`), and a complete cached recheck passed without network transfer.

The review accepted **11** independent original-work families and quarantined **one**, *Upacara Baci Untuk Nenek*: its preview and original metadata state CC BY 4.0 but its own backmatter says CC BY 4.0 IGO. That discrepancy needs work-specific resolution before admission. All 11 accepted original and Indonesian-preview metadata fields state CC BY 4.0. The records retain original author, publisher, named Indonesian contributors, illustrators and editors where supplied, book URL, original URL where supplied, license, and text-extraction change notice. Several contributor roles are unspecified in the source, so they are credited as contributors rather than assigned a translator role. The metadata cannot prove all texts were independently human-authored or that all translation-rights issues are settled. **Redistribution readiness is not claimed.**

| Training work | Classified genre | Story pages |
|---|---|---:|
| Aku Tak Mendengarmu | Dialogic narrative | 12 |
| Kumpulan Awan Sampah | Narrative | 14 |
| Pekerjaan yang Berbeda | Educational description | 12 |
| Bisakah Bebek Melompat? | Educational description | 8 |
| Kota Kamayanan dan Legenda Tarian Tangan | Narrative verse | 12 |
| Dira dan Chaku | Dialogic narrative | 14 |
| Ibu Bilang Kita Bisa | Educational narrative | 8 |

These are contemporary Indonesian **translations** of works originally listed in English or Khmer, not a native Indonesian-authored story collection. Manual quality review found natural dialogue and child-level descriptions, but also repetitive picture-book sentences, one malformed quotation retained as source text, and verse tied to a Covid-era topic. HTML breaks, exercises and publisher backmatter were removed using fixed reviewed page boundaries; punctuation and source wording were preserved. None is labeled as a multi-turn dialogue transcript.

## Data integrity and independent evaluation

The review grouped editions and translations by each source's original-work family ID. It rejected family overlap with the existing v0.10d train/validation/test documents and checked exact and five-word-shingle near duplicates across old and new partitions. No accepted work triggered the implemented duplicate thresholds. These checks cannot guarantee absence of every adapted or translated overlap.

The frozen v4 split has **seven training works**, **two narrative-validation works** (*Bintang Kecil Ali*, *Hujan, Hujan*), and **two distinct narrative-confirmation works** (*Raja Mkolokolo*, *Tiga Rumah Ajaib*). Their split JSONL SHA-256 hashes are `bb7f44e6c8bd15daa63bb3ba3fea68bb846f3ad6ecf6b63f1f36a14f9a2512c3`, `fe56527978bb282666aeb8d8e1eae9b59c27d379c33b4f003e6d84ffb2479713`, and `0e8c7938803502eea3338b087259320538fe4029cef25d0d24f6c5ee473a4386`. The v0.10c tokenizer measures **3,589 / 489 / 1,615 tokens including end-of-document markers** for training / narrative validation / narrative confirmation. The holdouts are separate from the packed foundation train stream. Confirmation text has not been used for model selection, but work-level rights and genre metadata were reviewed to construct the split.

These evaluation sets are **small**: validation has 489 tokens and confirmation 1,615 under v0.10c accounting. A short validation loss cannot establish robust genre generalization. The older, larger frozen English/Indonesian validation and test sets remain unchanged and should remain the primary language-model loss measures. No model has been tuned on the new confirmation set.

## Corpus mixture and tokenizer

The once-through A/B research mixtures are recorded in `v10e/mixtures.json`: A is unchanged v0.10d; B is v4 with seven new training books and **no repeated exposure**. C, a balanced genre mixture, remains unsupported because oversampling a 3,589-token modern slice against about 1.76M encyclopedia tokens would repeat it extensively. The comparable v0.10c language split is **1,022,244 English (51.04%) / 980,729 Indonesian (48.96%)**. The largest genre remains encyclopedia at **1,762,047 tokens (87.97%)**. The 3,589 new tokens comprise 1,076 narrative, 1,195 dialogic narrative, 727 narrative verse, 184 educational narrative, and 407 educational description.

The v0.10c tokenizer SHA-256 `5d6caa41314ca174a4aef07000078b94973572c198dde1177d6fdcedc105b8d7` is retained for comparable accounting. The **model-compatible v0.10d tokenizer** SHA-256 `7053aff6a7fb8c2d6b519b871e7b0fa64f8553c888f421e0fee456e1e1f533f0` is used in v4 packed files; this yields **1,991,904 total training tokens**, 3,577 more than v0.10d. The new seven-work training slice uses **2.279 tokens/word** under v0.10c versus **2.271** under v0.10d, excluding seven end-of-document markers; Unicode round trips passed. No tokenizer was replaced. Pre-v0.10d checkpoints remain incompatible with the changed token IDs; there was no attempt to load them as v4 weights.

## CPU readiness and costs

The v4 packed stream passed hash, length, vocabulary-ID, and memory-mapped checks. A cached 25,600-token sampled read took **0.00136 s** (18.85M sampled tokens/s). This is a tiny cached read, not sustained disk or optimizer throughput. A CPU-only 128-token forward check used four threads and zero optimizer steps: TinyLM-5M initialized in **0.098 s**, second forward in **0.0117 s**, observed process RSS **267 MB**; TinyLM-20M initialized in **0.241 s**, second forward in **0.0446 s**, RSS **339 MB**. Available system RAM was about 5.5 GB. An earlier attempt on a draft corpus correctly skipped both models when available RAM was only 485 MB. No 50M model was loaded and no training was started.

**Estimate, not a measurement on v4:** earlier three-step CPU training probes with a 50% margin imply one pass over roughly 2M tokens would take about **11 min (5M), 38 min (20M), and 61 min (50M)**; prior short-probe peak RSS estimates were about **0.56/0.82/1.36 GB**. The v4 corpus length differs by less than 0.2% from that planning basis. Fresh warmed optimizer probes, current free-RAM checks, checkpoint disk estimates, and approval are required before an extended study. A 20M or 50M full pass exceeds the 15-minute approval threshold. These estimates do not imply an appropriate training budget: the corpus still lacks diverse modern Indonesian originals.

## Software, tests, and reproduction

Added source-specific `letsread.py` and `acquire_letsread.py`, fixed raw hash manifest and acquisition journal, reviewed work manifests v1-v4, `review_letsread.py` HTML/backmatter extraction and work-family freezing, `integrate.py` immutable corpus assembly, mixture metadata, and tests. The earlier `storyweaver.py`, historical audit, and partial research report remain available. v1-v3 frozen drafts are preserved but **v4 is the only recommended v0.10e corpus**. The loader and desktop code were not changed.

Final executed regression results: TinyLM **27 passed**, Evolution **34 passed**, scaling/foundation/v0.10d/v0.10e **73 passed**, desktop **20 passed** = **154 passed**. The v0.10e subset alone passed **18** tests and is included in the 73, not counted twice. The final corpus manifest verifier passed, as did all 14 fixed raw-response hash checks. No final test failed. An initial memory-guarded forward check on an earlier draft recorded only 485 MB free RAM and correctly skipped model initialization; the final v4 check succeeded after RAM recovered. This is a guard result, not a failed test.

Run from the repository root in PowerShell:

```powershell
Set-Location C:\Users\Administrator\Documents\Codex\2026-10-11\project-build-my-own-ultra-efficient\outputs\ultra-efficient-llm-lab
$tiny = (Resolve-Path '..\..\work\tinylm-venv314\Scripts\python.exe').Path
$qt = (Resolve-Path '..\..\work\desktop-venv314\Scripts\python.exe').Path
& $tiny -m experiments.evolution.foundation_v10.v10e.acquire_letsread --final-review experiments\evolution\foundation_v10\v10e\acquisitions\letsread-20261020\work_review_v4.json
& $tiny -m experiments.evolution.foundation_v10.src.corpus verify --output experiments\evolution\foundation_v10\datasets\local-v10e-letsread-v4-20261020
& $tiny -m experiments.evolution.foundation_v10.v10e.readiness --corpus experiments\evolution\foundation_v10\datasets\local-v10e-letsread-v4-20261020
Push-Location experiments\tinylm; & $tiny -m pytest -q tests; Pop-Location
Push-Location experiments\evolution; & $tiny -m pytest -q tests; Pop-Location
& $tiny -m pytest -q experiments\evolution\scaling_v09\tests experiments\evolution\foundation_v10\tests experiments\evolution\foundation_v10\v10d\tests experiments\evolution\foundation_v10\v10e\tests
& $qt -m unittest discover -s desktop -p 'test_*.py' -q
```

The acquisition command verifies cached responses against fixed hashes and makes **no** network request when they are present. To reproduce preprocessing from source files, use `review_letsread.py --review ...work_review_v4.json --output <new-versioned-folder>` and `integrate.build(output=<new-versioned-folder>, splits=<new-frozen-folder>)`; both refuse overwrite. No hidden remote service, teacher-generated text, or model training is involved.

## Recommendation for v0.11

The new holdouts make work-level narrative evaluation possible but are too small for a strong statistical claim. Seek a separately approved, larger set of **originally Indonesian-authored**, rights-clear contemporary prose and dialogue, ideally from diverse authors. Keep whole-work validation and confirmation partitions independent and expand them to tens of thousands of tokens before training. Then benchmark a short 5M/20M equal-token pilot with the v4 tokenizer and retained historical tests; ask for approval for any run expected to exceed 15 minutes. Do not select a model size or promote a checkpoint from this data-readiness milestone.
