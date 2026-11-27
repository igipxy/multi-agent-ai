# Ultralocal Evolution v0.10b — bilingual corpus and training readiness

**Status: bounded engineering work complete; 5-million-token corpus target not met.** No long model training, checkpoint promotion, or desktop change occurred. The v0.9/v0.10 results remain historical evidence. All numbers below are measured unless explicitly called estimates.

## Decision

The scientifically usable v0.10b candidate is `datasets/local-e-book-holdout-20261019`. It contains **1,806,824 unique packed training tokens**: 1,014,138 English (56.1%) and 792,686 Indonesian (43.9%). Whole Gutenberg books are reserved for validation and test, which fixes the earlier absence of narrative evaluation. It is still **3,193,176 tokens short** of the 5M target and its training text is **97.3% encyclopedic** by token count. Do not begin the full 5M/20M/50M scaling comparison or select an architecture from the short probes.

The intermediate `local-d-miracl-20261019` remains preserved: it has 1,946,210 training tokens, but all narrative books fell into training. Its tokenizer and frozen protocol remain versioned evidence; it is not the recommended future comparison corpus.

## Acquisition and provenance

The existing v0.10 report, v0.9 `CORPUS_NEXT.md`, old manifests, frozen evaluations, tokenizer, acquisition code, and training sampler were inspected before edits. The four MIRACL batches contain **9,600 new raw rows** (4,800 English and 4,800 Indonesian) across offsets 50,000–54,799 per language. The misleading `existing-8600` filename was preserved for traceability; a byte-identical correctly named `existing-9600` copy was made. Both hash to `e3ac4c4e86bbc32e2d5dcc9762799d099f4785c0e2539d8c65f534e6023d5e8f`.

Saved MIRACL response bodies total **5,685,010 bytes** for these batches, below the earlier 60 MB user ceiling. This is not total network traffic: failed responses are not measured. The last run stopped on HTTP 429 at offset 54,800, preserving 18 completed 100-row slices. No proxy rotation, identity change, or offset jump was used. Each complete slice is SHA-256 verified on resume. Interrupted files are quarantined as `.interrupted` before a bounded refetch. Retry-After seconds or HTTP dates are honored; a cooldown exceeding 120 seconds pauses the run instead of retrying early. Response size, retries, timeout, and request interval are bounded. Output and manifests are written atomically. The MIRACL manifests record observed Hub revision `d921ec7` and the source's 2019 snapshot, but the Dataset Viewer API request is **not revision-pinned**; the saved response hashes, offsets, and document IDs are the reproducible acquisition evidence.

The newly approved Wikibooks acquisition was kept **separate**. Wikimedia rate limiting stopped it after 33 Indonesian page records; 23 had at least 200 extracted characters and 15 passed the existing language/quality filter. Saved response bodies total **650,592 bytes**, below its separate 15 MB ceiling. The first English category returned no pages under the original namespace filter; the filter was removed for future runs, but no more requests were made after rate limiting. The partial dataset is Indonesian educational material only and adds merely 28,218 quality-filtered characters. It was **not silently mixed** into the foundation corpus. Page revision IDs and history URLs were saved; individual authorship and per-page license exceptions remain unverified.

| Source | Rights and provenance decision |
| --- | --- |
| [MIRACL corpus](https://huggingface.co/datasets/miracl/miracl-corpus) | Dataset metadata says Apache-2.0, but underlying Wikipedia passages have [Wikimedia text licensing and attribution requirements](https://foundation.wikimedia.org/wiki/Policy:Terms_of_Use). Page URLs and article groups are retained. Do not treat the dataset license as replacing article rights. |
| [Project Gutenberg](https://www.gutenberg.org/policy/license) | The four already local books are older human-authored narratives. Gutenberg distinguishes US copyright status from its trademark terms and asks non-US users to check local law. Existing source IDs and book-level groups are preserved. |
| [Indonesian Wikibooks copyright policy](https://id.wikibooks.org/wiki/Wikibuku:Hak_cipta) / [English policy](https://en.wikibooks.org/wiki/Wikibooks:Copyrights) | Community educational pages are generally CC BY-SA 4.0/GFDL with attribution; exceptions and imports require page-level review. The bounded partial sample remains a separate track. Indonesian [short-story pages](https://id.wikibooks.org/wiki/Kategori:Cerita_pendek) are a promising next genre after the API cooldown. |
| [FineWeb2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) | Excluded. ODC-By covers the dataset release and Common Crawl terms also apply; it does not certify reuse rights or human authorship of every underlying page. |
| [DailyDialog](https://huggingface.co/datasets/li2017dailydialog/daily_dialog) | Excluded from the unrestricted track because of its noncommercial share-alike license. |

Neither MIRACL nor Wikibooks can certify that every individual passage is human-authored or free of imported/generated content. Attribution and commercial redistribution require a separate review. No source was relabeled as purely human-authored.

## Filtering, splits, and quality review

The pipeline continues to normalize Unicode, reject replacement characters/control corruption, check language markers, remove extreme/short documents, detect exact and shingle/SimHash near duplicates, and group all chunks from an article or book before deterministic splitting. The final corpus rejected **1,853** extreme-length rows, **976** language/quality rows, **3** encoding/format rows, and **1** exact duplicate. No near-duplicate rejection was recorded under the current threshold; this is not proof that all paraphrased overlap is absent. A training-only audit flagged **133** documents with empty parentheses, an example of extractor damage. No repeated-line or HTML-markup flags were observed in that audit.

Manual inspection of training-only excerpts found readable English encyclopedia passages and Indonesian entries about DNA, sailing, and archaeology. Examples such as `Albedo ()` and missing source formatting remain. Three sampled Indonesian Wikibooks pages about high-school mathematics, trapezoids, and linear algebra were readable but specialized. This sample does not certify the full corpus. No raw final test text was displayed for model selection.

| Final split | English packed tokens | Indonesian packed tokens | Narrative evidence |
| --- | ---: | ---: | --- |
| Train | 1,014,138 | 792,686 | 37 chunks from Gutenberg #11 and #14838; 2.75% of train document tokens |
| Validation | 191,459 | 113,712 | 52 chunks from book #21; 76,983 narrative document tokens |
| Test | 153,897 | 47,781 | 50 chunks from book #55; 67,091 narrative document tokens |

The whole-book holdout is deterministic and checks that no source group appears in multiple partitions. The educational sample is not included, so Indonesian narrative and natural conversation remain absent. The split was made before training the new tokenizer. The saved manifest includes source, split, document, tokenizer, and packed-token hashes.

Final corpus SHA-256: manifest `1ab391f45e994f628fc657e1cd4682d4f09c49288fbbf4d540632973f50c47ee`; train JSONL `dc07ecd0afebffcbc4ad4567cf4c24c99ef452d27a6ae420b6b914fe749380aa`; validation JSONL `fbc928fcda2a6a72946277da6d6494d7236b9cd3c27ebea5d1dac702f528dc69`; test JSONL `554f2101b4665fe933b420e48754fcad87ff90924f883dfe0492ab926eecb919`. The frozen protocol itself hashes to `69b2c04c1452c0606b7285e8045eb24371d1fe0504525952ece9ad40bae51291`.

## Tokenizer and evaluation freeze

The old v0.10 `local-b` tokenizer remains available, SHA-256 `efa3d21569f694d76dcfc749e666281b7592c1b9ed46713b1f725cf3f92c01c8`. The new 8,192-ID byte-level BPE was trained **only on the final training partition** and hashes to `1e9df5bd540ded96f2632c5502d01b0af5bd95ed9684f934d252814714e5bb31`. Retraining it from the saved training documents in the same order produced the **identical SHA-256** (`benchmarks/v10b-tokenizer-repro-20261019.json`). On the same held-out encyclopedia validation documents, English tokens/word changed from **1.73 to 1.71** and Indonesian from **1.83 to 1.79**. These are small gains. Unicode, mixed-language punctuation, emoji, leading whitespace, and empty-string round trips passed. English narrative validation was not represented in the tokenizer-comparison sample selection; a broader comparison remains useful. Old checkpoint embeddings must never be loaded with the new token IDs.

`frozen-e-book-holdout-20261019.json` fixes **40,000 validation tokens per language** for model selection and **30,000 separate test tokens per language** for one later confirmation. It records packed-file and split hashes plus genre/document hashes and fixed English/Indonesian generation prompts. Validation has 114,103 English encyclopedia and 76,983 English narrative document tokens, plus 113,213 Indonesian encyclopedia tokens. Test has 86,539 English encyclopedia, 67,091 English narrative, and 47,615 Indonesian encyclopedia document tokens. Minor differences from packed totals come from end-of-document separators. The historical contextual frozen evaluations are unchanged. The test content remains sealed from checkpoint selection; no new model was evaluated on it.

## Short CPU probes and future cost estimates

All three unchanged Transformer configurations initialized and completed four CPU FP32 optimizer steps using the final corpus. Only three warmed steps per model were timed. These **measure feasibility, not model quality**. No checkpoint was written.

| Model | Parameters | Measured training tok/s | Median step | Model initialization | Peak process RSS | 8-token decode tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 5M | 5,322,240 | 4,538 | 0.113 s | 0.08 s | 562 MB | 166 |
| 20M | 20,989,440 | 1,331 | 0.385 s | 0.30 s | 819 MB | 68 |
| 50M | 48,459,776 | 818 | 0.626 s | 0.55 s | 1,364 MB | 29 |

The following are **estimates** from those short timings, with a 50% runtime margin, not completed training runs. A balanced 1.5M-token stream is below the final corpus's 1,585,372-token unique balanced ceiling.

| Model | Equal 1.5M tokens | Approx. equal FLOP tokens | Approx. equal FLOP time | Model + AdamW checkpoint estimate |
| --- | ---: | ---: | ---: | ---: |
| 5M | 496 s | 1,499,648 | 496 s | 64 MB |
| 20M | 1,690 s | 381,952 | 430 s | 252 MB |
| 50M | 2,752 s | 167,936 | 308 s | 582 MB |

The FLOP approximation is `6 × parameters × tokens + 12 × layers × width × context × tokens`. It ignores hardware/optimizer differences. Equal-token 20M and 50M runs would each exceed the existing 15-minute approval threshold; none was started. Training decisions also need a larger, better balanced and more diverse corpus. The final corpus package occupies **23,100,381 bytes** locally. Available disk at the acquisition check was 47.36 GiB; system-available RAM during the three probes was about 5.2–5.9 GB. The observed probe RSS is below the 8 GiB process ceiling, but longer-run memory and thermals are not proven by four steps. Checkpoint **loading** time was not measured because no v0.10b checkpoint was created; the table measures random model initialization.

For a later controlled study, initialize all sizes from random weights and use this one tokenizer, identical document splits and balanced token order, context 256, CPU FP32, AdamW, gradient clipping, and recorded seeds. The four-step probes reused the prior configuration's learning rate 0.0005, batch size two, and fixed 256-token windows. Those settings are **not yet a frozen long-run optimizer schedule**: warmup and decay must be specified in processed tokens or comparable update fractions before unequal-step compute budgets are run. Report equal tokens and estimated equal FLOPs separately, along with actual wall-clock/optimizer updates. Select on English and Indonesian validation loss and narrative/generalization slices; contextual diagnostics, throughput, RAM, and compute are separate decision criteria. Open the sealed test only for one preselected candidate. No model selection or registry promotion took place in v0.10b.

## Tests and preservation

Test suites executed in their required working directories: TinyLM **27 passed**, Evolution **34 passed**, v0.9 scaling **10 passed**, v0.10 foundation **24 passed**, desktop `unittest` **20 passed**: **115 passing tests**. The first attempt to collect all suites from one repository directory failed because legacy suites import their own `src` package; running each from its project directory passed. The desktop environment lacks `pytest`, so its existing `unittest` runner was used. The foundation suite was rerun after the final acquisition and split changes.

The three existing v0.10 probe checkpoint hashes still match their saved summaries (`benchmarks/v10b-preservation-20261019.json`). Existing TinyLM models, historical datasets, registry, Qwen settings, desktop app, and desktop default were not edited. Acquisition and evaluation outputs use new paths. No checkpoint was promoted.

## Reproduction from Windows PowerShell

```powershell
$lab = 'C:\Users\Administrator\Documents\Codex\2026-10-11\project-build-my-own-ultra-efficient\outputs\ultra-efficient-llm-lab'
$py = 'C:\Users\Administrator\Documents\Codex\2026-10-11\project-build-my-own-ultra-efficient\work\tinylm-venv314\Scripts\python.exe'
Set-Location $lab

# Read-only verification of the frozen corpus and test references.
& $py -m experiments.evolution.foundation_v10.src.corpus verify --output experiments/evolution/foundation_v10/datasets/local-e-book-holdout-20261019
& $py -m pytest -q experiments/evolution/foundation_v10/tests

# New outputs must use new names; prepare refuses to overwrite an existing corpus.
& $py -m experiments.evolution.foundation_v10.src.corpus prepare --output experiments/evolution/foundation_v10/datasets/local-next --extra experiments/evolution/foundation_v10/datasets/acquired-miracl-v10b-existing-9600.jsonl --holdout-narrative-books
& $py -m experiments.evolution.foundation_v10.src.readiness compare --corpus experiments/evolution/foundation_v10/datasets/local-next --baseline-tokenizer experiments/evolution/foundation_v10/datasets/local-b-probe-20261019/tokenizer.json --output experiments/evolution/foundation_v10/benchmarks/tokenizer-next.json
& $py -m experiments.evolution.foundation_v10.src.readiness freeze --corpus experiments/evolution/foundation_v10/datasets/local-next --output experiments/evolution/foundation_v10/datasets/frozen-next.json
```

Acquisition commands, if the remote source later allows access and a bounded transfer remains authorized, are documented in the project README. Do not run model training from this report.

## Recommended next milestone

Prioritize **licensed Indonesian narrative and everyday educational/dialogue text** and more English contemporary simple prose, with page-level attribution and separate source tracks. The [Indonesian Wikibooks short-story category](https://id.wikibooks.org/wiki/Kategori:Cerita_pendek) is a candidate after rate limiting clears; verify each page and its rights. Expand to at least 5M unique training tokens while protecting balanced language and genre holdouts. Then freeze one common tokenizer/stream and seek approval for 20M/50M equal-token runs. The current probes cannot justify choosing 5M as the best architecture.
