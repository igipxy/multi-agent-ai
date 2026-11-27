# v0.10c bounded corpus improvement: Indonesian everyday language

Date: 2026-10-19  
Status: bounded readiness result; **not a model-training or promotion milestone**

## Outcome

v0.10c adds a rights-tracked, pre-2020 Indonesian Tatoeba slice to the complete
v0.10b source set. The candidate corpus is
`datasets/local-v10c-tatoeba-fullbase-20261019`.

| Measure | v0.10b | v0.10c | Delta |
| --- | ---: | ---: | ---: |
| Unique training ID tokens | 1,806,824 | 1,928,532 | +121,708 (+6.74%) |
| English share | 56.13% | 53.01% | -3.12 pp |
| Indonesian share | 43.87% | 46.99% | +3.12 pp |
| English training tokens | 1,014,138 | 1,022,244 | +8,106 |
| Indonesian training tokens | 792,686 | 906,288 | +113,602 |
| Corpus package bytes | 23,100,381 | 24,991,636 | +1,891,255 |

The target remains open: v0.10c is **3,071,468 unique tokens short of 5M**.
No model was trained, no checkpoint was written or promoted, and the desktop
default remains Qwen3.5 2B Q4.

## Source and rights audit

### Accepted: Tatoeba Indonesian detailed export

- Official export:
  https://downloads.tatoeba.org/exports/per_language/ind/ind_sentences_detailed.tsv.bz2
- Text reuse terms: CC BY 2.0 France with contributor attribution:
  https://en.wiki.tatoeba.org/articles/show/using-the-tatoeba-corpus
- Acquired 532,553 compressed bytes, hard-capped at 2,000,000 bytes.
- Source snapshot `Last-Modified`: Sat, 17 Oct 2026 06:35:28 GMT.
- Compressed source SHA-256:
  `7f5baf08954275d0c4a35d6d778aca20a898ec2b096cf5baa3f3cc4150cd9d03`.
- Accepted 12,493 named-contributor sentences created no later than
  2019-12-31, from 114 contributors. Ten rows with invalid dates and 15,836
  post-cutoff rows were excluded.
- Every output document retains contributor, sentence IDs, sentence URLs,
  license URL, and a change notice. Blank-attribution rows are rejected.
- The official download process excludes sentences already marked with a
  licensing issue. This does not prove that every contributor authored every
  sentence; undetected copied text remains a residual risk.

The pre-2020 cutoff reduces contemporary synthetic-text risk but does not prove
human authorship. It is a conservative provenance filter, not a guarantee.

### Deferred: StoryWeaver

StoryWeaver story content is described as CC BY 4.0 and requires attribution to
the publisher, donor/funder, original author, illustrator, and translator where
applicable:

- Terms: https://storyweaver.org.in/en/terms-and-conditions
- Attribution pattern: https://storyweaver.org.in/en/attributions
- About/download formats: https://storyweaver.org.in/en/about

No stable, documented, current public bulk export for Indonesian story text was
verified. Site terms also distinguish Story Content from other site Documents.
Therefore v0.10c does not scrape or infer a license from search results. A future
import must preserve each story page, license, original-work lineage, author,
translator, publisher and funder attribution, and the exact downloaded EPUB/PDF
hash.

### Deferred: Indonesian Wikisource

- Official copyright policy:
  https://id.wikisource.org/wiki/Wikisumber:Kebijakan_hak_cipta
- Official dump index:
  https://dumps.wikimedia.org/idwikisource/latest/

The October 2026 pages-articles dump is 51,639,632 compressed bytes, above this
milestone's no-approval transfer boundary. More importantly, site-level
CC BY-SA/GFDL terms do not replace work-level public-domain or free-license
verification. Indonesian and US status, author, translator, publication date,
revision, and work-specific copyright templates must be checked before a work
can enter training. No Wikisource text was downloaded or merged.

## Implementation and leakage controls

Added `src/acquire_tatoeba.py` with:

- one-host, one-file acquisition and a compressed-byte cap;
- bzip2 and UTF-8 validation plus a 20 MB decompressed safety cap;
- Indonesian-only enforcement;
- named-contributor and pre-2020 filters;
- atomic JSONL and manifest writes;
- sentence-level work rights and attribution records;
- deterministic coarse genre labels;
- contributor-grouped documents.

The corpus builder now accepts multiple versioned extra JSONL inputs. This was
necessary because its previous single-extra interface replaced the v0.10b
MIRACL expansion when Tatoeba was supplied. The rejected diagnostic output
`local-v10c-tatoeba-pre2020-20261019` contains only 1,003,958 training tokens
and **must not be used**. The valid candidate includes both the v0.10b extra
hash `e3ac4c4e...23d5e8f` and the Tatoeba output hash
`8bb45ded...775d15`.

Leakage controls:

- all records from one Tatoeba contributor share one split group;
- exact and near-duplicate filtering runs globally before splitting;
- Tatoeba acquisition refuses non-Indonesian exports, so a parallel English
  translation cannot be imported into a different split;
- entire Gutenberg books remain grouped and held out as in v0.10b;
- train, validation and test group IDs remain disjoint;
- the old v0.10b holdout is untouched; v0.10c uses a separately named frozen
  reference.

The cross-language control is structural, not semantic: it prevents imported
Tatoeba parallel pairs, but it cannot prove that an unrelated Wikipedia passage
does not paraphrase the same fact.

## Diversity and quality

Training-token proportions from the final quality audit:

| Track | Share |
| --- | ---: |
| English encyclopedia | 50.42% |
| Indonesian encyclopedia | 40.93% |
| English narrative | 2.59% |
| Indonesian conversation heuristic | 3.05% |
| Indonesian everyday statement | 3.01% |

The Tatoeba slice adds 191 accepted training documents and 435,523 training
characters. It has zero detected HTML-markup documents and zero empty-parenthesis
flags. All 133 empty-parenthesis flags belong to inherited MIRACL text.

The label `conversation` is a deterministic heuristic based on questions,
exclamations and first/second-person terms. These are independent example
sentences, not verified multi-turn dialogue. v0.10c still has **no Indonesian
narrative track** and remains 91.35% encyclopedic across English and Indonesian.

## Tokenizer comparison

Both 8,192-token byte-level BPE tokenizers round-trip the tested Unicode samples.

| Validation slice | v0.10b tokens | v0.10c tokens | Change |
| --- | ---: | ---: | ---: |
| Indonesian conversation | 1,697 | 1,452 | -14.44% |
| Indonesian everyday statement | 1,569 | 1,453 | -7.39% |
| Indonesian encyclopedia | 67,234 | 67,068 | -0.25% |
| English encyclopedia | 86,922 | 87,555 | +0.73% |
| English narrative | 76,983 | 77,421 | +0.57% |

This is tokenization efficiency, not model-quality evidence. The v0.10c
tokenizer SHA-256 is
`5d6caa41314ca174a4aef07000078b94973572c198dde1177d6fdcedc105b8d7`.
Older checkpoint embeddings are incompatible with these token IDs.

## Frozen evaluation and preservation

The separately named `frozen-v10c-tatoeba-20261019.json` references 40,000
validation tokens and 30,000 confirmation tokens per language. Confirmation
content remains sealed and no candidate was evaluated on it.

The three prior v0.10b smoke checkpoints still match their recorded SHA-256
values:

- 5M: `b6c9f8d25f4e00b8a77b4b83c78b22266f2048b619b6c579fa206f8e6c2024d7`
- 20M: `9a133d97a9ee9c875e5295573bb3b666f5be2e84e54b0b9b6a7995f599a578ab`
- 50M: `d4bb3b95846afe7cea7918f4965ba6ae1a3f03c7741cf09feba47c9f9d27a26b`

Migration files retain their pre-v0.10c timestamps. Desktop storage still
defines `Qwen3.5 2B Q4 — default`. No migration, desktop, registry-promotion,
or existing checkpoint file was edited.

## Artifact hashes

| Artifact | SHA-256 |
| --- | --- |
| Tatoeba normalized JSONL | `8bb45dedeb097253ddcf41885268a4d193d5baef866637a085efcffbbd775d15` |
| Tatoeba acquisition manifest | `c60efc584baf4636684e8a49b93464b05b44559283ea839b0cdcb43dd7e331eb` |
| v0.10c source registry | `40b0754ab67d854eaed8f746c7bf6cb7ff69ffb3743d5257746556b1c7b89a59` |
| v0.10c corpus manifest | `c2397f659aba06ad7e57babcdfca2113ec842972e7c4be823afd2aba3320c7ee` |
| v0.10c tokenizer | `5d6caa41314ca174a4aef07000078b94973572c198dde1177d6fdcedc105b8d7` |
| v0.10c frozen reference | `afc6627e4d56325106365d090abd3248ed3ee5ba949cc282b6d3e66d65969106` |
| Final quality audit | `fb805af5f61657fe83b1eb8dfdc410ebca1f0facb0a160ce5afea60a187a637e` |
| Final tokenizer comparison | `430c6b488db1f4d086e8c063322137b647e34a1f8f4d0dd00c6a876cba3a650c` |

## Tests

Executed from the required working directories/environments:

- TinyLM: 27 passed
- Evolution: 34 passed
- v0.9 scaling: 10 passed
- v0.10 foundation: 29 passed
- desktop unittest: 20 passed

Total: **120 passing tests**.

Two initial suite launches failed because they were run below the repository
package root, and the TinyLM environment does not contain PySide6. Rerunning
from the documented root and using the desktop environment passed. These were
test-launch configuration errors, not code failures.

## Exact next recommendation

Do **not** train yet. v0.10c improves Indonesian everyday coverage but does not
solve the central Indonesian narrative gap or the 5M-token target.

The next bounded milestone should acquire 10-20 Indonesian narrative works,
not a whole-site dump:

1. After the existing Wikimedia cooldown, query metadata only for candidate
   Indonesian Wikisource works or manually selected StoryWeaver stories.
2. Accept a work only when its work-level license/public-domain evidence,
   author, translator, source/revision URL, attribution, and content hash are
   complete.
3. Cap the first narrative transfer at 10 MB and keep every work as one split
   group.
4. Target at least 250,000 accepted Indonesian narrative tokens with separate
   train/validation/test works.
5. Rebuild as v0.10d and repeat tokenizer/quality checks.
6. Seek separate approval before the 51.6 MB Wikisource dump or any model run
   expected to exceed 15 minutes.

A 5M scaling comparison should wait until Indonesian narrative is represented
and encyclopedia falls well below its current 91.35% share.

