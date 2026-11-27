# Ultralocal Evolution v0.10d: Indonesian narrative acquisition pilot

Date: 2026-10-19  
Status: **pipeline implemented; acquired slice quarantined; accepted corpus unchanged**

## Decision

The first approved Wikisource slice was downloaded and processed, but it is **not
eligible for training**. Later rights review found credible uncertainty about
whether the modern-spelling Wikisource chapter text reproduces or adapts a later
edited edition. The community [discussion](https://id.wikisource.org/wiki/Pembicaraan:Azab_dan_Sengsara)
mentions copy/edit from an ebook and questions the spelling. The
[2011 edition page](https://id.wikisource.org/wiki/Azab_dan_Sengsara_(2011))
names an editor and carries a publisher copyright notice. The
[work page](https://id.wikisource.org/wiki/Azab_dan_Sengsara) marks the original
work public domain in Indonesia, but that does not prove the rights of a later
textual edition. Site contributor CC BY-SA 4.0 terms do not cure an uncertain
underlying source. The final work rights record is `approved: false`; the
candidate corpus has `DO_NOT_TRAIN.txt`, and mixture B is ineligible.

The **authoritative accepted training corpus remains v0.10c**, with 1,928,532
unique tokens. Accepted new training tokens: **0**. No model was trained,
checkpoint promoted, desktop setting changed, or frozen evaluation opened.

## Sources and acquisition

| Source | Finding | v0.10d action |
| --- | --- | --- |
| Indonesian Wikisource | Work-level rights and edition matter; [copyright policy](https://id.wikisource.org/wiki/Wikisumber:Kebijakan_hak_cipta). | Acquired nine `Azab dan Sengsara` chapter transcriptions from the official MediaWiki API, revision pinned; quarantined after edition review. |
| `Sengsara Membawa Nikmat` | [Work page](https://id.wikisource.org/wiki/Sengsara_Membawa_Nikmat) lists 1972 and 2010 editions. The [1972 page](https://id.wikisource.org/wiki/Sengsara_Membawa_Nikmat_(1972)) is a scan index and the file page lists only a few transcribed pages. | No narrative chapter download or import; this was not a ready text source. |
| StoryWeaver | [Terms](https://storyweaver.org.in/en/terms-and-conditions) describe CC BY 4.0 story content; [attribution guidance](https://storyweaver.org.in/en/attributions) requires per-story creator, translator, publisher and donor details. | No bulk Indonesian text export was verified; no scraping or import. |
| Tatoeba | [Corpus terms](https://en.wiki.tatoeba.org/articles/show/using-the-tatoeba-corpus) require attribution under CC BY 2.0 FR. | Existing v0.10c material retained; no new sentence download. It remains sentence-level data. |

The approved first slice cap was 10 MB and 40 requests. **Measured:** 18 API
responses, 586,776 transferred bytes, nine revision-pinned chapter pages. All
raw responses, their SHA-256 values, revision IDs, and chapter URLs are in
`v10d/raw/` and `v10d/acquired-azab-20261019.manifest.json`. The proposal's
20,000–100,000 token yield was an estimate, not an acquisition guarantee.
The 51.6 MB Wikisource dump was not downloaded.

## Pipeline and quality evidence

New modules: `v10d/acquire.py` (host allowlist, size cap, Retry-After, bounded
backoff, resume with Content-Range validation, atomic writes, SHA-256),
`v10d/ingest.py` (rights gate, Unicode/language/markup/repetition checks,
document and paragraph exact/near overlap against all v0.10c splits),
`v10d/reprocess.py`, `v10d/audit.py`, `v10d/mixtures.py`, and `v10d/data_probe.py`.

The initial cleaner mishandled a nested Wikisource header. Manual inspection
found source metadata at the start of three sampled chapters. That initial
candidate and its manifest remain as **failed quality evidence**. The cleaner
was fixed, and a regression test was added. In the corrected slice, nine of
nine chapters passed mechanical rights-field, quality, duplicate, and split
checks (zero rejected by those checks). A later work-level rights audit
overrode that mechanical pass and quarantined all nine. Manual inspection of
chapters 1, 5, and 9 found intact paragraphs after cleanup, but also source
transcription/OCR defects such as a doubled letter and a joined word in chapter
5. This is not certified clean, contemporary Indonesian prose.

There are **no new narrative validation or test works**. All nine chapters
hashed into the training partition. The old 6,316 training, 881 validation,
and 449 test document IDs and text hashes remain unchanged in the provisional
v0.10d build. Exact and near paragraph overlap with those splits was checked;
semantic overlap or unrecognized alternate editions remains possible. No
confirmation answers were used.

## Token accounting and tokenizer comparison

These are **measured properties of a quarantined candidate**, not accepted
corpus growth. Counts are based on non-repeated training documents.

| Measure | Value |
| --- | ---: |
| Acquired chapters | 9 |
| Newly acquired text characters after cleanup | 283,918 |
| Candidate addition under frozen v0.10c tokenizer | 81,174 tokens |
| Candidate corpus total under frozen v0.10c tokenizer | 2,009,706 tokens |
| Candidate total under separately trained v0.10d tokenizer | 2,006,094 tokens |
| Accepted v0.10d addition | **0 tokens** |
| Valid corpus shortfall to 5M | **3,071,468 tokens** |

The v0.10c tokenizer hash is
`5d6caa41314ca174a4aef07000078b94973572c198dde1177d6fdcedc105b8d7`.
The quarantined v0.10d candidate tokenizer hash is
`de2964dd3fbdc85d73a0568cb09e059062462a4986253f4dbd348d2cc5bc7e46`.
Both are 8,192 vocabulary byte-level BPE tokenizers and passed Unicode
round-trips. On the nine chapters, v0.10c used 2.002 tokens/word and the
candidate used 1.824 tokens/word. The candidate tokenizer's lower token count
is an efficiency observation; it cannot be loaded into previous checkpoints.
The saved audit also measures Indonesian affixes, two proper names, punctuation,
and Unicode: every spot sample round-tripped. `berjalan` used 3 versus 2
tokens, and `Sipirok` used 4 versus 3. Across 559 narrative paragraphs under
v0.10c, median length was 91 tokens and the 95th percentile was 399 tokens;
paragraphs can exceed the model's 256-token context and need the established
packing/windowing policy.

If the rights question were resolved, the candidate would be 50.86% English
and 49.14% Indonesian under the frozen tokenizer. Genre counts would be
1,762,047 encyclopedic, 130,903 narrative, 58,711 conversation-heuristic,
and 58,045 everyday-statement tokens. That remains about 87.7% encyclopedic.
The existing Tatoeba conversation label still means isolated sentences, not
verified multi-turn dialogue.

Hashes: v0.10c manifest
`c2397f659aba06ad7e57babcdfca2113ec842972e7c4be823afd2aba3320c7ee`;
quarantined v0.10d manifest
`d999645b9a4273acc69568a1eeb1cb9bf200c6e8fc9e67be8f36c0cf8ff4b844`;
corrected verified JSONL
`6dbb44a5ceadbb076f8ead56f00cabc53986fb5a036f87c21b1c5980a5991157`.
Full per-file hashes are in the manifests and `v10d/v10d-audit-20261019.json`.

## Readiness and cost

The new packed file passed tokenizer/manifest compatibility and a 25,600-token
memory-mapped read probe: 0.00148 s, 17.27 million sampled tokens/s on this
cached short probe, 225 MB process RSS. This is data loading only, not model
training throughput. A fresh 5M/20M/50M optimizer benchmark was attempted but
the existing resource guard stopped it with `MemoryError: Insufficient free
system RAM` at about 2.55 GB available. It was **not rerun by weakening the
guard**. No fresh forward/backward or checkpoint experiment is claimed.

Prior v0.10b three-step probes, offered **only as provisional estimates** for
1.5M processed tokens with a 50% timing margin: 5M about 496 s, 20M about
1,690 s, and 50M about 2,752 s; prior probe peaks were roughly 0.56, 0.82,
and 1.36 GB RSS. These are not v0.10d measurements, and the current low free
RAM makes even a short fresh training probe inappropriate. The 20M and 50M
equal-token runs would exceed the 15-minute approval gate.

## Tests and preservation

After running suites from their required directories: TinyLM 27 passed,
Evolution 34 passed, foundation/scaling/v0.10d 52 passed, and desktop 20
passed using its Qt environment: **133 passed** in the final set. A separate
v0.10d-only run passed 13 tests after the quarantine gate was added. The first combined test
attempt failed at collection because unrelated projects both use a local
`src` module. The desktop run in the TinyLM environment had PySide6 missing;
the desktop suite then passed under the existing Qt environment. These are
environment selection issues, not application regressions.

The v0.10c corpus verifier still reports 1,928,532 tokens and its original
tokenizer hash. The new corpus verifier passes mechanically but is marked
`DO_NOT_TRAIN.txt`. No old checkpoint, registry entry, desktop shortcut, or
default model was changed.

## Reproduce on Windows PowerShell

```powershell
Set-Location C:\Users\Administrator\Documents\Codex\2026-10-11\project-build-my-own-ultra-efficient\outputs\ultra-efficient-llm-lab
$tiny = (Resolve-Path '..\..\work\tinylm-venv314\Scripts\python.exe').Path
$qt = (Resolve-Path '..\..\work\desktop-venv314\Scripts\python.exe').Path
Push-Location experiments\tinylm
& $tiny -m pytest tests -q
Pop-Location
Push-Location experiments\evolution
& $tiny -m pytest tests -q
Pop-Location
& $tiny -m pytest -q experiments\evolution\foundation_v10\tests experiments\evolution\foundation_v10\v10d\tests experiments\evolution\scaling_v09\tests
& $tiny -m experiments.evolution.foundation_v10.src.corpus verify --output experiments\evolution\foundation_v10\datasets\local-v10c-tatoeba-fullbase-20261019
& $tiny -m experiments.evolution.foundation_v10.src.corpus verify --output experiments\evolution\foundation_v10\datasets\local-v10d-azab-clean-v2-20261019
& $tiny -m experiments.evolution.foundation_v10.v10d.audit
& $qt -m unittest desktop.test_app desktop.test_launcher desktop.test_tinylm_backend -q
```

Do not rerun acquisition or import the quarantined candidate for training.
The first acquisition used `python -m experiments.evolution.foundation_v10.v10d.run_approved_slice`
under the documented 10 MB / 40-request approval, followed by
`reprocess.py` and `ingest.py`; those versioned outputs already exist and the
scripts refuse to overwrite them.

## Recommendation

Retain v0.10c as the only accepted foundation corpus. A further narrative
slice needs a work whose *specific text edition* has clear reuse rights and
machine-readable, reviewed chapters. Freeze an independent narrative holdout
work before any model comparison. Repeat the resource probe only when free RAM
has recovered, then seek separate approval for training runs longer than
15 minutes. No architecture selection is justified by this data milestone.
