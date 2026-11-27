# Ultralocal Evolution v0.10e — modern Indonesian narrative readiness

Date: 2026-10-20. Status: **local audit and pipeline complete; new corpus acquisition blocked; no v0.10e corpus integrated, no training or promotion**.

## Verified baseline and preservation

The valid baseline remains `datasets/local-v10d-djamin-scan-v2-20261019`. Its manifest SHA-256 is `f36bf43e1254ed11b38e5d487057b7c6f9c9c6981125d9866d161ba43a91caaa`, and its train JSONL SHA-256 is `f72e5242447c714181fd16ec5af695f4a30c24e9bbb787158624d64006d17e80`. The frozen v0.10c tokenizer measures **1,999,384 unique training tokens**; v0.10d's own candidate tokenizer measures **1,988,327**. These are different encodings, not two amounts of new data. The previous validation and test JSONL hashes match v0.10d exactly (`428c4bd1...` and `6dd8f6dc...` respectively). No checkpoint, model registry record, desktop configuration, tokenizer, or prior split was changed.

The existing frozen-tokenizer composition is 1,022,244 English and 977,140 Indonesian tokens. By genre it is 1,762,047 encyclopedic, 120,581 narrative, 58,711 Tatoeba-derived conversation-*heuristic* sentences, and 58,045 everyday statements. Encyclopedia remains **88.13%**. The Tatoeba track does not establish real multi-turn dialogue.

## Historical work and rights audit

All seven accepted sections have one work group: *Si Djamin dan Si Djohan*, the scan-linked 1918 Batavia Indonesian adaptation by Merari Siregar. The retained section revisions are 150137, 150142, 150143, 150145, 150148, 150149, and 150151. The source record is the [Indonesian Wikisource work](https://id.wikisource.org/wiki/Si_Djamin_dan_Si_Djohan), linked to the [1918 scan file](https://id.wikisource.org/wiki/Berkas:Si_Djamin_dan_si_Djohan.pdf). The rights review identifies the Indonesian edition as public domain in Indonesia and Wikisource contributors' transcription as CC BY-SA 4.0. The unnamed Dutch source was not identified or cleared for redistribution outside Indonesia. The 1918 scan itself was not downloaded or visually proofread in v0.10d; the text therefore remains local-research material rather than redistribution-ready material. The retained rights record has SHA-256 `6ef153c732fe1cfe964233ebcd6cb5f109e3a24b28ae83154bc572a23727643e`.

Original orthography is preserved. The seven sections contain old spellings such as `jang` (1,075), `itoe` (1,278), `tijada` (327), and `soedah` (193); the byte sequence `oe` occurs 7,717 times. These are diagnostic counts, not a comprehensive linguistic classification. Converting these forms into modern spelling would create a derivative text and obscure the original provenance, so no normalization was performed.

## Modern source research and acquisition outcome

The first-slice [acquisition manifest](../v10e/acquisition_manifest.json) proposed up to 12 independent Indonesian StoryWeaver work families, **10 MB transferred and 40 requests**, with at least three families reserved from training. The user approved that bounded slice. [StoryWeaver's open-content statement](https://storyweaver.org.in/en/open-content) says its story and illustration content uses CC BY 4.0, while [its attribution guidance](https://storyweaver.org.in/or/attributions) calls for title, original author, translator, illustrator, publisher, donor, and license credits as applicable. A public catalog query reported 6,774 Indonesian-language entries, which is discovery metadata, not a quality or rights-verified corpus. A single public reader response was inspected in memory and showed separate story and attribution pages. Subsequent reader requests returned **HTTP 401**, including the one bounded adapter acquisition attempt. The adapter stopped on this access denial. No authentication, proxy rotation, or alternate identity was attempted. **Zero story responses were persisted, zero works passed work-level rights review, and zero unique tokens were added.** Exploratory request and transfer totals before adapter execution were not fully journaled, so no further requests are authorized under this slice.

[Let's Read](https://www.letsreadasia.org/search/s?lId=6260074016145408&limit=20) lists Indonesian books with per-book licenses that vary: examples include [CC BY 4.0](https://www.letsreadasia.org/book/40797f85-7ac1-4bc1-a9d3-281e56564459?bookLang=6260074016145408), [CC BY-NC 4.0](https://www.letsreadasia.org/book/ikan-tipis?bookLang=6260074016145408), and [CC BY-NC-ND 4.0](https://www.letsreadasia.org/book/d8a94994-f26a-4f04-8f26-91d57c68e1e4?bookLang=6260074016145408). It was researched only; no Let's Read material was acquired or mixed under the StoryWeaver approval. Existing [Tatoeba](https://tatoeba.org/eng/downloads) sentences remain a separate attribution-bearing sentence track, not narrative holdout works.

## Independent evaluation protocol

`v10e/protocol.py` now requires a work-family ID that groups related editions, translations, and adaptations. It rejects a family that crosses new train/validation/confirmation partitions or overlaps the old corpus; it also checks exact and near text duplicates. A successful freeze writes separate JSONL partitions and SHA-256 manifest once, then `verify_frozen` detects later changes. This was tested using local synthetic fixtures only. **No real new Indonesian narrative validation or confirmation set exists yet.** Seven chapters of the same historical book cannot be split to manufacture one. The old English narrative holdouts remain frozen and separate.

The mixture manifest records A as the actual once-through v0.10d corpus. B (new contemporary narrative) is pending acquisition and rights review. C (genre-balanced) is explicitly unsupported: balancing about 1.76 million encyclopedia tokens against a tiny new story slice would require substantial repeated exposure. No mixture sampled or repeated text.

## Tokenization and CPU readiness (measured)

The v0.10c tokenizer SHA-256 is `5d6caa41314ca174a4aef07000078b94973572c198dde1177d6fdcedc105b8d7`; the v0.10d candidate is `7053aff6a7fb8c2d6b519b871e7b0fa64f8553c888f421e0fee456e1e1f533f0`. On the seven historical sections, excluding end-of-document markers, v0.10c used **70,845 tokens / 2.731 tokens per word**, and v0.10d used **54,578 / 2.104**. The corresponding packed-corpus historical delta is seven tokens greater because each section adds an end-of-document token. On the first 100 grouped Tatoeba-derived Indonesian documents, v0.10c used **1.799** and v0.10d **1.797 tokens per word**. All sampled Unicode round trips passed. This is a tokenizer efficiency comparison on existing data, not modern narrative performance.

The existing `train.bin` has 1,988,327 uint16 tokens and passed memory-mapped reading and ID-range checks. A 25,600-token cached read took 0.0062 s in the saved audit; this does not measure disk streaming at scale. Short CPU-only model checks used one 128-token window and four threads: TinyLM-5M (5,322,240 parameters) initialized in 0.118 s and had a warmed second forward pass of 0.0286 s; TinyLM-20M (20,989,440 parameters) initialized in 0.365 s and had a warmed second forward pass of 0.0825 s. Process RSS observed at each check was 266 MB and 337 MB respectively, with about 2.5 GB system RAM available. These are **forward-only** timings, not training throughput or peak optimizer RAM. The models were not trained; optimizer steps = 0.

For planning only, the earlier v0.10d three-step CPU training probes with a 50% margin estimated one pass over about two million tokens at **~11 min for 5M, ~38 min for 20M, ~61 min for 50M**. These are rough estimates on the old corpus and must be reprobed before authorizing a training study. A 20M run and any expected run beyond 15 minutes require separate approval.

## Tests and files

New code: `v10e/protocol.py`, `v10e/storyweaver.py`, `v10e/audit.py`, `v10e/readiness.py`; new tests in `v10e/tests/test_v10e.py`; acquisition and mixture manifests, saved JSON evidence, and this report. The StoryWeaver adapter permits only public StoryWeaver listing/reader URLs, caps bytes and requests, honors Retry-After, writes atomically, requires a matching hash to reuse cached responses, and stops on HTTP 401/403. It does not mark extracted text rights-approved. Ten new tests cover work-family isolation, old-work overlap, near duplicates, rights fields, freeze/tamper detection, text extraction, bounded cache reuse, HTTP 429, access denial, and host allowlisting.

Regression suites passed: TinyLM **27**, Evolution **34**, scaling/foundation/v0.10d/v0.10e **65**, desktop **20** = **146 passed**. A first TinyLM invocation used an incorrect relative interpreter path and did not run; the corrected absolute path passed. No tests failed in the final runs.

## Reproduce in Windows PowerShell

```powershell
Set-Location C:\Users\Administrator\Documents\Codex\2026-10-11\project-build-my-own-ultra-efficient\outputs\ultra-efficient-llm-lab
$tiny = (Resolve-Path '..\..\work\tinylm-venv314\Scripts\python.exe').Path
$qt = (Resolve-Path '..\..\work\desktop-venv314\Scripts\python.exe').Path
& $tiny -m experiments.evolution.foundation_v10.src.corpus verify --output experiments\evolution\foundation_v10\datasets\local-v10d-djamin-scan-v2-20261019
& $tiny -m experiments.evolution.foundation_v10.v10e.audit
& $tiny -m experiments.evolution.foundation_v10.v10e.readiness
Push-Location experiments\tinylm; & $tiny -m pytest -q tests; Pop-Location
Push-Location experiments\evolution; & $tiny -m pytest -q tests; Pop-Location
& $tiny -m pytest -q experiments\evolution\scaling_v09\tests experiments\evolution\foundation_v10\tests experiments\evolution\foundation_v10\v10d\tests experiments\evolution\foundation_v10\v10e\tests
& $qt -m unittest discover -s desktop -p 'test_*.py' -q
```

## Recommendation

Do not start v0.11 scaling training yet. The corpus is still overwhelmingly encyclopedic and lacks a meaningful independent Indonesian narrative holdout. Next, seek an explicitly approved source whose public export is reliably accessible and whose *individual works* have clear CC BY or public-domain text rights. Acquire enough unrelated works to reserve full work families for validation and confirmation, then freeze them before any model training. Keep historical spelling as a diagnostic rather than pretending it represents modern conversation. If no suitable collection is available, report the acquisition limit and train only with the present corpus under a clearly narrower research question.
