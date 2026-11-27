# Ultralocal Evolution v0.10d: scan-backed Indonesian narrative substitute

Date: 2026-10-19. Status: **bounded substitute acquired, verified, and added to a new corpus version; no training or promotion**.

## Decision and preservation

The previously acquired *Azab dan Sengsara* transcription stays quarantined as documented in [the initial v0.10d report](v10d-indonesian-narrative-20261019.md). Its ambiguous later-edition provenance was not waived. The user authorized a substitute within the same 10,000,000-byte / 40-request cap. The modern-spelling [*Student Hidjo* Wikisource text](https://id.wikisource.org/wiki/Student_Hidjo) was **not** imported because its transcription was not tied to a specific original edition. Instead, this slice uses the original-spelling, scan-linked 1918 Indonesian adaptation [*Si Djamin dan Si Djohan*](https://id.wikisource.org/wiki/Si_Djamin_dan_Si_Djohan) by Merari Siregar. The [Wikisource file record](https://id.wikisource.org/wiki/Berkas:Si_Djamin_dan_si_Djohan.pdf) identifies the 1918 scan and marks it public domain in Indonesia. The [author page](https://id.wikisource.org/wiki/Pengarang:Merari_Siregar) records his 1941 death. The transcription has Wikisource contributor CC BY-SA 4.0 attribution requirements. The work says it adapts an unnamed Dutch story; that source and rights outside Indonesia are **not** independently cleared for redistribution. The imported text is limited to local research, with per-section revision URLs and a change notice.

The original v0.10c corpus, quarantined Azab candidate, earlier checkpoints, frozen tests, registry, tokenizer, and Ultralocal AI desktop files remain intact. The final new corpus is `datasets/local-v10d-djamin-scan-v2-20261019` and uses a **new candidate tokenizer**. Its v1 predecessor is marked `DO_NOT_TRAIN.txt` because a provenance field overstated direct visual scan comparison; v2 corrects that field without changing the text. No previous model checkpoint is compatible with its token IDs. No training, model selection, or desktop change occurred.

## Acquisition and verification (measured)

The first quarantined slice consumed 18 requests and 586,776 bytes. The substitute consumed 14 discovery/pinned requests and seven rendered-transclusion requests; one additional rendered request returned HTTP 429 and was counted. **Cumulative: 40/40 requests and 869,948/10,000,000 transferred bytes**. Acquisition is closed under this approval. The response to the 429 was paused, then the final permitted request succeeded; no proxy or identity rotation was used. The 1918 PDF scan itself was not downloaded (its file record lists about 6 MB). All seven section revision IDs, raw and rendered hashes, and the one failed attempt are saved under `v10d/raw/` and the acquisition manifests.

The section Wikitext only contains `<pages>` transclusion references, so the pipeline acquired the official MediaWiki **rendered** form pinned to each revision. `extract_rendered.py` extracts narrative paragraphs, excluding navigation and page markers. Seven of seven sections passed rights-field validation, Indonesian language/Unicode checks, length/repetition checks, exact and near-document deduplication, and exact/near paragraph overlap checks against all v0.10c splits. Rejected sections: **0**. The seven sections contribute 191,644 characters and 25,942 whitespace-delimited words after extraction. Spot checks of the beginning/middle of sections 1, 4, and 7 found old spelling and dialogue, with some transcription/OCR typos. Actual U+FFFD replacement characters: **0 in all seven sections**; terminal rendering artifacts are not corpus bytes. This is historical Malay/Indonesian spelling, not modern conversational text.

The complete work has one group ID, predetermined by the existing split seed (`1010`) to training. All seven sections are in train. The previous 881 validation and 449 test JSONL hashes are identical; no existing training document changed. **There is still no independent Indonesian narrative validation or test work**, so this slice alone is insufficient for genre-specific model selection.

## Corpus and tokenizer (measured)

| Measure | Value |
| --- | ---: |
| v0.10c valid unique training tokens | 1,928,532 |
| New unique tokens under the frozen v0.10c tokenizer | **70,852** |
| New corpus total under the frozen v0.10c tokenizer | **1,999,384** |
| New corpus total under its own candidate tokenizer | 1,988,327 |
| Remaining shortfall to 5M, comparable old-tokenizer count | 3,000,616 |
| Language distribution, frozen-tokenizer count | 51.13% English / 48.87% Indonesian |
| Genre distribution, frozen-tokenizer count | 88.13% encyclopedic / 6.03% narrative / 2.94% conversation heuristic / 2.90% everyday statements |

The v0.10c tokenizer SHA-256 is `5d6caa41314ca174a4aef07000078b94973572c198dde1177d6fdcedc105b8d7`; the separately trained v0.10d candidate is `7053aff6a7fb8c2d6b519b871e7b0fa64f8553c888f421e0fee456e1e1f533f0`. On this old-spelling work, v0.10c used 2.731 tokens/word (0.370 tokens/character), while the candidate used 2.104 tokens/word (0.285 tokens/character). These are corpus-specific tokenizer measurements, not proof of better language modeling. The candidate tokenizer must accompany randomly initialized model weights. The original validation and confirmation sets are unchanged; loss across tokenizers requires qualification. The Tatoeba-derived “conversation” category remains isolated sentence material rather than verified dialogue.

Key hashes: v0.10c manifest `c2397f659aba06ad7e57babcdfca2113ec842972e7c4be823afd2aba3320c7ee`; final v2 corpus manifest `f36bf43e1254ed11b38e5d487057b7c6f9c9c6981125d9866d161ba43a91caaa`; verified substitute JSONL `a4fa55758630ff794198422a1edc3a951c095cef68cf7121789afeed9e22d25f`. Per-file hashes and attribution are retained in `v10d/` and the corpus manifest. `v10d/mixture_manifest-djamin-v2-20261019.json` records once-through variants A (v0.10c) and B (v0.10d); it does not sample or repeat text.

## Readiness and resource estimates

The final v2 packed train file passed manifest/tokenizer verification and a memory-mapped 25,600-token read: **0.000558 s, 45.90 million sampled tokens/s, 225 MB process RSS**. An earlier run on the identical packed token bytes took 0.001557 s (16.44 million sampled tokens/s), showing that this tiny cached probe is variable. It is data-read evidence, not optimizer throughput. Available system RAM was **2.89 GB** on the v2 run. A fresh optimizer or forward/backward benchmark was not run under this memory pressure; the prior guarded probe had already stopped near 2.55 GB available. This work does not claim a new training-speed measurement.

For *one pass* over about 2 million tokens, earlier v0.10b three-step throughput projections with a 50% timing margin imply about **11 minutes (5M), 38 minutes (20M), and 61 minutes (50M)**. These are rough **estimates**, not measurements on the new corpus. Prior short-probe peak RSS estimates were approximately 0.56/0.82/1.36 GB by model size; free-system-memory checks remain mandatory. The 20M and 50M runs exceed the 15-minute approval threshold. A 5M run may also cross it if the laptop is thermally constrained. No model run has been authorized or started here.

## Tests

The final regression suites passed from their expected directories: TinyLM **27**, Evolution **34**, scaling/foundation/v0.10d **55**, desktop **20**; **136 passed**. The v0.10d suite alone passed 15 tests before the final mixture test was added and is covered by the 55-test combined suite. An initial combined invocation failed at collection because older suites use different local `src` import roots. Desktop `pytest` in the TinyLM environment failed because that environment lacks PySide6; the desktop suite passed with `unittest` in its existing Qt environment. Neither failure indicates a code regression.

## Reproduce on Windows PowerShell

```powershell
Set-Location C:\Users\Administrator\Documents\Codex\2026-10-11\project-build-my-own-ultra-efficient\outputs\ultra-efficient-llm-lab
$tiny = (Resolve-Path '..\..\work\tinylm-venv314\Scripts\python.exe').Path
$qt = (Resolve-Path '..\..\work\desktop-venv314\Scripts\python.exe').Path
& $tiny -m experiments.evolution.foundation_v10.src.corpus verify --output experiments\evolution\foundation_v10\datasets\local-v10d-djamin-scan-v2-20261019
Push-Location experiments\tinylm; & $tiny -m pytest -q tests; Pop-Location
Push-Location experiments\evolution; & $tiny -m pytest -q tests; Pop-Location
& $tiny -m pytest -q experiments\evolution\scaling_v09\tests experiments\evolution\foundation_v10\tests experiments\evolution\foundation_v10\v10d\tests
& $qt -m unittest discover -s desktop -p 'test_*.py' -q
```

The approved 40-request acquisition is exhausted; the cached, hash-checked responses are the reproduction source. Do **not** rerun acquisition against the network or incorporate the quarantined Azab candidate. `v10d/extract_rendered.py` and the verifier can be run on cached responses in a *new versioned output directory*; existing outputs deliberately refuse overwrite.

## Recommendation

Preserve both v0.10c and v0.10d as research corpora. Obtain a separate rights-verified Indonesian narrative work for an independent validation/test holdout, preferably in contemporary spelling, before any 5M/20M architecture-selection study. This 70,852-token historical narrative addition improves genre coverage modestly but leaves the corpus far below 5M and overwhelmingly encyclopedic. Training a longer model solely to reach a token target would not resolve that design gap.
