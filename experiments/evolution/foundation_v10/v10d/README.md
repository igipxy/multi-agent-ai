# v0.10d Indonesian narrative pipeline

Status: first Azab acquisition **quarantined** after edition-rights review;
the approved scan-backed substitute *Si Djamin dan Si Djohan* was acquired,
verified, and added as a separate local-research corpus. See
`../reports/v10d-indonesian-narrative-20261019.md` for the quarantined first
slice and `../reports/v10d-substitute-scan-20261019.md` for the accepted
substitute. The Azab candidate retains its `DO_NOT_TRAIN.txt` marker.
No model training, checkpoint promotion, or desktop change occurred. The
approved 40-request acquisition cap is exhausted.
The final substitute corpus is `../datasets/local-v10d-djamin-scan-v2-20261019`.
Its v1 predecessor is marked `DO_NOT_TRAIN.txt` after a provenance-field
correction; text and token contents are unchanged. The separate v2 tokenizer
cannot be used with an older checkpoint.

`acquisition_manifest.json` gives the proposed first slice. `acquire.py` is a
bounded, resumable HTTPS downloader restricted to the Indonesian Wikisource
MediaWiki API. It does not select works or grant license approval. `ingest.py`
validates local JSONL records against per-work rights evidence and all three
v0.10c document splits. It writes a new verified slice, never edits the base.

After source acquisition is approved, every selected chapter must have a
revision-pinned API request and a work-level rights record before import. A
corpus build will use the existing builder with the previous MIRACL and Tatoeba
extras plus the new verified slice; it must use a new corpus ID. The v0.10c
tokenizer remains the accounting baseline. Any newly trained tokenizer remains
an independent candidate and requires fresh model weights. The proposed
`Sengsara Membawa Nikmat` 1972 source was not acquired because the available
page is a scan index rather than a chapter-level transcription.

Local tests (no network):

```powershell
Set-Location C:\Users\Administrator\Documents\Codex\2026-10-11\project-build-my-own-ultra-efficient\outputs\ultra-efficient-llm-lab
& ..\..\work\tinylm-venv314\Scripts\python.exe -m pytest -q experiments\evolution\foundation_v10\v10d\tests
```
