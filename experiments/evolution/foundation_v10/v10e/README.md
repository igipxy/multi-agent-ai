# v0.10e: modern Indonesian narrative readiness

The final research corpus is `../datasets/local-v10e-letsread-v4-20261020`.
The complete report is `../reports/v10e-modern-narrative-letsread-20261020.md`.
The approved StoryWeaver reader returned HTTP 401 and was paused. Under a
separate user approval, 12 public Let's Read Indonesian book previews were
acquired within 5 MB and 40 requests. Eleven passed book-level CC BY 4.0 and
attribution review; one conflicting CC BY 4.0 IGO work was quarantined.

The final v4 split has seven complete training works, two independent narrative
validation works, and two separate narrative confirmation works. The historical
v0.10d corpus, all earlier frozen evaluations, and draft v0.10e versions v1-v3
remain unchanged. The new training addition is 3,577 tokens with the v0.10d
model tokenizer, or 3,589 with the v0.10c comparative tokenizer. This is too
small to justify extended scaling training.

The Let's Read adapter is limited to the observed public catalog and preview
endpoints. It stops on HTTP 401/403, honors Retry-After, caps bytes/requests,
writes atomically, and verifies all archived responses against
`acquisitions/letsread-20261020/verified_downloads.json`. Rights-reviewed work
records keep original authors, source-listed Indonesian contributors, publisher,
license and URLs. HTML, publisher backmatter and exercises are removed using
reviewed page boundaries. The text is mostly **Indonesian translation**, not
original Indonesian-authored prose; redistribution readiness is not claimed.

Reproduce from the repository root in PowerShell:

```powershell
$tiny = (Resolve-Path '..\..\work\tinylm-venv314\Scripts\python.exe').Path
& $tiny -m pytest -q experiments\evolution\foundation_v10\v10e\tests
& $tiny -m experiments.evolution.foundation_v10.v10e.acquire_letsread --final-review experiments\evolution\foundation_v10\v10e\acquisitions\letsread-20261020\work_review_v4.json
& $tiny -m experiments.evolution.foundation_v10.src.corpus verify --output experiments\evolution\foundation_v10\datasets\local-v10e-letsread-v4-20261020
& $tiny -m experiments.evolution.foundation_v10.v10e.readiness --corpus experiments\evolution\foundation_v10\datasets\local-v10e-letsread-v4-20261020
```

The acquisition command verifies cached files without network transfer. To
rebuild frozen splits or packed corpus files, choose **new** versioned output
names; both scripts refuse overwrite. No model training or checkpoint promotion
occurred in v0.10e. The short CPU check performs no optimizer step.
