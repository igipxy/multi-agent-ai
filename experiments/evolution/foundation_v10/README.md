# Bilingual Foundation 2.0 (v0.10)

This directory is an isolated research study. The existing `local-a` corpus,
tokenizer, frozen evaluation, and 24-step checkpoints are immutable historical
evidence. They are **smoke tests**, not trained language-model candidates.

## Data and rights

`configs/sources.json` records the two sources used in `local-a`: 2019
Wikipedia passages distributed through MIRACL, and four locally archived
Project Gutenberg books. The MIRACL dataset's Apache-2.0 label does not replace
Wikipedia's underlying text license. Preserve each Wikipedia page URL and its
attribution history. Project Gutenberg's United States copyright assessment
does not establish rights in every jurisdiction; its trademark/license terms
also matter for redistribution. FineWeb2 is not included because its ODC-By
dataset license alone does not certify rights for every crawled document.

The dataset viewer permits at most 100 rows per call and does not expose a
revision parameter for its `/rows` endpoint. Each acquisition records the
observed Hub revision and the exact output SHA-256; the API response itself is
not pinned to that revision. Use `--max-bytes` and `--request-interval` for
bounded, courteous acquisition. Failed calls leave no partial accepted file.

## Reproduction (PowerShell)

Run from the repository root. Replace `$tinyPython` only if the isolated
environment is stored elsewhere.

```powershell
$tinyPython = 'C:\Users\Administrator\Documents\Codex\2026-10-11\project-build-my-own-ultra-efficient\work\tinylm-venv314\Scripts\python.exe'
& $tinyPython -B -m experiments.evolution.foundation_v10.src.corpus verify --output experiments/evolution/foundation_v10/datasets/local-a
& $tinyPython -B -m experiments.evolution.foundation_v10.src.study verify
& $tinyPython -B -m experiments.evolution.foundation_v10.src.study count
& $tinyPython -B -m experiments.evolution.foundation_v10.src.study_b_probe verify
& $tinyPython -B -m pytest experiments/evolution/foundation_v10/tests -q -p no:cacheprovider
```

For a **new** approved source slice, choose unused output and corpus IDs. Do
not overwrite `local-a`, its tokenizer, or its checkpoints. For larger bounded
acquisition use `acquire_chunks`: it verifies completed slices on retry and
keeps them if the remote service returns a rate limit. Its response-byte cap
does not include transport headers or failed-request bodies, so leave a margin
below the user's approved transfer ceiling.

```powershell
& $tinyPython -B -m experiments.evolution.foundation_v10.src.acquire --output experiments/evolution/foundation_v10/datasets/new-miracl-slice.jsonl --rows-per-language 100 --start-offset 80000 --max-bytes 1000000 --request-interval 1
& $tinyPython -B -m experiments.evolution.foundation_v10.src.corpus prepare --output experiments/evolution/foundation_v10/datasets/local-new --extra experiments/evolution/foundation_v10/datasets/new-miracl-slice.jsonl

# Resumable alternative: rerun the same command after a temporary 429.
& $tinyPython -B -m experiments.evolution.foundation_v10.src.acquire_chunks --directory experiments/evolution/foundation_v10/datasets/new-miracl-batch --rows-per-language 1000 --start-offset 80000 --chunk-rows 100 --max-response-bytes 5000000 --request-interval 1
```

The existing `local-b-probe-20261019` is a **1.21M-token probe**, with a
separately trained tokenizer and three 24-step checkpoints. The user-approved
5M-token target remains unmet. To inspect the frozen diagnostic and raw
outputs without opening confirmation, read `evaluations/probe-b-*-10pairs.json`.
For a fresh run ID, the bounded training form is:

```powershell
& $tinyPython -B -m experiments.evolution.foundation_v10.src.study_b_probe benchmark --model 5m --threads 16
& $tinyPython -B -m experiments.evolution.foundation_v10.src.study_b_probe train --model 5m --run-id v10-foundation-20261019-b-probe-example-5m
```

Each new run ID creates its own checkpoint directory. The three saved probe
runs already exist; rerunning their IDs is deliberately rejected. The
`src/inference.py` adapter verifies v0.10 study checkpoint identities before
using TinyLM's original generation implementation.

Acquisition requires network access; all tokenizer training, model training,
evaluation, and inference remain local. Only train a new model with the new
tokenizer. Earlier checkpoint embeddings correspond to different token IDs.

## Study rule

The sealed confirmation set remains unopened. Compare models on the same
training corpus, tokenizer, token order, context length, and validation
protocol. Keep equal-token and estimated equal-FLOP comparisons separate.
No research checkpoint changes the Ultralocal AI desktop selection.

## v0.10b corpus readiness (2026-10-19)

See `reports/v10b-corpus-readiness-20261019.md` for source rights, measured
counts, hashes, test results, CPU probes, and explicit limitations. The
recommended **research data candidate** is `datasets/local-e-book-holdout-20261019`:
1,806,824 unique training tokens, 56.1% English and 43.9% Indonesian. Entire
Gutenberg books are held out for validation and test. The 5M corpus target and
Indonesian narrative coverage are still missing. No new model was trained or
promoted in v0.10b.

`src/acquire.py` and `src/acquire_chunks.py` now support bounded retries,
Retry-After, timeouts, atomic manifests, and recovery of completed verified
slices. Interrupted local files are retained with `.interrupted` suffixes.
`src/acquire_wikibooks.py` can preserve a separate revision-attributed
Wikibooks sample; the partial 2026-10-19 Indonesian educational sample was
not merged after Wikimedia rate limiting. Respect any remote cooldown before
resuming acquisition. The Wikimedia API category limit also needs a more
balanced category plan before another bilingual pull.

Run the new offline checks from the repository root using the isolated TinyLM
Python environment defined above:

```powershell
& $tinyPython -m experiments.evolution.foundation_v10.src.corpus verify --output experiments/evolution/foundation_v10/datasets/local-e-book-holdout-20261019
& $tinyPython -m pytest -q experiments/evolution/foundation_v10/tests
```

The frozen validation reference is
`datasets/frozen-e-book-holdout-20261019.json`: 40,000 selection tokens per
language and 30,000 separate confirmation tokens per language. Keep the
confirmation text and historical contextual benchmarks sealed until the
training protocol and candidate selection are fixed. The candidate tokenizer
is incompatible with all older checkpoint embeddings.

## v0.10c bounded Indonesian everyday-language improvement (2026-10-19)

See `reports/v10c-corpus-readiness-20261019.md`. The valid candidate is
`datasets/local-v10c-tatoeba-fullbase-20261019`: 1,928,532 unique training
tokens, 53.0% English and 47.0% Indonesian. It adds a named-contributor,
pre-2020 Indonesian Tatoeba slice under CC BY 2.0 FR with sentence-level
attribution and contributor-grouped splits. The new conversation/everyday
tracks total about 6.1% of training tokens; Indonesian narrative is still
absent and the 5M target remains open.

The similarly named `local-v10c-tatoeba-pre2020-20261019` is a retained
diagnostic build that accidentally replaced, rather than extended, the v0.10b
MIRACL expansion. It has only 1,003,958 training tokens and must not be used.
No model was trained or promoted in v0.10c.

```powershell
$tinyPython = 'C:\Users\Administrator\Documents\Codex\2026-10-11\project-build-my-own-ultra-efficient\work\tinylm-venv314\Scripts\python.exe'
& $tinyPython -B -m experiments.evolution.foundation_v10.src.corpus verify --output experiments/evolution/foundation_v10/datasets/local-v10c-tatoeba-fullbase-20261019
& $tinyPython -B -m pytest -q experiments/evolution/foundation_v10/tests -p no:cacheprovider
```
