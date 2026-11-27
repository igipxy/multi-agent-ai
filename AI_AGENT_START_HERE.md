# AI agent: start here

## Required reading order

1. `MIGRATION_HANDOFF.md`
2. `PROJECT_MANIFEST.json`
3. `EXPERIMENT_LEDGER.md`
4. `DEPENDENCIES_AND_SETUP.md`
5. `MIGRATION_CHECKLIST.md`
6. `experiments/evolution/foundation_v10/reports/v10b-corpus-readiness-20261019.md`

Do not begin by training. First verify paths and hashes, run offline tests, and report missing assets.

## Current objective

Plan and, only after explicit approval, implement **v0.10c Indonesian narrative/everyday-language corpus expansion and quality/rights audit**. The current v0.10b training corpus has 1,806,824 unique tokens, remains below the 5M target, and lacks Indonesian narrative and natural conversation. Keep new sources separate until page/document rights, attribution, authorship uncertainty, language quality, deduplication, grouping, and split leakage are reviewed.

Do not promote a model, change desktop defaults, open frozen confirmation tracks, run long training, or download a large corpus without explicit permission.

## Copyable continuation prompt

```text
Continue the Ultra-Efficient LLM Lab / Ultralocal AI project from the attached migration kit. Work provider-neutrally and locally. Read AI_AGENT_START_HERE.md, MIGRATION_HANDOFF.md, PROJECT_MANIFEST.json, DEPENDENCIES_AND_SETUP.md, EXPERIMENT_LEDGER.md, MIGRATION_CHECKLIST.md, and the v0.10b readiness report before changing anything.

First, audit the extracted files and verify the documented hashes and paths. Report any missing or mismatched asset; do not invent Git history or unavailable files. Do not upload or expose model weights, datasets, local chat history, logs, secrets, or personal material.

The next task is v0.10c: design a bounded expansion of licensed Indonesian narrative and everyday-language text, with source-by-source rights and attribution review, human-authorship uncertainty, language/encoding quality checks, exact and near deduplication, document/conversation-level split grouping, and preserved frozen validation/confirmation discipline. Keep any new acquisition separate until approved and audited. Do not run training, open sealed confirmation data, promote any checkpoint, or change the PySide/Qt desktop app or Qwen/llama.cpp/Vulkan defaults without my explicit permission.

Preserve existing data and use new versioned output IDs. At the end, show evidence, exact commands, changed files, hashes, remaining risks, and the next approval gate.
```

## Tool-specific entry

### Claude Code

Extract the safe archive into a private local folder, open a terminal in that folder, then start Claude Code and paste the continuation prompt. Give it the actual files, not the large weights or raw corpora. If full local verification is needed, point Claude Code at the original project path rather than uploading assets.

### Gemini CLI

Extract locally, run Gemini CLI from the extracted root, and paste the same prompt. Keep provider data-sharing settings conservative. Do not attach `work/models`, checkpoint directories, `data/desktop`, or raw/processed dataset content to a hosted session.

### Other coding AI or local model

Open the extracted directory as the workspace and paste the same prompt. A capable agent needs filesystem and terminal access for hash/path/test verification; a chat-only model should be limited to reviewing the supplied documentation.

### If the AI can access the original machine

Use the real project path:

`C:\Users\Administrator\Documents\Codex\2026-10-11\project-build-my-own-ultra-efficient\outputs\ultra-efficient-llm-lab`

Tell the agent to keep writes inside this project, use new versioned output names, and avoid the private/excluded paths documented in the manifest.

## First safe commands

These are read-only/offline checks, not training:

```powershell
$repo = 'C:\Users\Administrator\Documents\Codex\2026-10-11\project-build-my-own-ultra-efficient\outputs\ultra-efficient-llm-lab'
Set-Location $repo
Get-FileHash .\experiments\evolution\foundation_v10\datasets\local-e-book-holdout-20261019\manifest.json -Algorithm SHA256
Get-FileHash .\experiments\evolution\foundation_v10\datasets\local-e-book-holdout-20261019\tokenizer.json -Algorithm SHA256
Get-FileHash .\experiments\evolution\foundation_v10\datasets\frozen-e-book-holdout-20261019.json -Algorithm SHA256
```

Expected hashes are in `MIGRATION_HANDOFF.md` and `PROJECT_MANIFEST.json`.
