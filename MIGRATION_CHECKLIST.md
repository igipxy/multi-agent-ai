# Migration checklist

## Before transfer

- [ ] Read `MIGRATION_HANDOFF.md` and `PROJECT_MANIFEST.json`.
- [ ] Confirm the safe archive hash using `migration/SAFE_ARCHIVE_SHA256.txt`.
- [ ] Keep `data/desktop/conversations.sqlite3`, `data/desktop/settings.json`, and logs private.
- [ ] Do not attach raw/processed corpora, `.pt` checkpoints, GGUF models, virtual environments, `desktop/dist`, or caches to a hosted AI session.
- [ ] If full local continuity is required, copy large assets separately using encrypted storage and verify every copied hash.
- [ ] Preserve the original project unchanged as the source of truth.

## On the destination machine

- [ ] Extract the safe archive into a new private directory.
- [ ] Verify the archive SHA-256 before trusting its contents.
- [ ] Confirm all six migration documents are present.
- [ ] Install Python 3.14 and pinned dependencies from `DEPENDENCIES_AND_SETUP.md`.
- [ ] Install/verify llama.cpp and record its new binary version and SHA-256.
- [ ] Copy GGUF models only if local Qwen inference is needed; verify hashes.
- [ ] Copy checkpoint/dataset assets only if the next approved task requires them; verify hashes.
- [ ] Run the five test suites separately from their required working directories.
- [ ] Run v0.10 corpus and study verification commands.
- [ ] Report missing files, hash mismatches, test failures, and changed dependency availability before edits.

## AI-provider handoff

- [ ] Give the AI the safe archive or its extracted files, not screenshots or a vague summary.
- [ ] Paste the short continuation prompt from `AI_AGENT_START_HERE.md`.
- [ ] Require the AI to read the migration documents and v0.10b report first.
- [ ] Disable provider training/data retention where the provider offers that control.
- [ ] Do not paste passwords, API tokens, local chat history, private logs, or personal documents.
- [ ] Do not let the AI infer missing Git history, remote repositories, licenses, or approvals.

## v0.10c work gate

- [ ] Start with a source proposal and rights matrix, not a download.
- [ ] Prefer licensed Indonesian narrative, dialogue, and everyday prose with document-level provenance.
- [ ] Define bounded bytes/rows/time/retry/cooldown and a new output ID before network acquisition.
- [ ] Keep every new source slice separate until quality and rights review passes.
- [ ] Preserve page/revision IDs, source URLs, author/attribution information, and response hashes.
- [ ] Audit extraction damage, replacement characters, markup, repeated lines, language quality, and content mix.
- [ ] Deduplicate exactly and approximately without allowing cross-split document leakage.
- [ ] Recompute corpus/tokenizer/frozen-protocol hashes and compare them against declared identities.
- [ ] Do not run training until the user approves the corpus, protocol, estimated runtime, and resource budget.
- [ ] Do not open confirmation/test tracks during model selection.

## Promotion and desktop gate

- [ ] Treat short probes as feasibility only.
- [ ] Require predeclared validation gates and simple baselines.
- [ ] Report English and Indonesian metrics separately, plus narrative/everyday slices.
- [ ] Measure prose retention, contextual accuracy, speed, RAM, disk, and wall time separately.
- [ ] Preserve rejected candidates and their reasons in the registry.
- [ ] Require explicit user permission before research-registry promotion.
- [ ] Require separate explicit permission before changing the desktop model, checkpoint, configs, package, or shortcut.
- [ ] If desktop changes are approved, rerun unit tests, real Qwen/TinyLM switching, cancellation, history boundaries, loopback-only checks, process cleanup, and packaged GUI smoke tests.

## Completion record

- [ ] Record all changed files and new IDs.
- [ ] Record exact commands and dependency versions.
- [ ] Record hashes and sizes of new assets.
- [ ] Record license/provenance decisions and unresolved risks.
- [ ] State clearly what was implemented, tested, validated, promoted, or merely proposed.
- [ ] Leave a next-step recommendation and approval gate.
