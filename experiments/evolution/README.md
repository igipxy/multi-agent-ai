# Ultralocal Evolution v0.5

The v0.6 grounded-context experiment is implemented in `src/v06_*.py` and documented in `docs/V06_PROTOCOL.md`. It uses versioned v0.6 directories and leaves the v0.5 cycle untouched.

The v0.7 question-aware grounding experiment is implemented in `src/v07_*.py` and documented in `docs/V07_PROTOCOL.md`. Its frozen question-switch and retention-first selection rules are independent of the desktop application.

The v0.8 paired contrastive experiment is implemented in `src/v08_*.py` and documented in `docs/V08_PROTOCOL.md`. It preserves paired supervision during prose replay and evaluates free generation separately from answer ranking.

One explicit, bounded local teacher–student research cycle. Qwen3.5 2B proposes examples through an owned llama.cpp process bound to `127.0.0.1`; Python rules accept only schema-correct, fact-preserving examples in a reviewed grammar. TinyLM-5M starts from the preserved v0.3 foundation checkpoint. The desktop application and its default model are not changed.

## Run on this Windows installation

From this directory in PowerShell:

```powershell
$py = 'C:\Users\Administrator\Documents\Codex\2026-10-11\project-build-my-own-ultra-efficient\work\tinylm-venv314\Scripts\python.exe'
& $py -m pytest tests -q
& $py -m src.evolution
```

The second command runs **one** cycle under the bounds in `configs/student.yaml` and `configs/experiment.yaml`. A cycle ID cannot be rerun. To run another experiment, review and change the ID, seeds, thresholds and settings first. No recurring job is installed. `--resume` is limited to a hash-matched interrupted training stage.

The raw generated/verified/rejected rows, model evaluations, training logs, controller state, checkpoint, decision and registry are stored under this directory. `datasets/generated`, `datasets/verified`, `datasets/rejected`, `datasets/manifests`, `experiments`, `registry`, and `reports` contain experiment artifacts; keep private data and checkpoints out of version control.

## Limits

This is a narrowly controlled contextual task pilot. The teacher is not an oracle, and arbitrary teacher paraphrases are quarantined rather than accepted automatically. Evaluation questions are frozen separately from training. General text loss and strict short-answer accuracy are different metrics. Research registry promotion never deploys a checkpoint to the desktop application.

See `docs/ARCHITECTURE.md`, `docs/DATA_VERIFICATION.md`, `docs/TRAINING_LOOP.md`, `docs/EVALUATION.md`, and `docs/ROADMAP.md`.
