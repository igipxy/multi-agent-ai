# TinyLM v0.9 scaling study

All three models use the existing decoder-only Transformer and the same v0.3 train-only 8,192-token byte BPE. The 5M model here is **randomly initialized**; the previously trained v0.3 5M checkpoint is only a historical reference. No desktop configuration is modified.

The existing 2019 Wikipedia English/Indonesian article corpus is used for the first controlled study. Its provenance and license are documented in `../../tinylm/docs/V03.md` and the processed-data manifest. Its predominantly encyclopedic style limits conclusions about everyday conversation. No new material is downloaded, no teacher text is used, and no corpus expansion is claimed. The same source article split and tokenizer are reused for every arm.

See `reports/` for measured outcomes, `benchmarks/` for resource probes, and `datasets/frozen.json` for immutable source and evaluation hashes. Research checkpoints remain inside `checkpoints/`.

## Reproduce in PowerShell

Run from the lab root. The `freeze` and `freeze-schedule` commands create immutable versioned files and intentionally fail if the existing v0.9 files are present. To repeat the entire study, copy this folder under a new version and update the ID in `configs/study.yaml` before freezing data.

```powershell
$py = '..\..\work\tinylm-venv314\Scripts\python.exe'
& $py -m experiments.evolution.scaling_v09.src.study count
& $py -m pytest experiments/evolution/scaling_v09/tests -q
& $py -m experiments.evolution.scaling_v09.src.bench_all
& $py -m experiments.evolution.scaling_v09.src.study train-equal --model 5m --threads 16 --run-id v09-scaling-20261015-a-balanced-5m
& $py -m experiments.evolution.scaling_v09.src.study train-equal --model 20m --threads 8 --run-id v09-scaling-20261015-a-balanced-20m
& $py -m experiments.evolution.scaling_v09.src.study train-equal --model 50m --threads 16 --run-id v09-scaling-20261015-a-balanced-50m
& $py -m experiments.evolution.scaling_v09.src.evaluate validation --model 5m
& $py -m experiments.evolution.scaling_v09.src.evaluate validation --model 20m
& $py -m experiments.evolution.scaling_v09.src.evaluate validation --model 50m
& $py -m experiments.evolution.scaling_v09.src.select
& $py -m experiments.evolution.scaling_v09.src.evaluate prose-test --model 5m
& $py -m experiments.evolution.scaling_v09.src.evaluate prose-test --model 20m
& $py -m experiments.evolution.scaling_v09.src.evaluate prose-test --model 50m
```

The commands after `count` are records of the completed run. Reissuing them against the current version is blocked to protect existing artifacts. The runner checks process RAM, available system RAM, disk space, and elapsed time each step. A partial run is saved as partial and is ineligible for model selection. The experiment did not open contextual confirmation or change the desktop model.

For an interrupted **new** run, use the checkpoint in that run's `latest.json` with `--resume-checkpoint` and the same model, thread count, and run ID. The loader requires exact configuration, tokenizer, corpus, and frozen-schedule hashes. It restores model, optimizer, scheduler and RNG state, and archives the partial summary before updating it. A completed run cannot be resumed.
