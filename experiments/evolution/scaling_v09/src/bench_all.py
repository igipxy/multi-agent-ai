"""Isolate each CPU thread-count probe in its own process."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from .study import ROOT, atomic_json, budget, settings


def main() -> None:
    raw, _, _ = settings()
    destination = ROOT / "benchmarks" / "probes.json"
    if destination.exists():
        raise FileExistsError(destination)
    probes = []
    for name in raw["models"]:
        for threads in raw["threads"]:
            command = [sys.executable, "-m", "experiments.evolution.scaling_v09.src.study",
                       "benchmark", "--model", name, "--threads", str(threads)]
            result = subprocess.run(command, cwd=ROOT.parents[2], capture_output=True,
                                    text=True, timeout=180, check=True)
            item = json.loads(result.stdout)
            probes.append(item)
            print(f"{name} / {threads} threads: {item['median_step_seconds']:.3f} s/step; "
                  f"{item['peak_rss_bytes']/2**20:.0f} MiB peak", flush=True)
    atomic_json(destination, {"probes": probes})
    atomic_json(ROOT / "benchmarks" / "budget.json", budget(probes))


if __name__ == "__main__":
    main()
