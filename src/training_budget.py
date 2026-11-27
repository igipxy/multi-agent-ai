"""Compute optimistic storage floors before attempting adapter training."""

from __future__ import annotations

import json
from pathlib import Path

from benchmark import PROJECT


def gib(count: int | float) -> float:
    return count / 1024**3


def main() -> None:
    hardware = json.loads((PROJECT / "results" / "hardware.json").read_text(encoding="utf-8"))
    baseline = json.loads((PROJECT / "results" / "20261011T071338Z_vulkan.json").read_text(encoding="utf-8"))
    parameters = baseline["model_parameter_count"]
    usable = hardware["memory"]["usable_bytes"]
    gguf = baseline["model_file_bytes"]
    print(f"Parameters: {parameters:,}")
    print(f"Windows usable physical RAM: {gib(usable):.2f} GiB")
    print(f"Existing GGUF Q4 file: {gib(gguf):.2f} GiB (inference format, not training weights)")
    print(f"FP32 base-weight floor: {gib(parameters * 4):.2f} GiB")
    print(f"BF16/FP16 base-weight floor: {gib(parameters * 2):.2f} GiB")
    print(f"Ideal 4-bit weight floor: {gib(parameters / 2):.2f} GiB (excludes scales/metadata)")
    print(f"Full FP32 AdamW floor: {gib(parameters * (4 + 4 + 8)):.2f} GiB "
          "(weights + gradients + two optimizer moments; excludes activations)")
    print(f"Remaining RAM after FP32 frozen base only: {gib(usable - parameters * 4):.2f} GiB "
          "for Windows, activations, adapter, runtime, and other processes")


if __name__ == "__main__":
    main()
