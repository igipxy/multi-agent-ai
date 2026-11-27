"""Reproducible Windows llama.cpp throughput benchmark; Python standard library only."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import threading
import time
from datetime import datetime, timezone

PROJECT = Path(__file__).resolve().parents[1]


class ProcessMemoryCounters(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_ulong),
        ("page_fault_count", ctypes.c_ulong),
        ("peak_working_set_size", ctypes.c_size_t),
        ("working_set_size", ctypes.c_size_t),
        ("quota_peak_paged_pool_usage", ctypes.c_size_t),
        ("quota_paged_pool_usage", ctypes.c_size_t),
        ("quota_peak_non_paged_pool_usage", ctypes.c_size_t),
        ("quota_non_paged_pool_usage", ctypes.c_size_t),
        ("pagefile_usage", ctypes.c_size_t),
        ("peak_pagefile_usage", ctypes.c_size_t),
    ]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def locate_bench(explicit: str | None) -> Path:
    if explicit:
        path = Path(explicit).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        return path
    found = shutil.which("llama-bench")
    if found:
        return Path(found).resolve()
    package_root = Path(os.environ["LOCALAPPDATA"]) / "Microsoft" / "WinGet" / "Packages"
    for path in package_root.glob("ggml.llamacpp*/llama-bench.exe"):
        return path.resolve()
    raise FileNotFoundError("llama-bench not found; pass --bench with its full path")


def peak_working_set(pid: int) -> int | None:
    if os.name != "nt":
        return None
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    kernel32.OpenProcess.argtypes = [ctypes.c_ulong, ctypes.c_int, ctypes.c_ulong]
    kernel32.OpenProcess.restype = ctypes.c_void_p
    kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
    psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
    handle = kernel32.OpenProcess(0x0400 | 0x0010, 0, pid)
    if not handle:
        return None
    try:
        counters = ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        ok = psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb)
        return int(counters.peak_working_set_size) if ok else None
    finally:
        kernel32.CloseHandle(handle)


def run_measured(command: list[str]) -> tuple[str, str, int, float, int | None]:
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    done = threading.Event()
    peak = [None]

    def monitor() -> None:
        while not done.is_set():
            sample = peak_working_set(process.pid)
            if sample is not None:
                peak[0] = max(peak[0] or 0, sample)
            done.wait(0.05)

    thread = threading.Thread(target=monitor, daemon=True)
    thread.start()
    started = time.perf_counter()
    try:
        stdout, stderr = process.communicate()
    finally:
        done.set()
        thread.join(timeout=1)
    return stdout, stderr, process.returncode, time.perf_counter() - started, peak[0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(PROJECT / "configs" / "phase1.json"))
    parser.add_argument("--bench", help="Full path to llama-bench.exe if it is not on PATH")
    parser.add_argument("--backend", choices=["cpu", "vulkan", "all"], default="all")
    parser.add_argument("--results", default=str(PROJECT / "results"))
    args = parser.parse_args()

    config_path = Path(args.config).resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    model = (PROJECT / config["model"]).resolve()
    if not model.is_file():
        raise FileNotFoundError(f"Model missing: {model}")
    bench = locate_bench(args.bench)
    results_dir = Path(args.results).resolve()
    results_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    model_hash = sha256(model)
    selected = config["backends"] if args.backend == "all" else {args.backend: config["backends"][args.backend]}

    for backend, gpu_layers in selected.items():
        command = [
            str(bench), "-m", str(model), "-ngl", str(gpu_layers),
            "-t", str(config["threads"]), "-p", str(config["prompt_tokens"]),
            "-n", str(config["generated_tokens"]), "-r", str(config["repetitions"]),
            "-fa", config["flash_attention"], "-o", "json",
        ]
        stdout, stderr, returncode, wall_seconds, peak_bytes = run_measured(command)
        if returncode:
            raise RuntimeError(f"{backend} benchmark failed ({returncode}):\n{stderr[-4000:]}")
        raw = json.loads(stdout)
        tests = {
            ("prompt" if row["n_prompt"] else "generation"): {
                "tokens_per_second_mean": row["avg_ts"],
                "tokens_per_second_stddev": row["stddev_ts"],
                "samples_tokens_per_second": row["samples_ts"],
            }
            for row in raw
        }
        record = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "backend_requested": backend,
            "gpu_layers_requested": gpu_layers,
            "model_path": str(model),
            "model_sha256": model_hash,
            "model_file_bytes": model.stat().st_size,
            "model_parameter_count": raw[0]["model_n_params"],
            "llama_cpp_build": raw[0]["build_number"],
            "llama_cpp_commit": raw[0]["build_commit"],
            "config": config,
            "tests": tests,
            "process_peak_working_set_bytes": peak_bytes,
            "process_wall_seconds": wall_seconds,
            "gpu_shared_memory_peak_bytes": None,
            "ttft_seconds": None,
            "model_load_seconds": None,
            "power_watts": None,
            "limitations": [
                "Peak working set is process memory, not total system RAM; mmap pages can be shared.",
                "llama-bench measures isolated prompt and decode throughput, not TTFT or model load time.",
                "GPU shared memory and power require separate measurement tools.",
            ],
            "raw": raw,
            "stderr": stderr,
        }
        destination = results_dir / f"{stamp}_{backend}.json"
        destination.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        print(f"{backend}: prompt {tests['prompt']['tokens_per_second_mean']:.1f} tok/s; "
              f"generation {tests['generation']['tokens_per_second_mean']:.1f} tok/s; "
              f"peak process working set {peak_bytes / 2**20 if peak_bytes else float('nan'):.1f} MiB")
        print(f"saved {destination}")


if __name__ == "__main__":
    main()
