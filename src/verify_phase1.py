"""Check the saved Phase 1 evidence and the exact local GGUF files."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parents[1]
RESULTS = ROOT / "results"

MODELS = {
    "Qwen3-0.6B-Q8_0.gguf": {
        "sha256": "9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031",
        "throughput": "20261011T064533Z",
        "quality": "20261011T070128Z_quality.json",
        "cpu_latency": "20261011T070446Z_cpu_latency.json",
        "vulkan_latency": "20261011T070004Z_vulkan_latency.json",
        "gpu_memory": "20261011T071008Z_gpu_memory.json",
    },
    "Qwen3-1.7B-Q4_K_M.gguf": {
        "sha256": "228fb5627f7510b8b3516cdb6435e4b0d2a2bf330fe5b0ab19284a3570a8bb1f",
        "throughput": "20261011T065541Z",
        "quality": "20261011T070206Z_quality.json",
        "cpu_latency": "20261011T070503Z_cpu_latency.json",
        "vulkan_latency": "20261011T070339Z_vulkan_latency.json",
        "gpu_memory": "20261011T070920Z_gpu_memory.json",
    },
    "Qwen3-4B-Q4_K_M.gguf": {
        "sha256": "7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5",
        "throughput": "20261011T065030Z",
        "quality": "20261011T070246Z_quality.json",
        "cpu_latency": "20261011T070523Z_cpu_latency.json",
        "vulkan_latency": "20261011T070409Z_vulkan_latency.json",
        "gpu_memory": "20261011T070848Z_gpu_memory.json",
    },
    "Qwen3.5-2B-Q4_K_M.gguf": {
        "sha256": "aaf42c8b7c3cab2bf3d69c355048d4a0ee9973d48f16c731c0520ee914699223",
        "throughput": "20261011T071338Z",
        "quality": "20261011T071435Z_quality.json",
        "cpu_latency": "20261011T071503Z_cpu_latency.json",
        "vulkan_latency": "20261011T071526Z_vulkan_latency.json",
        "gpu_memory": "20261011T071601Z_gpu_memory.json",
    },
}


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def positive(value: object) -> bool:
    return isinstance(value, (float, int)) and math.isfinite(value) and value > 0


def main() -> None:
    hardware = read_json(RESULTS / "hardware.json")
    assert hardware["cpu"]["cores"] == 8
    assert hardware["memory"]["installed_module_bytes"] == 16 * 1024**3
    expected_build = (11540, "1e6f04a75")
    for filename, entries in MODELS.items():
        model_path = WORKSPACE / "work" / "models" / filename
        assert model_path.is_file(), model_path
        assert sha256(model_path) == entries["sha256"], filename

        for backend in ("cpu", "vulkan"):
            throughput = read_json(RESULTS / f"{entries['throughput']}_{backend}.json")
            assert Path(throughput["model_path"]).name == filename
            assert throughput["model_sha256"] == entries["sha256"]
            assert (throughput["llama_cpp_build"], throughput["llama_cpp_commit"]) == expected_build
            assert throughput["backend_requested"] == backend
            assert throughput["config"]["threads"] == 8
            assert throughput["config"]["prompt_tokens"] == 512
            assert throughput["config"]["generated_tokens"] == 128
            assert throughput["config"]["repetitions"] == 3
            assert throughput["config"]["flash_attention"] == "off"
            assert throughput["gpu_layers_requested"] == (0 if backend == "cpu" else 99)
            assert positive(throughput["process_peak_working_set_bytes"])
            for kind in ("prompt", "generation"):
                measurement = throughput["tests"][kind]
                assert positive(measurement["tokens_per_second_mean"])
                assert len(measurement["samples_tokens_per_second"]) == 3
                assert all(positive(v) for v in measurement["samples_tokens_per_second"])

            latency = read_json(RESULTS / entries[f"{backend}_latency"])
            assert Path(latency["model_path"]).name == filename
            assert latency["model_sha256"] == entries["sha256"]
            assert latency["backend_requested"] == backend
            for key in ("startup_to_health_seconds", "first_request_ttft_seconds",
                        "warm_request_ttft_median_seconds", "spaced_request_ttft_median_seconds"):
                assert positive(latency[key]), (filename, backend, key)
            assert len(latency["requests"]) == 3
            assert len(latency["spaced_requests_after_3s_idle"]) == 2

        quality = read_json(RESULTS / entries["quality"])
        assert Path(quality["model_path"]).name == filename
        assert quality["model_sha256"] == entries["sha256"]
        assert quality["total"] == len(quality["items"]) == 10
        assert quality["correct"] == sum(item["correct"] for item in quality["items"])
        assert math.isclose(quality["accuracy"], quality["correct"] / 10)

        gpu = read_json(RESULTS / entries["gpu_memory"])
        assert Path(gpu["model_path"]).name == filename
        assert gpu["sample_count"] == len(gpu["samples"]) >= 2
        assert positive(gpu["windows_gpu_shared_peak_sample_bytes"])
        assert positive(gpu["windows_gpu_dedicated_peak_sample_bytes"])
        print(f"PASS {filename}: hash, CPU/Vulkan throughput, latency, quality, WDDM samples")
    print("PASS Phase 1 evidence: four GGUF files and all required result types")


if __name__ == "__main__":
    main()
