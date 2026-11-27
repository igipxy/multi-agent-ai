# Dependencies and reproducible Windows setup

## Verified target platform

- Windows 11 Pro 64-bit, build `10.0.26100` in the saved hardware capture.
- Axioo HYPE 7 AMD X8; AMD Ryzen 7 6800H, 8 cores / 16 logical processors.
- 16 GiB installed RAM; about 13.75 GiB usable in the capture.
- AMD Radeon integrated graphics, 2 GiB reported adapter allocation; Vulkan 1.4 enumeration succeeded.
- CPU-only PyTorch training. Do not assume ROCm support for Radeon 680M.
- llama.cpp Vulkan for Qwen inference.

The v0.10 short probes stayed below a configured 8 GiB process limit: about 562 MB / 819 MB / 1,364 MB peak RSS for 5M / 20M / 50M. Four optimizer steps do not prove long-run thermal or memory stability.

## Pinned Python packages

TinyLM runtime (`experiments/tinylm/requirements.txt`):

```text
torch==2.13.0
numpy==2.5.1
tokenizers==0.23.3
PyYAML==6.0.3
psutil==7.2.2
pytest==9.1.1
```

Desktop build (`desktop/build-requirements.txt`):

```text
PySide6-Essentials==6.12.0
pyinstaller==6.19.0
pillow==11.3.0
```

The saved project states Python 3.14 and llama.cpp WinGet build b11540 / commit `1e6f04a75`. This sandbox could not launch the existing virtual environments or hash the WinGet binary, so reinstall from the pinned files and verify versions on the destination.

## Workspace layout

Expected parent layout:

```text
project-build-my-own-ultra-efficient/
  outputs/ultra-efficient-llm-lab/   # this project
  work/models/                        # external GGUF files
  work/tinylm-venv314/                # CPU TinyLM environment
  work/desktop-venv314/               # Qt/PyInstaller environment
```

Do not move only `desktop/dist`: TinyLM also needs its Python runtime, checkpoint, source worker, tokenizer, manifest, and packed files. Qwen needs the external GGUF files and installed llama.cpp.

## Clean setup commands

Run from the parent workspace directory in PowerShell. These commands install dependencies; they do not train.

```powershell
$workspace = 'C:\Users\Administrator\Documents\Codex\2026-10-11\project-build-my-own-ultra-efficient'
Set-Location $workspace

winget install --id ggml.llamacpp --exact --accept-source-agreements --accept-package-agreements

py -3.14 -m venv .\work\tinylm-venv314
& .\work\tinylm-venv314\Scripts\python.exe -m pip install --upgrade pip
& .\work\tinylm-venv314\Scripts\python.exe -m pip install -r .\outputs\ultra-efficient-llm-lab\experiments\tinylm\requirements.txt

py -3.14 -m venv .\work\desktop-venv314
& .\work\desktop-venv314\Scripts\python.exe -m pip install --upgrade pip
& .\work\desktop-venv314\Scripts\python.exe -m pip install -r .\outputs\ultra-efficient-llm-lab\desktop\build-requirements.txt
```

For an offline TinyLM install, use the existing helper with a trusted wheelhouse:

```powershell
Set-Location .\outputs\ultra-efficient-llm-lab
& .\desktop\install_tinylm_runtime.ps1 -Wheelhouse 'D:\trusted-wheelhouse'
```

## Model acquisition and verification

The existing four GGUF files and hashes are in `PROJECT_MANIFEST.json`. Prefer copying them from the trusted local workspace and verifying hashes. If redownloading is necessary, review the configured publisher URLs first:

```powershell
Set-Location $workspace
& .\outputs\ultra-efficient-llm-lab\src\download_models.ps1 -Include1_7B -Include4B -IncludeHybrid2B
```

This is a multi-gigabyte network operation. Obtain user approval before running it. Never upload these GGUFs to an AI provider merely to continue coding.

## Offline test commands

The suites have different import roots; run them separately. These do not train or download data.

```powershell
$repo = Join-Path $workspace 'outputs\ultra-efficient-llm-lab'
$tinyPy = Join-Path $workspace 'work\tinylm-venv314\Scripts\python.exe'
$desktopPy = Join-Path $workspace 'work\desktop-venv314\Scripts\python.exe'

Set-Location (Join-Path $repo 'experiments\tinylm')
& $tinyPy -B -m unittest discover -s tests -v

Set-Location (Join-Path $repo 'experiments\evolution')
& $tinyPy -B -m pytest -q tests -p no:cacheprovider

Set-Location (Join-Path $repo 'experiments\evolution\scaling_v09')
& $tinyPy -B -m pytest -q tests -p no:cacheprovider

Set-Location $repo
& $tinyPy -B -m pytest -q experiments\evolution\foundation_v10\tests -p no:cacheprovider
& $desktopPy -B -m unittest discover -s desktop -p 'test_*.py' -v
```

The v0.10b report records 27 TinyLM + 34 Evolution + 10 v0.9 + 24 v0.10 + 20 desktop = 115 passing tests. Treat that as historical evidence until the destination reruns them.

## Data integrity checks

```powershell
Set-Location $repo
& $tinyPy -B -m experiments.evolution.foundation_v10.src.corpus verify --output experiments/evolution/foundation_v10/datasets/local-e-book-holdout-20261019
& $tinyPy -B -m experiments.evolution.foundation_v10.src.study verify
& $tinyPy -B -m experiments.evolution.foundation_v10.src.study count
```

Do not run any `train`, `benchmark` that writes checkpoints, acquisition command, or desktop deployment step as part of migration verification.

## Desktop build and runtime

Build only if requested:

```powershell
Set-Location $repo
& .\desktop\build.ps1
```

Runtime defaults: loopback `127.0.0.1:18080`, 8 CPU threads, context 2048, Vulkan layers 99, flash attention off, one slot, prompt cache off. Qwen3.5 uses `enable_thinking=false`; Qwen3 4B retains its `/no_think` suffix behavior. Do not normalize these two request formats into one without compatibility testing.

## Hardware guidance

- Minimum practical migration/inspection: 16 GiB RAM, modern 64-bit CPU, and enough storage for about 6 GB project artifacts plus 5.5 GB external GGUFs and temporary build space.
- Training stays CPU FP32 unless a separately supported backend is proven.
- Keep at least 2 GiB free disk and 2 GiB available RAM, matching study guards; more headroom is preferable.
- Plug in the laptop, control background load, and record thermals/order for performance comparisons.
- Long-run approval threshold in the study is 15 minutes per run. The v0.10b estimates for equal 1.5M tokens were about 496 s / 1,690 s / 2,752 s for 5M / 20M / 50M with margin; estimates are not completed runs.
