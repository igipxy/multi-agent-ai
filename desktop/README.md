# Ultralocal AI for Windows

**Status, 12 October 2026:** the native app, packaged executable, desktop shortcut, live Vulkan chat, 2B to 4B model switch, TinyLM experimental CPU inference, local history, streaming controls, and owned-process cleanup have been tested on this Windows 11 machine. This is an application milestone; TinyLM remains a short-run research checkpoint. The Phase 2.1 behavioral evaluation gate remains open.

## Open it

Double-click **Ultralocal AI** on the Windows desktop. The shortcut points to `desktop/dist/Ultralocal AI/Ultralocal AI.exe`. The executable opens the GUI, starts the installed `llama-server.exe` on `127.0.0.1:18080`, loads the Qwen3.5 2B Q4 GGUF from `../../work/models/`, and enables Send when `/health` reports ready. Keep the complete `dist/Ultralocal AI` directory together; the `.exe` needs its `_internal` files. Python and PowerShell are not needed for normal use.

The application still uses the existing local GGUF files and installed llama.cpp executable. It does not embed another inference engine or copy the model weights into the package. If either is missing, the GUI shows an error. The 4B model is available in the model dropdown; additional `.gguf` files placed in `../../work/models/` appear there on the next launch. Switching an app-owned model restarts its single server and keeps conversation history. An attached preexisting server is never terminated by this app, so switch its model outside the app or stop it yourself first.

## What is in the interface

- Sidebar: New chat, search saved conversation text/titles, reopen chats, and right-click a chat to rename, export JSON/Markdown, or delete it.
- Chat: streamed replies, readable Markdown, fenced code blocks, Copy and Copy code, Regenerate, Stop, status/progress and error dialogs.
- Settings: local persona JSON, editable system prompt, personality, language, temperature, top-p, top-k, seed, maximum tokens, context length, CPU threads, GPU offload, history saving, and server diagnostics saving.
- Dark/light theme. Enter sends; Shift+Enter inserts a line break; Ctrl+N starts a chat; Ctrl+, opens settings; Escape stops generation.

## TinyLM-1M Experimental

Choose **TinyLM-1M Experimental** in the model dropdown. The app loads the locally trained checkpoint at `experiments/tinylm/results/runs/alice-smoke-audit-20261012/step_000060.pt` in a separate owned CPU subprocess. It validates the checkpoint against the tokenizer and dataset manifest, streams complete Unicode characters, supports Stop, and releases the process when you return to Qwen or close the app. Qwen still uses the original llama.cpp Vulkan server and request settings. Switching across TinyLM and Qwen starts a fresh conversation while preserving previous saved chats. You can reopen a chat made with the other backend to read it; the app asks you to switch back before sending into that chat.

This 60-step checkpoint is a **raw text continuation experiment**, not an instruction-tuned assistant. It continues only the latest user message. System prompt, persona, top-p, and older conversation messages do not condition TinyLM. Its actual context is **128 tokens**; the adapter reserves the configured TinyLM output limit (default **32**) and keeps the newest prompt tokens that fit. The status line reports any trimming. Temperature, top-k, seed, and the separate **TinyLM output tokens** setting apply. The model may produce incoherent text; invalid generated UTF-8 bytes are omitted rather than displayed as broken characters.

The packaged Qt executable stays small by **not bundling PyTorch**. On this machine it launches the existing local TinyLM Python runtime at `../../work/tinylm-venv314/Scripts/python.exe`; the app checks for that runtime and gives a clear error if it is missing. For a new installation, keep the project and trained checkpoint in the same relative layout, then create the separate CPU runtime once with `& .\desktop\install_tinylm_runtime.ps1` before using TinyLM. That script installs the pinned `experiments/tinylm/requirements.txt` packages. To install without internet from a local wheel collection, pass `-Wheelhouse C:\path\to\wheels`. Normal chat makes no download or cloud request. Copying only the Qt `dist` folder to another computer is insufficient for TinyLM; the checkpoint, tokenizer and manifest, manifest-verified processed token files, source worker, and CPU runtime must accompany it.

The 2026-10-12 Qt smoke tests used actual widgets and a separate loopback Qwen server port. They reopened TinyLM history, stopped generation, switched TinyLM → Qwen → TinyLM, received a Qwen answer, and shut down both owned backends. Evidence is in `desktop/results/tinylm-gui-smoke-20261012.json` and `tinylm-gui-smoke-memory-20261012.json`. Across these two short runs, TinyLM's checkpoint load inside the Python worker took **0.048–0.050 s**, full app-side TinyLM startup **3.31 s**, its 24-token continuation **423–508 tokens/s**, first visible GUI text **0.040–0.046 s**, and worker peak process memory **262.3–263.6 MB**. The second run measured **76.7 MB** peak for the Qt process, **1,426.8 MB** peak for the Qwen server, **18.41 s** to switch to Qwen, and **3.56 s** to reload TinyLM. These are individual smoke measurements, not stable speed guarantees. The separate TinyLM CLI benchmark used different prompts and timing, so its ~824 tokens/s median should not be treated as a direct GUI regression measurement. The rebuilt packaged `.exe` was also launched through the visible Windows interface, TinyLM was selected, and a continuation appeared in the chat. The desktop shortcut still targets that executable.

The default `base` persona uses **no system message**. Its temperature 0.7, top-p 0.8, top-k 20, seed 42, and 128-token cap match the Phase 2 baseline sampling. The Phase 1 Qwen3.5 request keeps `enable_thinking=false`; the Qwen3 4B request keeps its `/no_think` suffix. The server keeps 8 CPU threads, 2,048 context tokens, Vulkan offload 99, flash attention off, one slot, and prompt cache disabled unless you explicitly change supported settings. Context/thread/GPU/log settings restart the model. Very large context lengths may exhaust this laptop's shared memory.

**Optional Maximum Freedom profile:** press **Ctrl+,**, choose `maximum_freedom` under Persona, and save. Choose `base` to restore the empty system prompt. The profile is editable and does not modify either GGUF. The [48-prompt local comparison](../experiments/maximum-freedom-v1/README.md) found no unnecessary refusals in either condition on 16 legitimate probes, while the new profile scored lower on short objective tasks (10/24 versus 14/24). It remains optional. The History checkbox is independent of the persona JSON's legacy privacy field; turn it off in Settings when you do not want chats saved on this computer.

History saving is **on for this desktop app** so previous chats can reopen; it can be turned off in Settings. Turning it off starts a fresh memory-only chat and does not erase earlier saved chats. The Phase 2 CLI's separate opt-in history behavior remains unchanged. Chats are stored in `data/desktop/conversations.sqlite3`; preferences in `data/desktop/settings.json`; diagnostics, when enabled, in `data/desktop/llama-server.log`. Delete those local files only if you intend to remove that data. The app has no cloud API, telemetry, remote moderation, model download, or remote image fetch; its HTTP client bypasses proxies and calls only loopback. Check diagnostic logs and exported chats before sharing the project.

## Why a native app

The installed llama.cpp Web UI already supplies a capable chat page with streaming, Markdown, themes, browser-side history, and newer model-router features. The earlier `desktop/launcher.py` remains a lightweight browser fallback. The native Qt Widgets client was selected for one-window launch and shutdown, exact use of our Phase 1 chat-template controls, editable local personas, SQLite history/export, explicit save controls, and owned-process cleanup. It uses the **same** local llama.cpp server and Vulkan backend. Current [llama.cpp server documentation](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md) describes the streaming chat endpoint and Web UI; [Qt for Python](https://doc.qt.io/qtforpython-6.11/gettingstarted.html) documents Windows wheels and Qt Widgets.

The packaged app uses PySide6 Essentials 6.12.0 and PyInstaller 6.19.0 in an isolated Python 3.14 build environment. Qt's release notes confirm Python 3.14 support from 6.10.1; PyInstaller documents Python 3.14 support in its recent releases. The resulting onedir package is about 110 MB, separate from the 1.28 GB 2B GGUF. It is a packaged app, not a portable model bundle.

## Rebuild and test

From this project folder in PowerShell, development commands are:

```powershell
& .\desktop\build.ps1
& .\desktop\install_shortcut.ps1 -Desktop
& ..\..\work\desktop-venv314\Scripts\python.exe -m unittest discover -s desktop -p 'test_*.py' -v
& ..\..\work\desktop-venv314\Scripts\python.exe -m desktop.benchmark_gui
```

`build.ps1` creates or reuses `../../work/desktop-venv314`, installs pinned build dependencies, creates the icon, and rebuilds `desktop/dist/Ultralocal AI`. Building needs package downloads the first time; normal chat does not. `desktop/Ultralocal AI.spec` excludes a Poppler ICU DLL that PyInstaller can mistakenly collect from the Codex shell's PATH: Qt uses Windows 11's compatible system ICU instead. Rebuild on Windows for Windows. `desktop/install_shortcut.ps1` also works without `-Desktop` to create a project-local shortcut. Moving the project requires recreating shortcuts.

The source files are intentionally small: `launcher.py` owns or safely attaches to a single local server; `streaming.py` handles its SSE chat stream and cancellation; `storage.py` owns SQLite and settings; `app.py` is the Qt interface; `benchmark_gui.py` is the real-model diagnostic. The existing `src/` benchmarks and Phase 1/2 results were not replaced.

## Verified evidence and limits

- 15 deterministic tests passed for startup command/port handling, exact prompt preparation, streaming, local save/search/export/delete, persona settings, keyboard controls, code copying, theme, and safe shutdown behavior.
- The latest live GUI diagnostic loaded 2B, streamed answers, regenerated an answer, stopped a longer generation, ran a memory-only chat with saving off, reopened saved history, switched to 4B, and cleaned up its owned process. The test restricted the GUI process's Python sockets to loopback, so these actions needed no external connection. It did not physically disable Windows networking. Results are in `desktop/results/native-20261011T122934Z.json`. A [native Windows preview](results/native-preview.png) shows the original UI with sample text.
- In three short paired requests, median UI first-visible-text time was **0.167 s**, versus **0.123 s** for the direct localhost client: an observed **0.044 s** difference. The GUI process working set after these chats was about **68 MiB**. In two longer paired requests, llama.cpp reported **37.47/37.85 tokens/s** through the GUI and **37.62/37.92 tokens/s** directly, with identical responses. These are small diagnostic samples and different methodology from Phase 1's 0.39 s TTFT and 24.51 token/s `llama-bench` result; the observed differences do not establish a sustained throughput regression.
- `desktop/results/packaged-smoke.json` records visible executable launch, automatic 2B load, and clean close; `shortcut-smoke.json` records the actual desktop shortcut launch; `crash-smoke.json` records owned-server cleanup after forced app termination. An unrelated `chat.py` server was left running.
- The original `verify_phase1.py` and `verify_phase2.py` passed again. The unchanged `chat.py` also answered a one-shot prompt on a separate port and closed its own server.

If startup fails, check that the matching `.gguf` file and `llama-server.exe` exist, that port 18080 is free or belongs to the same model, and then inspect `data/desktop/llama-server.log` if diagnostics are enabled. A Vulkan initialization error can be tested by changing GPU layers to 0 in Settings and restarting. The app currently supports text chat; multimodal uploads, syntax coloring, and an installer are outside this milestone.
