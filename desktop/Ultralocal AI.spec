# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller onedir build; configs, personas, server, and GGUF stay external."""

from pathlib import Path

project = Path(SPECPATH).resolve().parent
entry = project / "desktop" / "app.py"
icon = project / "desktop" / "assets" / "ultralocal.ico"

a = Analysis(
    [str(entry)],
    pathex=[str(project), str(project / "src")],
    binaries=[], datas=[], hiddenimports=["local_runtime", "latency", "benchmark"],
    hookspath=[], hooksconfig={},
    runtime_hooks=[], excludes=["tkinter", "_tkinter"], noarchive=False, optimize=0,
)
# The build shell's Poppler installation places an ICU DLL on PATH. Its
# versioned exports are incompatible with the ICU ABI Qt 6.12 expects from
# Windows 11. Let Windows load its own icuuc.dll instead.
a.binaries = [item for item in a.binaries
              if item[0].lower() not in ("icuuc.dll", "icudt78.dll")]
pyz = PYZ(a.pure)
exe = EXE(
    pyz, a.scripts, [], exclude_binaries=True, name="Ultralocal AI",
    debug=False, bootloader_ignore_signals=False, strip=False, upx=False,
    console=False, icon=str(icon),
)
coll = COLLECT(exe, a.binaries, a.datas, strip=False, upx=False,
               name="Ultralocal AI")
