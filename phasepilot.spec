# -*- mode: python ; coding: utf-8 -*-
# Интерфейс (PySide6, без numpy/scipy/matplotlib) — стартует мгновенно.
# Сборка: pyinstaller --noconfirm --clean phasepilot.spec ; движок — phasepilot_engine.spec, кладётся в dist/Stagewright/engine
a = Analysis(
    ["main.py"],
    pathex=["."],
    datas=[("assets/stagewright.ico", "assets")],
    excludes=["numpy", "scipy", "matplotlib", "javaobj", "tkinter", "PyQt5", "PyQt6", "PySide2",
              "IPython", "pytest", "PIL", "unittest", "pydoc", "test"],
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz, a.scripts, [],
    exclude_binaries=True,
    name="Stagewright",
    console=False,
    icon="assets/stagewright.ico",
)
coll = COLLECT(exe, a.binaries, a.datas, strip=False, upx=False, name="Stagewright")
