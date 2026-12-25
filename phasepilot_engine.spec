# -*- mode: python ; coding: utf-8 -*-
# Вычислительный модуль (numpy + scipy + чтение .mdat + PDF-отчёт), отдельный процесс без Qt.
# Сборка: pyinstaller --noconfirm --clean phasepilot_engine.spec ; затем dist/StagewrightEngine копируется в dist/Stagewright/engine
a = Analysis(
    ["engine_main.py"],
    pathex=["."],
    hiddenimports=["javaobj", "javaobj.v2", "scipy.optimize", "scipy.signal", "scipy.special"],
    datas=[("assets/fonts/*.ttf", "assets/fonts")],
    excludes=["PySide6", "shiboken6", "matplotlib", "tkinter", "PyQt5", "PyQt6", "PySide2",
              "IPython", "pytest", "PIL", "pydoc"],
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz, a.scripts, [],
    exclude_binaries=True,
    name="StagewrightEngine",
    console=True,  # консольный процесс с каналами stdin/stdout; окно скрывается флагом CREATE_NO_WINDOW при запуске
)
coll = COLLECT(exe, a.binaries, a.datas, strip=False, upx=False, name="StagewrightEngine")
