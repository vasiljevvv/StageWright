"""Интерфейс и вычислительный модуль независимы: UI не должен тянуть numpy/scipy/matplotlib/javaobj."""
import json
import os
import subprocess
import sys

import pytest

ROOT = os.path.join(os.path.dirname(__file__), "..")
HEAVY = ("numpy", "scipy", "matplotlib", "javaobj")


def _run(code, **kw):
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen", PYTHONPATH=ROOT)
    return subprocess.run([sys.executable, "-I", "-c", code], cwd=ROOT, env=env, capture_output=True, text=True, timeout=120, **kw)


def test_ui_does_not_import_compute_stack():
    pytest.importorskip("PySide6")
    code = (
        "import sys; sys.path.insert(0, %r)\n"
        "import phasepilot.ui.main_window, phasepilot.ui.charts, phasepilot.ui.engine_client\n"
        "print(json_bad:=[m for m in %r if m in sys.modules])" % (ROOT, HEAVY)
    )
    out = _run(code)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip().endswith("[]"), f"UI импортирует тяжёлые модули: {out.stdout}"


def test_model_is_pure_python():
    out = _run("import sys; sys.path.insert(0, %r)\nimport phasepilot.core.model\nprint([m for m in %r if m in sys.modules])" % (ROOT, HEAVY))
    assert out.stdout.strip() == "[]", out.stdout


def test_engine_package_import_is_light():
    """Сам пакет phasepilot.engine не импортирует numpy до запуска сервера (прогрев — осознанный шаг в main)."""
    out = _run("import sys; sys.path.insert(0, %r)\nimport phasepilot.engine\nprint([m for m in %r if m in sys.modules])" % (ROOT, HEAVY))
    assert out.stdout.strip() == "[]", out.stdout


def test_engine_spec_does_not_exclude_core_dependencies():
    """Установленный движок не должен терять модули, которые импортирует ядро (раньше scipy был в excludes — автонастройка падала бы в .exe)."""
    import re
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    spec = (root / "phasepilot_engine.spec").read_text(encoding="utf-8")
    m = re.search(r"excludes=\[(.*?)\]", spec, re.S)
    excl = set(re.findall(r'"([^"]+)"', m.group(1)))
    used = set()
    for p in (root / "phasepilot" / "core").glob("*.py"):
        for ln in p.read_text(encoding="utf-8").splitlines():
            mm = re.match(r"\s*(?:from|import)\s+([A-Za-z_][\w]*)", ln)
            if mm:
                used.add(mm.group(1))
    used |= {"reportlab"}  # PDF-отчёт
    assert not (used & excl), used & excl
    reqs = (root / "requirements.txt").read_text()
    for need in ("scipy", "reportlab", "numpy"):
        assert need in reqs
