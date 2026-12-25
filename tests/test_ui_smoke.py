"""Дымовой тест интерфейса (offscreen): демо → расчёт → сравнение → проверка → калибровка."""
import os
import time

import pytest

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def _wait(app, cond, timeout=120):
    t = time.time()
    while not cond() and time.time() - t < timeout:
        app.processEvents()
        time.sleep(0.02)
    assert cond(), "таймаут"


def test_ui_flow(monkeypatch):
    from PySide6.QtWidgets import QApplication, QMessageBox

    from phasepilot.ui import extra_tabs, main_window as mw

    app = QApplication.instance() or QApplication([])
    for m in ("critical", "warning", "information"):
        monkeypatch.setattr(QMessageBox, m, lambda *a, **k: (_ for _ in ()).throw(AssertionError(a)))
    shown = {}
    monkeypatch.setattr(extra_tabs.CompareDialog, "exec", lambda self: shown.setdefault("cmp", self))
    w = mw.MainWindow()
    w.show()
    w.engine.start()
    _wait(app, lambda: w.engine.is_ready)
    w.on_demo()
    _wait(app, lambda: len(w.project.channels) == 9)
    w.s_userot.setChecked(False)
    w.on_calc()
    _wait(app, lambda: w.result is not None)
    assert all(r["rot_deg"] == 0 for r in w.result["channels"])
    w.s_userot.setChecked(True)
    w.s_autogain.setChecked(True)
    w.on_calc()
    _wait(app, lambda: w.result is not None and w.result.get("gains"))
    assert w.table.columnCount() == 7 and w.table.item(0, 6).text().startswith(("+", "-", "−", "0"))
    assert all(c["gain_db"] <= 0 for c in w.result["channels"])
    w.on_compare()
    _wait(app, lambda: "cmp" in shown, 400)
    # проверка: «новые» замеры = исходные файлы (прогноз против исходного состояния)
    w.verify_tab.refresh()
    assert w.verify_tab.table.rowCount() == 9
    for k, c in enumerate(w.project.channels):
        w.verify_tab._set_file(k, c.file, c.meas_index)
    out = {}
    orig = w.verify_tab._done
    w.verify_tab._done = lambda d: (out.setdefault("d", d), orig(d))
    w.verify_tab.run()
    _wait(app, lambda: "d" in out)
    assert len(out["d"]["channels"]) == 9
    w.engine.stop()
    w.close()
    app.processEvents()
