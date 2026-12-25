"""Новое окно Studio (offscreen): шаблон → желаемые кроссоверы и каналы саба → демо → автонастройка → таблица."""
import os
import time

import pytest

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def _wait(app, cond, timeout=300):
    t = time.time()
    while not cond() and time.time() - t < timeout:
        app.processEvents()
        time.sleep(0.02)
    assert cond(), "таймаут"


def test_studio_flow(monkeypatch):
    from PySide6.QtWidgets import QApplication, QMessageBox

    from phasepilot.ui import theme
    from phasepilot.ui.studio import StudioWindow

    app = QApplication.instance() or QApplication([])
    theme.apply(app, "dark")
    for m in ("critical", "warning", "information"):
        monkeypatch.setattr(QMessageBox, m, lambda *a, **k: (_ for _ in ()).throw(AssertionError(a)))
    w = StudioWindow()
    w.show()
    # шаблон: желаемые кроссоверы перенесены в xo_*, сабвуфер по умолчанию на 2 выхода
    w.s_system.apply_template("2way_rear_sub1")
    chs = w.project.channels
    sub = [c for c in chs if c.driver == "subwoofer"]
    assert len(sub) == 1 and sub[0].meas_ch == 1 and sub[0].use_ch == 2 and abs(sub[0].level_offset_db() - 6.02) < 0.01
    assert all(not c.hp.active and not c.lp.active for c in chs)
    assert any(c.xo_lp.active for c in chs)
    ok, _ = w._can(2)
    assert not ok  # замеров ещё нет
    # правка в таблице попадает в проект
    row = w.s_system._rows[0]
    row[3].f.setValue(2500)
    assert chs[0].xo_hp.freq == 2500
    w.engine.start()
    _wait(app, lambda: w.engine.is_ready, 120)
    w.on_demo()
    _wait(app, lambda: w._can(2)[0], 60)
    w.go(2)
    assert w.s_run.btn.isEnabled()
    w.on_run()
    _wait(app, lambda: w.result is not None, 400)
    assert w.step == 3 and w.s_result.table.rowCount() == len(w._active())
    gains = [float(r[6]) for r in w.result["rows"]]
    assert max(gains) <= 0.0
    # проверка после настройки: «новые замеры» = прогноз по настройкам → всё совпадает
    import tempfile

    from tests.test_verify_tune import _write_new

    specs = _write_new(w.project, w.result, tempfile.mkdtemp())
    names = [c.name for c in w._active()]
    import shutil
    paths = []
    for (pth, _), nm in zip(specs, names):
        dst = os.path.join(os.path.dirname(pth), f"after {nm}.txt")
        shutil.copy(pth, dst)
        paths.append(dst)
    st = w.s_result
    st.verify_files(paths)
    _wait(app, lambda: st.vt_lay.count() >= 2 or (st.vt_lay.count() == 1 and 'Сравниваю' not in st.vt_lay.itemAt(0).widget().text()), 120)
    assert st.vt_lay.count() >= 2, st.vt_lay.itemAt(0).widget().text()
    assert st.b_vt.isEnabled()
    txt = " ".join(st.vt_lay.itemAt(i).widget().text() for i in range(1, st.vt_lay.count()))
    assert "dB" in txt and "●" in txt
    # PDF-отчёт строится движком по последнему результату
    pdf = os.path.join(tempfile.mkdtemp(), "r.pdf")
    got = []
    w.engine.request("pdf_report", {"path": pdf, "name": "Тест"}, on_result=got.append, on_error=lambda m, u=False: got.append(m))
    _wait(app, lambda: bool(got), 120)
    assert isinstance(got[0], dict) and os.path.getsize(pdf) > 5000, got
    w.engine.stop()
    w.close()
    app.processEvents()
