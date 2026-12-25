"""Перетаскивание файлов (offscreen): ячейка, страница замеров, текстовый путь вместо URL."""
import os

import pytest

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def _drop(widget, mime, pos=None):
    from PySide6.QtCore import QPoint, QPointF, Qt
    from PySide6.QtGui import QDragEnterEvent, QDragMoveEvent, QDropEvent
    from PySide6.QtWidgets import QApplication

    p = QPointF(pos or QPoint(5, 5))
    acts, btn, mod = Qt.CopyAction, Qt.LeftButton, Qt.NoModifier
    ee = QDragEnterEvent(p.toPoint(), acts, mime, btn, mod)
    QApplication.sendEvent(widget, ee)
    me = QDragMoveEvent(p.toPoint(), acts, mime, btn, mod)
    QApplication.sendEvent(widget, me)
    de = QDropEvent(p, acts, mime, btn, mod)
    QApplication.sendEvent(widget, de)
    return ee.isAccepted(), me.isAccepted(), de.isAccepted()


def test_drop_slot_and_page(tmp_path):
    from PySide6.QtCore import QMimeData, QUrl
    from PySide6.QtWidgets import QApplication

    from phasepilot.core.model import preset_channels
    from phasepilot.ui import theme
    from phasepilot.ui.studio import StudioWindow
    from phasepilot.ui.widgets import dropped_paths

    app = QApplication.instance() or QApplication([])
    theme.apply(app, "dark")
    f1, f2 = tmp_path / "Твитер лев.txt", tmp_path / "Твитер лев MMM.txt"
    f1.write_text("* x\n20 80 0\n")
    f2.write_text("* x\n20 80 0\n")
    w = StudioWindow()
    w.s_system.apply_template("2way_rear_sub1")
    w.s_files.rebuild()
    slots = w.s_files._slots
    c0, sw0, mm0 = slots[0]
    # 1) URL на ячейку: принято на всех трёх фазах, значение установлено
    m = QMimeData()
    m.setUrls([QUrl.fromLocalFile(str(f1))])
    assert _drop(sw0, m) == (True, True, True)
    assert os.path.normcase(os.path.normpath(sw0.value()[0])) == os.path.normcase(os.path.normpath(str(f1)))
    # 2) путь текстом (без URL) тоже понимаем
    m2 = QMimeData()
    m2.setText(str(f2))
    assert [os.path.normcase(os.path.normpath(p)) for p in dropped_paths(m2)] == [os.path.normcase(os.path.normpath(str(f2)))]
    assert _drop(mm0, m2)[2]
    assert os.path.normcase(os.path.normpath(mm0.value()[0])) == os.path.normcase(os.path.normpath(str(f2)))
    # 3) несколько файлов на страницу: раскладка по именам (в шаблоне нужный излучатель назван иначе — идёт в первую пустую ячейку)
    sw0.set_value("", -1)
    mm0.set_value("", -1)
    m3 = QMimeData()
    m3.setUrls([QUrl.fromLocalFile(str(f1)), QUrl.fromLocalFile(str(f2))])
    w.s_files.drop_files(dropped_paths(m3))
    assert any(os.path.normcase(os.path.normpath(s[1].value()[0])) == os.path.normcase(os.path.normpath(str(f1))) for s in slots) and any(os.path.normcase(os.path.normpath(s[2].value()[0])) == os.path.normcase(os.path.normpath(str(f2))) for s in slots)
    # 4) не файл — игнорируется
    m4 = QMimeData()
    m4.setText("просто текст")
    assert dropped_paths(m4) == []
    w.close()
    app.processEvents()
