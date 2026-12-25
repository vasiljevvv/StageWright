"""Редактор системы Studio: добавление/удаление, правило одного саба, проверки шагов, понятные ошибки."""
import os

import pytest

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def _win():
    from PySide6.QtWidgets import QApplication

    from phasepilot.ui import theme
    from phasepilot.ui.studio import StudioWindow

    app = QApplication.instance() or QApplication([])
    theme.apply(app, "dark")
    return StudioWindow()


def test_editor_add_remove_one_sub():
    w = _win()
    s = w.s_system
    s.start_empty()
    assert w.project.channels == []
    assert not w._can(1)[0]
    s.add_channel("tweeter", "L")
    s.add_channel("tweeter", "L")
    names = [c.name for c in w.project.channels]
    assert len(set(names)) == 2  # уникальные имена
    s.add_channel("subwoofer", "C")
    s.add_channel("subwoofer", "C")  # второй саб не добавляется
    assert sum(c.driver == "subwoofer" for c in w.project.channels) == 1
    assert w._can(1)[0] and not w._can(2)[0]  # нет свипов
    s.remove_channel(w.project.channels[0])
    assert len(w.project.channels) == 2
    assert w.result is None


def test_duplicate_names_block():
    w = _win()
    w.s_system.apply_template("2way_rear_sub1")
    w.project.channels[1].name = w.project.channels[0].name
    ok, why = w._can(1)
    assert not ok and "разными" in why


def test_explain_error():
    from phasepilot.ui.studio import explain_error

    what, todo = explain_error("В файле x нет столбца фазы")
    assert "фаз" in what and "REW" in todo
    what, _ = explain_error("что-то странное")
    assert what
