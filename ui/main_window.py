"""Главное окно Stagewright: мастер из пяти шагов (Система → Замеры → Цели → Расчёт → Проверка) и инструмент калибровки."""
from __future__ import annotations

import os
import sys
import tempfile

from PySide6.QtCore import QSettings, Qt, QTimer
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication, QFileDialog, QHBoxLayout, QLabel, QMainWindow, QMessageBox, QProgressBar,
    QPushButton, QStackedWidget, QVBoxLayout, QWidget,
)

from .. import APP_NAME, __version__
from ..core.model import Project, preset_channels
from . import theme
from .brand import Logo, app_icon
from .engine_client import EngineClient
from .glyphs import glyph
from .extra_tabs import CalibTab, CompareDialog, VerifyTab
from .pages import FilesPage, GoalPage, ResultPage, SystemPage, page_header
from .widgets import StepRail, label, rule, set_chip

STEPS = [
    ("Система", "Каналы и фильтры"),
    ("Замеры", "Свип и MMM"),
    ("Цели", "Сцена и уровни"),
    ("Расчёт", "Значения для DSP"),
    ("Проверка", "Прогноз и факт"),
]
TOOLS = [("Калибровка", "Модель rotation")]
NEXT_TEXT = ["Далее: замеры", "Далее: цели", "Далее: расчёт", "Далее: проверка", ""]


class ToolPage(QWidget):
    """Страница с заголовком вокруг готового виджета (проверка, калибровка)."""

    def __init__(self, title: str, lead: str, body: QWidget):
        super().__init__()
        lay = QVBoxLayout(self)
        lay.setContentsMargins(28, 24, 28, 16)
        lay.setSpacing(12)
        lay.addWidget(page_header(title, lead))
        lay.addWidget(body, 1)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.project = Project()
        self.result: dict | None = None
        self.path: str | None = None
        self._visited: set = {0}
        self._verified = False
        self._calc_id: int | None = None
        self.engine = EngineClient(self)
        self.resize(1280, 820)
        self.setMinimumSize(1060, 700)
        self._build_ui()
        self.engine.ready.connect(self._engine_ready)
        self.engine.failed.connect(self._engine_failed)
        self._refresh_title()
        self.setWindowIcon(app_icon())
        for keys, slot in (("Ctrl+N", self.on_new), ("Ctrl+O", self.on_open), ("Ctrl+S", self.on_save),
                           ("Ctrl+Right", lambda: self.go(self.step + 1)), ("Ctrl+Left", lambda: self.go(self.step - 1)),
                           ("Ctrl+Return", self._shortcut_calc)):
            QShortcut(QKeySequence(keys), self, activated=slot)
        self.go(0)

    # ---------- каркас ----------
    def _build_ui(self):
        root = QWidget()
        self.setCentralWidget(root)
        outer = QVBoxLayout(root)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # шапка
        header = QWidget()
        header.setObjectName("header")
        hl = QHBoxLayout(header)
        hl.setContentsMargins(18, 10, 14, 10)
        hl.setSpacing(6)
        self.logo = Logo(30)
        hl.addWidget(self.logo)
        self.project_lbl = label("", "muted")
        hl.addSpacing(16)
        hl.addWidget(rule(vertical=True))
        hl.addSpacing(12)
        hl.addWidget(self.project_lbl)
        hl.addStretch(1)
        self._hbtns = []
        for icon, text, slot, tip in (
            ("new", "Новый", self.on_new, "Начать новый проект (Ctrl+N)"),
            ("open", "Открыть", self.on_open, "Открыть проект .ppilot (Ctrl+O)"),
            ("save", "Сохранить", self.on_save, "Сохранить проект (Ctrl+S)"),
            ("theme", "Тема", self.toggle_theme, "Светлая / тёмная тема"),
            ("info", "О программе", self.on_about, ""),
        ):
            b = QPushButton(text)
            b.setProperty("kind", "flat")
            b.setToolTip(tip)
            b.setCursor(Qt.PointingHandCursor)
            b.clicked.connect(slot)
            b.setProperty("glyph", icon)
            self._hbtns.append(b)
            hl.addWidget(b)
        self._glyphs()
        outer.addWidget(header)

        body = QWidget()
        bl = QHBoxLayout(body)
        bl.setContentsMargins(10, 12, 14, 12)
        bl.setSpacing(8)
        outer.addWidget(body, 1)

        self.rail = StepRail(STEPS, TOOLS)
        self.rail.selected.connect(self.go)
        bl.addWidget(self.rail)

        work = QWidget()
        work.setObjectName("workspace")
        wl = QVBoxLayout(work)
        wl.setContentsMargins(0, 0, 0, 0)
        wl.setSpacing(0)
        self.stack = QStackedWidget()
        wl.addWidget(self.stack, 1)

        self.page_system = SystemPage(self)
        self.page_files = FilesPage(self)
        self.page_goal = GoalPage(self)
        self.page_result = ResultPage(self)
        self.verify_tab = VerifyTab(self)
        self.calib_tab = CalibTab(self)
        self.stack.addWidget(self.page_system)
        self.stack.addWidget(self.page_files)
        self.stack.addWidget(self.page_goal)
        self.stack.addWidget(self.page_result)
        self.stack.addWidget(ToolPage("Проверка: прогноз и факт",
                                      "Введите значения в DSP, снимите замеры заново и сверьте их с прогнозом.", self.verify_tab))
        self.stack.addWidget(ToolPage("Калибровка phase rotation",
                                      "Подберите модель поворота фазы по замерам одного канала при разных углах.", self.calib_tab))

        foot = QWidget()
        foot.setObjectName("footer")
        fl = QHBoxLayout(foot)
        fl.setContentsMargins(24, 10, 24, 10)
        self.hint = label("", "hint", wrap=True)
        fl.addWidget(self.hint, 1)
        self.back_btn = QPushButton("Назад")
        self.back_btn.clicked.connect(lambda: self.go(self.step - 1))
        self.next_btn = QPushButton("Далее")
        self.next_btn.setProperty("kind", "primary")
        self.next_btn.clicked.connect(lambda: self.go(self.step + 1))
        fl.addWidget(self.back_btn)
        fl.addWidget(self.next_btn)
        wl.addWidget(foot)
        bl.addWidget(work, 1)

        self.progress = QProgressBar()  # прогресс расчёта показывается на странице результата
        self.progress.setVisible(False)
        self.engine_lbl = QLabel("● Расчётный модуль: запуск")
        self.engine_lbl.setProperty("chip", "warn")
        self.statusBar().addPermanentWidget(self.engine_lbl)
        self.statusBar().setStyleSheet("QStatusBar::item { border: none; }")
        self.statusBar().setSizeGripEnabled(False)

        # короткие имена, на которые опираются тесты и другие модули
        self.table, self.report, self.plots = self.page_result.table, self.page_result.report, self.page_result.plots
        self.calc_btn = self.page_result.calc_btn
        g = self.page_goal
        self.s_userot, self.s_autogain, self.s_scene = g.s_userot, g.s_autogain, g.s_scene
        for pg in (self.page_system, self.page_files, self.page_goal):
            pg.changed.connect(self._state_changed)
        self.step = 0

    # ---------- состояние мастера ----------
    def _active(self):
        return [c for c in self.project.channels if c.enabled]

    def _sweeps_ready(self) -> bool:
        act = self._active()
        return bool(act) and all(c.file and os.path.isfile(c.file) for c in act)

    def _prereq(self, i: int):
        """(можно ли открыть шаг i, причина отказа)."""
        if i == 0 or i >= len(STEPS):
            return True, ""
        if not self._active():
            return False, "Сначала добавьте хотя бы один канал."
        if i == 1:
            return True, ""
        if not self._sweeps_ready():
            return False, "Выберите файл свипа для каждого канала."
        if i in (2, 3):
            return True, ""
        if i == 4 and self.result is None:
            return False, "Проверка станет доступна после расчёта."
        return True, ""

    def _states(self):
        st = []
        for i in range(len(STEPS)):
            ok, _ = self._prereq(i)
            done = {0: bool(self._active()), 1: self._sweeps_ready(), 2: 2 in self._visited and self._sweeps_ready(),
                    3: self.result is not None, 4: self._verified}[i]
            st.append("locked" if not ok else ("done" if done else "todo"))
        return st

    def _state_changed(self):
        """Правка каналов, файлов или целей: результат остаётся на экране, но помечается устаревшим."""
        if self.result is not None:
            self.page_result.mark_stale(True)
        self._update_nav()

    def _update_nav(self):
        self.rail.set_states(self._states(), self.step)
        self.back_btn.setEnabled(0 < self.step < len(STEPS))
        self.back_btn.setVisible(self.step < len(STEPS))
        last = self.step >= len(STEPS) - 1
        self.next_btn.setVisible(not last)
        if not last:
            ok, why = self._prereq(self.step + 1)
            self.next_btn.setText(NEXT_TEXT[self.step])
            self.next_btn.setEnabled(ok)
            self.hint.setText(why if not ok else self._hint(self.step))
        else:
            self.hint.setText(self._hint(self.step))

    def _hint(self, i: int) -> str:
        n = len(self._active())
        return {
            0: f"Каналов в расчёте: {n}." if n else "Выберите шаблон или добавьте каналы вручную.",
            1: "Свип нужен для времени и фазы, MMM — для уровней. Файлы можно перетащить на ячейки.",
            2: "Можно ничего не менять: значения по умолчанию подходят для большинства систем.",
            3: "После расчёта введите значения в DSP и снимите замеры заново для проверки.",
            4: "",
        }.get(i, "")

    def go(self, i: int):
        i = max(0, min(i, len(STEPS) + len(TOOLS) - 1))
        if i < len(STEPS):
            ok, why = self._prereq(i)
            if not ok:
                self.notify(why)
                return
        if i == 2 or self.step == 2:
            self.page_goal.write(self.project.settings)
        self.step = i
        self._visited.add(i)
        if i == 0:
            self.page_system.refresh()
        elif i == 1:
            self.page_files.refresh()
        elif i == 3:
            self._ready_text()
        elif i == 4:
            self.verify_tab.refresh()
        elif i == 5:
            self.calib_tab.show_state()
        self.stack.setCurrentIndex(i)
        self._update_nav()

    def _ready_text(self):
        act = self._active()
        s = self.project.settings
        sw = sum(1 for c in act if c.file)
        mm = sum(1 for c in act if c.mmm_file)
        parts = [f"Каналов: {len(act)}", f"свипы: {sw}", f"MMM: {mm}"]
        if s.auto_gain:
            parts.append("gain: " + ("по целевой кривой" if s.target_file else "по плоской АЧХ"))
            if mm == 0:
                parts.append("MMM нет — уровни оценятся по свипам (менее надёжно)")
        parts.append(f"сцена {int(round(s.scene_priority * 100))} %")
        self.page_result.set_ready_text("Всё готово к расчёту.\n\n" + " · ".join(parts))

    def notify(self, text: str, ms: int = 9000):
        self.statusBar().showMessage(text, ms)

    # ---------- вычислительный модуль ----------
    def _engine_ready(self, version):
        set_chip(self.engine_lbl, "● Расчётный модуль готов", "ok")

    def _engine_failed(self, msg):
        set_chip(self.engine_lbl, "● Расчётный модуль недоступен", "err")
        self.notify(msg, 15000)

    # ---------- проект ----------
    def _refresh_title(self):
        nm = os.path.basename(self.path) if self.path else "без имени"
        self.project_lbl.setText(f"{self.project.name} — {nm}")
        self.setWindowTitle(f"{APP_NAME} {__version__} — {self.project.name} [{nm}]")

    def _reload(self, step: int = 0):
        """Перечитывает все страницы из self.project."""
        self.page_goal.read(self.project.settings)
        self.page_system.refresh(0)
        self.page_files._sig = None
        self.page_result.reset()
        self._verified = False
        self._visited = {0}
        self._refresh_title()
        self.go(step)

    def after_adopt(self):
        """Вызывается вкладкой проверки после «Принять новые замеры как базовые»."""
        self.result = None
        self.page_files._sig = None
        self.page_result.reset()
        self.go(3)

    def on_new(self):
        self.project, self.path, self.result = Project(), None, None
        self._reload(0)

    def on_template(self, key, confirm: bool = False):
        if confirm and self.project.channels:
            if QMessageBox.question(self, APP_NAME, "Заменить текущий список каналов шаблоном?\nФайлы замеров придётся выбрать заново.") != QMessageBox.Yes:
                return
        self.project.channels = preset_channels(key)
        self.result = None
        self.page_result.reset()
        self.page_files._sig = None
        self.page_system.refresh(0)
        self._update_nav()
        self.notify("Шаблон создан. Проверьте фильтры каналов — они типовые.")

    def on_demo(self):
        d = os.path.join(tempfile.gettempdir(), "phasepilot_demo")
        self.notify("Создаю демо-проект…")
        self.engine.request(
            "demo", {"dir": d},
            on_result=self._demo_ready,
            on_error=lambda m, user: QMessageBox.critical(self, APP_NAME, f"Не удалось создать демо-проект:\n{m}"),
        )

    def _demo_ready(self, data):
        self.project = Project.from_dict(data["project"])
        self.path, self.result = None, None
        self._reload(0)
        self.notify("Демо-проект: десять синтетических замеров. Откройте «Расчёт» и нажмите «Рассчитать».")

    def on_open(self):
        path, _ = QFileDialog.getOpenFileName(self, "Открыть проект", "", "Проект Stagewright (*.ppilot *.awave *.json)")
        if path:
            self.load_project(path)

    def load_project(self, path):
        try:
            self.project = Project.load(path)
        except Exception as e:  # noqa: BLE001
            QMessageBox.critical(self, APP_NAME, f"Не удалось открыть проект:\n{e}")
            return
        self.path, self.result = path, None
        self._reload(0)

    def on_save(self):
        self._settings_from_ui()
        path = self.path
        if not path:
            path, _ = QFileDialog.getSaveFileName(self, "Сохранить проект", "project.ppilot", "Проект Stagewright (*.ppilot)")
            if not path:
                return
        self.project.save(path)
        self.path = path
        self._refresh_title()
        self.notify(f"Сохранено: {path}", 6000)

    def on_about(self):
        QMessageBox.about(
            self, APP_NAME,
            f"<b>{APP_NAME} {__version__}</b><br>Согласование многоканальной автомобильной акустики по замерам REW: "
            "задержка, полярность, phase rotation и уровни.<br><br>"
            "Приоритет — сцена: симметрия L/R, синфазные кроссоверы, rear fill позже фронта.",
        )

    def _shortcut_calc(self):
        if self.step == 3 and self.calc_btn.isEnabled():
            self.on_calc()

    def _glyphs(self):
        c = theme.colors()
        for b in getattr(self, "_hbtns", []):
            b.setIcon(glyph(b.property("glyph"), c["muted"]))

    def toggle_theme(self):
        name = "dark" if theme.current() == "light" else "light"
        theme.apply(QApplication.instance(), name)
        self._glyphs()
        self.logo.refresh()
        try:
            QSettings("Stagewright", "Stagewright").setValue("theme", name)
        except Exception:  # noqa: BLE001
            pass
        if self.result:
            self.page_result.plots.show_result(self.result)
        self.page_system.refresh()
        self.rail.update()

    # ---------- настройки ----------
    def _settings_from_ui(self):
        self.page_goal.write(self.project.settings)

    def _settings_to_ui(self):
        self.page_goal.read(self.project.settings)

    # ---------- расчёт ----------
    def on_calc(self):
        self._settings_from_ui()
        act = self._active()
        if not act:
            self.notify("Добавьте хотя бы один канал.")
            self.go(0)
            return
        for c in act:
            if not c.file or not os.path.isfile(c.file):
                self.notify(f"Канал «{c.name}»: файл свипа не найден.")
                self.go(1)
                return
        self.page_result.set_busy(True)
        self.page_result.set_progress("Подготовка…", 0.0)
        if not self.engine.is_ready:
            self.notify("Ожидание запуска вычислительного модуля…")
        self._calc_id = self.engine.request(
            "calculate", {"project": self.project.to_dict()},
            on_result=self._on_done, on_progress=self._on_progress, on_error=self._on_failed,
        )

    def on_autotune(self):
        self._settings_from_ui()
        act = self._active()
        if not act:
            self.notify("Добавьте хотя бы один канал.")
            self.go(0)
            return
        for c in act:
            if not c.file or not os.path.isfile(c.file):
                self.notify(f"Канал «{c.name}»: файл свипа не найден.")
                self.go(1)
                return
        self.page_result.set_busy(True)
        self.page_result.set_progress("Подготовка…", 0.0)
        self._calc_id = self.engine.request(
            "autotune", {"project": self.project.to_dict()},
            on_result=self._on_done, on_progress=self._on_progress, on_error=self._on_failed,
        )

    def _on_progress(self, msg, frac):
        self.page_result.set_progress(msg, frac)

    def _on_failed(self, msg, user=False):
        self.page_result.set_busy(False)
        QMessageBox.critical(self, APP_NAME, f"Ошибка расчёта:\n{msg}")

    def _on_done(self, data: dict):
        self.page_result.set_busy(False)
        self.result = data
        self.page_result.show_result(data)
        self.page_result.mark_stale(False)
        self._verified = False
        self._update_nav()
        sm = data["summary"]
        if sm.get("coh_after") is not None:
            self.notify(f"Готово. Сложение на кроссоверах: {sm['coh_before']:.2f} → {sm['coh_after']:.2f}", 10000)
        if self.step != 3:
            self.go(3)

    def on_compare(self):
        self._settings_from_ui()
        for c in self._active():
            if not c.file or not os.path.isfile(c.file):
                self.notify(f"Канал «{c.name}»: файл свипа не найден.")
                return
        self.page_result.set_busy(True)
        self.engine.request(
            "compare", {"project": self.project.to_dict()},
            on_result=self._compare_done, on_progress=self._on_progress,
            on_error=lambda m, u: (self.page_result.set_busy(False), QMessageBox.critical(self, APP_NAME, f"Ошибка сравнения:\n{m}")),
        )

    def _compare_done(self, data):
        self.page_result.set_busy(False)
        self.statusBar().clearMessage()
        CompareDialog(self, data).exec()

    # ---------- экспорт ----------
    def on_export(self):
        if not self.result:
            return
        d = QFileDialog.getExistingDirectory(self, "Папка для результатов")
        if not d:
            return
        try:
            with open(os.path.join(d, "dsp_settings.csv"), "w", encoding="utf-8-sig", newline="") as fh:
                fh.write(self.result["csv_text"])
            with open(os.path.join(d, "report.txt"), "w", encoding="utf-8") as fh:
                fh.write(self.result["report_text"])
            for title, pix in self.plots.render_pngs():
                safe = "".join(ch if ch.isalnum() else "_" for ch in title)
                if not pix.save(os.path.join(d, f"plot_{safe}.png")):
                    raise OSError(f"не удалось сохранить график «{title}»")
            self._settings_from_ui()
            self.project.save(os.path.join(d, "project.ppilot"))
        except OSError as e:
            QMessageBox.critical(self, APP_NAME, f"Не удалось записать файлы:\n{e}")
            return
        self.notify(f"Результаты сохранены в {d}", 8000)

    def closeEvent(self, event):
        self.engine.stop()
        super().closeEvent(event)


def run():
    app = QApplication.instance() or QApplication(sys.argv)
    name = "dark"
    try:
        name = str(QSettings("Stagewright", "Stagewright").value("theme", "dark"))
    except Exception:  # noqa: BLE001
        pass
    theme.apply(app, name if name in theme.PALETTES else "dark")
    app.setWindowIcon(app_icon())
    w = MainWindow()
    w.show()
    # Окно уже на экране; вычислительный модуль стартует в фоне, пока пользователь заполняет каналы.
    QTimer.singleShot(0, w.engine.start)
    app.aboutToQuit.connect(w.engine.stop)
    if len(sys.argv) > 1 and os.path.isfile(sys.argv[1]):
        w.load_project(sys.argv[1])
    sys.exit(app.exec())
