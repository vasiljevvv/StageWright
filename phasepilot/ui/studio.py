"""Stagewright Studio — главное окно версии 1.0: четыре шага и одна кнопка автонастройки (без numpy).

Система → Замеры → Автонастройка → Результат. Расчёт идёт в отдельном процессе (engine "autotune"); окно показывает
этапы, затем таблицу значений для DSP и график «до / после» против целевой кривой. Старый мастер доступен как
«Расширенный режим» (все ручные параметры, проверка, калибровка).
"""
from __future__ import annotations

import os
import sys
import tempfile

from PySide6.QtCore import QEvent, QSettings, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFrame, QGridLayout, QHBoxLayout, QHeaderView, QLabel,
    QLineEdit, QMainWindow, QMenu, QMessageBox, QProgressBar, QPushButton, QScrollArea, QSpinBox, QStackedWidget,
    QTabWidget, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from .. import APP_NAME, __version__
from ..core.model import DRIVERS, FilterSpec, Project, preset_channels
from . import theme
from .brand import Logo, app_icon
from .charts import LineChart
from .engine_client import EngineClient
from .eq_view import EqView
from .pages import match_titles
from .widgets import FileSlot, banner, chip, dropped_paths, label, repolish, rule, set_chip

STEPS = ["Система", "Замеры", "Автонастройка", "Результат"]
TEMPLATES = [
    ("3way_rear_sub1", "3-полосная + rear fill + сабвуфер", "9 каналов: твитер, мид, вуфер, тыл, саб"),
    ("2way_rear_sub1", "2-полосная + rear fill + сабвуфер", "7 каналов: твитер, мидбас, тыл, саб"),
]
DRV_COLOR = {"tweeter": "drv_tweeter", "midrange": "drv_midrange", "midbass": "drv_midbass", "woofer": "drv_woofer",
             "fullrange": "drv_fullrange", "subwoofer": "drv_sub", "rear_fill": "drv_rear"}
KIND_SHORT = {"linkwitz_riley": "LR", "butterworth": "BW", "bessel": "BS", "none": "—"}
STAGES = [("Загрузка замеров", 0.0), ("Цифровые кроссоверы", 0.03), ("Эквализация по целевой кривой", 0.10),
          ("Задержки, полярность, phase rotation", 0.30), ("Уровни (gain) и проверка суммы", 0.40), ("All-pass и защита от клипа", 0.93)]


def explain_error(msg: str):
    """(что случилось, что делать) по тексту ошибки движка."""
    m = msg.lower()
    if "нет столбца фазы" in m or "столбца фазы" in m:
        return "В файле замера нет фазы.", "Экспортируйте из REW АЧХ вместе с фазой: Frequency response → Export → Text (столбцы Freq, SPL, Phase), либо используйте файл .mdat."
    if "не удалось найти числовые данные" in m:
        return "Файл не похож на экспорт замера REW.", "Выберите файл .mdat или текстовый экспорт REW (Freq, SPL, Phase). Проверьте, что выбран не отчёт и не архив."
    if "слишком мало точек" in m:
        return "В файле слишком мало точек.", "Экспортируйте замер с шагом не реже 1/48 октавы (в REW: Export → Text, Resolution)."
    if "mdat" in m and ("прочитать" in m or "javaobj" in m):
        return "Не удалось прочитать проект REW (.mdat).", "Сохраните проект заново из REW (File → Save all measurements) и попробуйте ещё раз. Файл не должен быть повреждён."
    if "модуль недоступен" in m or "вычислительный" in m:
        return "Расчётный модуль не отвечает.", "Закройте программу и откройте снова. Если не помогло — проверьте, что антивирус не блокирует StagewrightEngine.exe."
    if "не найден" in m:
        return "Файл замера не найден.", "Файл мог быть перемещён или удалён. Выберите его заново на шаге «Замеры»."
    return "Расчёт не удался.", "Проверьте файлы замеров и настройки. Если ошибка повторяется, сохраните проект и пришлите текст ошибки из «Подробностей»."


def show_error(parent, title: str, msg: str):
    what, todo = explain_error(msg)
    box = QMessageBox(parent)
    box.setIcon(QMessageBox.Warning)
    box.setWindowTitle(title)
    box.setText(f"<b>{what}</b>")
    box.setInformativeText(todo)
    box.setDetailedText(msg)
    box.exec()


class Stepper(QWidget):
    """Горизонтальная лента шагов: номер в кружке, название; пройденные закрашены, текущий подсвечен."""

    selected = Signal(int)

    def __init__(self, steps):
        super().__init__()
        self.steps, self.current, self.done = steps, 0, set()
        self.setFixedHeight(54)
        self.setMouseTracking(True)
        self.setCursor(Qt.PointingHandCursor)

    def set_state(self, current: int, done) -> None:
        self.current, self.done = current, set(done)
        self.update()

    def _cell(self, i):
        w = self.width() / len(self.steps)
        return i * w, w

    def mousePressEvent(self, e):
        self.selected.emit(min(len(self.steps) - 1, int(e.position().x() // (self.width() / len(self.steps)))))

    def paintEvent(self, _e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        c = theme.colors()
        f = QFont(self.font())
        f.setPointSizeF(10.5)
        for i, name in enumerate(self.steps):
            x, w = self._cell(i)
            cx, cy = x + 26, self.height() / 2
            cur, done = i == self.current, i in self.done
            if i:  # соединительная линия: от конца названия предыдущего шага до кружка текущего
                pw = self.fontMetrics().horizontalAdvance(self.steps[i - 1]) * 1.12
                px = x - w + 26 + 22 + pw
                p.setPen(QPen(QColor(c["accent"] if (i in self.done or cur) else c["line"]), 2))
                p.drawLine(int(px + 12), int(cy), int(x + 26 - 20), int(cy))
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(c["accent"] if cur else (c["ok"] if done else c["raised"])))
            p.drawEllipse(int(cx - 13), int(cy - 13), 26, 26)
            p.setPen(QColor(c["on_accent"] if (cur or done) else c["muted"]))
            fb = QFont(f)
            fb.setBold(True)
            p.setFont(fb)
            p.drawText(int(cx - 13), int(cy - 13), 26, 26, Qt.AlignCenter, "✓" if done and not cur else str(i + 1))
            p.setPen(QColor(c["ink"] if cur else c["muted"]))
            fn = QFont(f)
            fn.setBold(cur)
            p.setFont(fn)
            p.drawText(int(cx + 22), int(cy - 13), int(w - 60), 26, Qt.AlignVCenter | Qt.AlignLeft, name)


def _scroll(inner: QWidget) -> QScrollArea:
    sc = QScrollArea()
    sc.setWidgetResizable(True)
    sc.setFrameShape(QFrame.NoFrame)
    sc.setWidget(inner)
    return sc


def _title(text, lead):
    box = QWidget()
    lay = QVBoxLayout(box)
    lay.setContentsMargins(0, 0, 0, 6)
    lay.setSpacing(2)
    lay.addWidget(label(text, "title"))
    lay.addWidget(label(lead, "lead", wrap=True))
    return box


def _spin(lo, hi, val, suffix="", step=1.0, dec=0, special=None):
    s = QDoubleSpinBox()
    s.setRange(lo, hi)
    s.setDecimals(dec)
    s.setSingleStep(step)
    s.setValue(val)
    s.setSuffix(suffix)
    if special:
        s.setSpecialValueText(special)
    s.setMinimumWidth(96)
    return s


class XoRow(QWidget):
    """Желаемый акустический кроссовер одной границы: частота (0 = нет), тип и крутизна."""

    changed = Signal()

    def __init__(self, spec: FilterSpec):
        super().__init__()
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)
        self.f = _spin(0, 20000, spec.freq if spec.active else 0, " Hz", 10, 0, "нет")
        self.k = QComboBox()
        for k, t in (("linkwitz_riley", "LR"), ("butterworth", "BW"), ("bessel", "BS")):
            self.k.addItem(t, k)
        self.k.setCurrentIndex(max(0, self.k.findData(spec.kind if spec.active else "linkwitz_riley")))
        self.sl = QComboBox()
        for v in (12, 24, 36, 48):
            self.sl.addItem(f"{v}", v)
        self.sl.setCurrentIndex(max(0, self.sl.findData(spec.slope)))
        for w in (self.f, self.k, self.sl):
            lay.addWidget(w)
        self.f.valueChanged.connect(self._sync)
        self.k.currentIndexChanged.connect(lambda *_: self.changed.emit())
        self.sl.currentIndexChanged.connect(lambda *_: self.changed.emit())
        self._sync()

    def _sync(self):
        on = self.f.value() > 0
        self.k.setEnabled(on)
        self.sl.setEnabled(on)
        self.changed.emit()

    def spec(self) -> FilterSpec:
        if self.f.value() <= 0:
            return FilterSpec("none", 1000.0, 24)
        return FilterSpec(self.k.currentData(), float(self.f.value()), int(self.sl.currentData()))


DEFAULT_XO = {  # типовые желаемые акустические кроссоверы: (HPF, LPF); пользователь правит под себя
    "tweeter": (("linkwitz_riley", 3000, 24), None),
    "midrange": (("linkwitz_riley", 300, 24), ("linkwitz_riley", 3000, 24)),
    "midbass": (("linkwitz_riley", 80, 24), ("linkwitz_riley", 3000, 24)),
    "woofer": (("linkwitz_riley", 60, 24), ("linkwitz_riley", 400, 24)),
    "fullrange": (("linkwitz_riley", 80, 24), None),
    "subwoofer": (None, ("linkwitz_riley", 80, 24)),
    "rear_fill": (("linkwitz_riley", 80, 24), None),
}
SIDE_NAMES = {"L": "левый", "R": "правый", "C": "общий"}
SIDE_WORD = {"L": "лев", "R": "прав", "C": ""}


def _fs(t):
    return FilterSpec(t[0], float(t[1]), int(t[2])) if t else FilterSpec()


class SystemStep(QWidget):
    """Шаг 1: набор излучателей (шаблон или собственный) и желаемые акустические кроссоверы."""

    changed = Signal()

    def __init__(self, win):
        super().__init__()
        self.win = win
        self._rows: list = []
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.addWidget(_title("Что играет в вашей машине?",
                              "Выберите готовый набор или соберите свой: добавляйте и удаляйте излучатели, задавайте желаемые акустические "
                              "кроссоверы. DSP — Awave A10D: цифровые фильтры программа подберёт сама с учётом естественных спадов динамиков."))
        tl = QHBoxLayout()
        tl.setSpacing(10)
        for key, name, sub in TEMPLATES:
            b = QPushButton(f"{name}\n{sub}")
            b.setProperty("kind", "tile")
            b.setMinimumHeight(64)
            b.setCursor(Qt.PointingHandCursor)
            b.clicked.connect(lambda _=False, k=key: self.apply_template(k))
            tl.addWidget(b)
        empty = QPushButton("Своя система\nначать с пустого списка")
        empty.setProperty("kind", "tile")
        empty.setMinimumHeight(64)
        empty.setCursor(Qt.PointingHandCursor)
        empty.clicked.connect(self.start_empty)
        tl.addWidget(empty)
        demo = QPushButton("Попробовать на демо\nсинтетическая машина с замерами")
        demo.setProperty("kind", "tile")
        demo.setMinimumHeight(64)
        demo.setCursor(Qt.PointingHandCursor)
        demo.clicked.connect(win.on_demo)
        tl.addWidget(demo)
        root.addLayout(tl)
        bar = QHBoxLayout()
        self.add_btn = QPushButton("＋ Добавить излучатель")
        self.add_btn.setProperty("kind", "primary")
        self.add_btn.setCursor(Qt.PointingHandCursor)
        menu = QMenu(self.add_btn)
        for drv, ru in DRIVERS.items():
            if drv == "subwoofer":
                menu.addAction(f"{ru}", lambda d=drv: self.add_channel(d, "C"))
            else:
                sub_m = menu.addMenu(ru)
                sub_m.addAction("левый", lambda d=drv: self.add_channel(d, "L"))
                sub_m.addAction("правый", lambda d=drv: self.add_channel(d, "R"))
                sub_m.addAction("оба (левый и правый)", lambda d=drv: (self.add_channel(d, "L"), self.add_channel(d, "R")))
        self.add_btn.setMenu(menu)
        bar.addWidget(self.add_btn)
        self.count = label("", "muted")
        bar.addWidget(self.count)
        bar.addStretch(1)
        root.addLayout(bar)
        self.box = QWidget()
        self.grid = QGridLayout(self.box)
        self.grid.setContentsMargins(0, 4, 0, 0)
        self.grid.setHorizontalSpacing(10)
        self.grid.setVerticalSpacing(6)
        self.grid.setAlignment(Qt.AlignTop)
        root.addWidget(_scroll(self.box), 1)
        self.note = label("", "hint", wrap=True)
        root.addWidget(self.note)

    # --- набор каналов ---
    def _set_defaults(self, c):
        hp, lp = DEFAULT_XO.get(c.driver, (None, None))
        c.xo_hp, c.xo_lp = _fs(hp), _fs(lp)
        c.hp, c.lp = FilterSpec(), FilterSpec()
        c.bypass = True
        c.meas_ch, c.use_ch = 1, (2 if c.driver == "subwoofer" else 1)

    def apply_template(self, key):
        self.win.project.channels = preset_channels(key)
        for c in self.win.project.channels:
            c.xo_hp = FilterSpec(c.hp.kind, c.hp.freq, c.hp.slope) if c.hp.active else FilterSpec()
            c.xo_lp = FilterSpec(c.lp.kind, c.lp.freq, c.lp.slope) if c.lp.active else FilterSpec()
            c.hp, c.lp = FilterSpec(), FilterSpec()
            c.bypass = True
            if c.driver == "subwoofer":
                c.use_ch = 2
        self.win.result = None
        self.rebuild()
        self.changed.emit()

    def start_empty(self):
        self.win.project.channels = []
        self.win.result = None
        self.rebuild()
        self.changed.emit()
        self.win.notify("Список пуст. Добавьте излучатели кнопкой «Добавить излучатель».")

    def _has_sub(self):
        return any(c.driver == "subwoofer" for c in self.win.project.channels)

    def add_channel(self, driver, side):
        from ..core.model import Channel

        if driver == "subwoofer" and self._has_sub():
            self.win.notify("Поддерживается один сабвуфер — он уже есть в списке.")
            return
        names = {c.name for c in self.win.project.channels}
        base = DRIVERS[driver] + (f" {SIDE_WORD[side]}" if SIDE_WORD[side] else "")
        nm, k = base, 2
        while nm in names:
            nm, k = f"{base} {k}", k + 1
        c = Channel(nm, side, driver)
        self._set_defaults(c)
        self.win.project.channels.append(c)
        self.win.result = None
        self.rebuild()
        self.changed.emit()

    def remove_channel(self, c):
        self.win.project.channels = [x for x in self.win.project.channels if x is not c]
        self.win.result = None
        self.rebuild()
        self.changed.emit()

    def rebuild(self):
        while self.grid.count():
            it = self.grid.takeAt(0)
            w_ = it.widget()
            if w_ is not None:
                w_.hide()
                w_.setParent(None)
                w_.deleteLater()
        self._rows = []
        chs = self.win.project.channels
        n_on = sum(1 for c in chs if c.enabled)
        self.count.setText(f"Излучателей: {n_on}" + (f" (отключено: {len(chs) - n_on})" if len(chs) != n_on else ""))
        if not chs:
            self.grid.addWidget(label("Список пуст. Выберите готовый набор выше или добавьте излучатели вручную.", "muted"), 0, 0)
            return
        heads = ("", "Название", "Тип", "Сторона", "HPF акустический: Hz · тип · slope", "LPF акустический: Hz · тип · slope", "Выходов DSP: замер → работа", "")
        for j, h in enumerate(heads):
            self.grid.addWidget(label(h, "muted"), 0, j)
        for i, c in enumerate(chs, start=1):
            en = QCheckBox()
            en.setChecked(c.enabled)
            en.setToolTip("Участвует в настройке")
            name = QLineEdit(c.name)
            name.setMinimumWidth(150)
            typ = QComboBox()
            for k_, ru in DRIVERS.items():
                typ.addItem(ru, k_)
            typ.setCurrentIndex(max(0, typ.findData(c.driver)))
            side = QComboBox()
            for k_, ru in SIDE_NAMES.items():
                side.addItem(ru, k_)
            side.setCurrentIndex(max(0, side.findData(c.side)))
            if c.driver == "subwoofer":
                side.setEnabled(False)
                side.setToolTip("Сабвуфер один и общий для обеих сторон")
            hp, lp = XoRow(c.xo_hp), XoRow(c.xo_lp)
            meas, use = QSpinBox(), QSpinBox()
            for sp, v in ((meas, c.meas_ch), (use, c.use_ch)):
                sp.setRange(1, 4)
                sp.setValue(v)
            lvl = QWidget()
            ll = QHBoxLayout(lvl)
            ll.setContentsMargins(0, 0, 0, 0)
            ll.addWidget(meas)
            ll.addWidget(label("→"))
            ll.addWidget(use)
            lvl.setToolTip("Сабвуфер обычно подключают на 2 выхода, а замеряют с одного — чтобы микрофон не ушёл в клип. "
                           "К уровню добавится +6 dB (когерентное сложение), gain рассчитывается для рабочего режима.")
            rm = QPushButton("✕")
            rm.setProperty("kind", "flat")
            rm.setFixedWidth(30)
            rm.setToolTip("Удалить излучатель из списка")
            rm.clicked.connect(lambda _=False, c=c: self.remove_channel(c))
            for j, wdg in enumerate((en, name, typ, side, hp, lp, lvl if c.driver == "subwoofer" else label(""), rm)):
                self.grid.addWidget(wdg, i, j)
            self._rows.append((c, en, name, hp, lp, meas, use))
            for sig in (en.toggled, name.textChanged, hp.changed, lp.changed, meas.valueChanged, use.valueChanged):
                sig.connect(self._push)
            typ.currentIndexChanged.connect(lambda *_a, c=c, t=typ: self._type(c, t.currentData()))
            side.currentIndexChanged.connect(lambda *_a, c=c, sd=side: self._side(c, sd.currentData()))
        self.grid.setColumnStretch(8, 1)
        self.note.setText("Желаемые кроссоверы — это то, что вы хотите получить АКУСТИЧЕСКИ; цифровые фильтры DSP программа выберет сама. "
                          "Частота «нет» — граница не нужна. Сабвуфер поддерживается один.")

    def _type(self, c, drv):
        if drv == c.driver:
            return
        if drv == "subwoofer" and self._has_sub():
            self.win.notify("Поддерживается один сабвуфер — он уже есть в списке.")
            self.rebuild()
            return
        c.driver = drv
        if drv == "subwoofer":
            c.side = "C"
        elif c.side == "C":
            c.side = "L"
        self._set_defaults(c)
        self.win.result = None
        self.rebuild()
        self.changed.emit()

    def _side(self, c, side):
        c.side = side
        self.win.result = None
        self.changed.emit()

    def _push(self, *_):
        try:
            for c, en, name, hp, lp, meas, use in self._rows:
                c.enabled, c.name = en.isChecked(), name.text().strip() or c.name
                c.xo_hp, c.xo_lp = hp.spec(), lp.spec()
                c.meas_ch, c.use_ch = meas.value(), use.value()
        except RuntimeError:  # сигнал от строки, которую перестраивает rebuild(): виджеты уже удалены — актуальный _push придёт следом
            return
        self.win.result = None
        self.changed.emit()


class FilesStep(QWidget):
    """Шаг 2: на каждый излучатель — свип и MMM; общая целевая кривая."""

    changed = Signal()

    def __init__(self, win):
        super().__init__()
        self.win = win
        self._slots: list = []
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        self.setAcceptDrops(True)
        root.addWidget(_title("Загрузите замеры",
                              "Для каждого излучателя нужны два файла: обычный свип (время и фаза, место водителя) и MMM "
                              "(усреднение по позициям — уровни и эквализация). Файлы можно перетащить в ячейки."))
        bar = QHBoxLayout()
        for text, kind in (("Свипы из проекта .mdat…", "sweep"), ("MMM из проекта .mdat…", "mmm")):
            b = QPushButton(text)
            b.setToolTip("REW-проект с несколькими измерениями: названия измерений сопоставятся с названиями излучателей")
            b.clicked.connect(lambda _=False, k=kind: self.assign_from_mdat(k))
            bar.addWidget(b)
        bar.addStretch(1)
        self.summary = label("", "muted")
        bar.addWidget(self.summary)
        root.addLayout(bar)
        self.box = QWidget()
        self.lay = QGridLayout(self.box)
        self.lay.setContentsMargins(0, 4, 0, 0)
        self.lay.setHorizontalSpacing(10)
        self.lay.setVerticalSpacing(6)
        self.lay.setAlignment(Qt.AlignTop)
        sc = _scroll(self.box)
        sc.setAcceptDrops(True)
        sc.viewport().setAcceptDrops(True)
        for wdg in (sc, sc.viewport(), self.box):
            wdg.installEventFilter(self)
        root.addWidget(sc, 1)
        self.chart = LineChart()
        self.chart.setMinimumHeight(190)
        self.chart.setMaximumHeight(240)
        root.addWidget(self.chart)
        self._cache: dict = {}
        self._sel = None
        self._target_curve = None
        tr = QHBoxLayout()
        tr.addWidget(label("Целевая кривая", "h3"))
        self.target = QLineEdit()
        self.target.setPlaceholderText("файл .txt: частота, dB — пусто = плоская")
        self.target.editingFinished.connect(self._target)
        tb = QPushButton("Выбрать…")
        tb.clicked.connect(self.pick_target)
        tr.addWidget(self.target, 1)
        tr.addWidget(tb)
        root.addLayout(tr)

    # --- перетаскивание на любое место страницы: файлы раскладываются по ячейкам автоматически ---
    def eventFilter(self, obj, ev):
        t = ev.type()
        if t in (QEvent.DragEnter, QEvent.DragMove):
            if dropped_paths(ev.mimeData()):
                ev.acceptProposedAction()
                return True
        elif t == QEvent.Drop:
            paths = dropped_paths(ev.mimeData())
            if paths:
                ev.acceptProposedAction()
                self.drop_files(paths)
                return True
        return super().eventFilter(obj, ev)

    def dragEnterEvent(self, e):
        if dropped_paths(e.mimeData()):
            e.acceptProposedAction()

    dragMoveEvent = dragEnterEvent

    def dropEvent(self, e):
        paths = dropped_paths(e.mimeData())
        if paths:
            e.acceptProposedAction()
            self.drop_files(paths)

    @staticmethod
    def _norm(t: str) -> str:
        return "".join(ch for ch in t.lower() if ch.isalnum())

    def drop_files(self, paths):
        """Файл → ячейка: вид (MMM или свип) по слову «mmm» в имени, излучатель — по совпадению названия; иначе первая пустая ячейка."""
        done, left = 0, []
        for path in paths:
            base = self._norm(os.path.splitext(os.path.basename(path))[0])
            kind_mmm = "mmm" in base
            target = None
            best = 0
            for c, sw, mm in self._slots:
                nm = self._norm(c.name)
                if nm and nm in base and len(nm) > best:
                    best, target = len(nm), (mm if kind_mmm else sw)
            if target is None:
                for c, sw, mm in self._slots:
                    slot = mm if kind_mmm else sw
                    if not slot.value()[0]:
                        target = slot
                        break
            if target is None:
                left.append(path)
                continue
            target.set_value(path, -1)
            done += 1
        msg = f"Перетащено файлов: {done} из {len(paths)}."
        if left:
            msg += " Не хватило свободных ячеек для: " + ", ".join(os.path.basename(x) for x in left)
        if done and not any("mmm" in self._norm(os.path.basename(x)) for x in paths) and len(paths) > 1:
            msg += " Проверьте соответствие файлов и излучателей."
        self.win.notify(msg)

    def pick_target(self):
        p, _ = QFileDialog.getOpenFileName(self, "Целевая кривая", "", "Текст (*.txt *.csv *.target);;Все файлы (*)")
        if p:
            self.target.setText(p)
            self._target()

    def _target(self):
        self.win.project.settings.target_file = self.target.text().strip()
        self._target_curve = None
        tf = self.win.project.settings.target_file
        if tf and os.path.isfile(tf):
            self.win.engine.request("inspect_target", {"path": tf}, on_result=self._target_ok,
                                    on_error=lambda m, u: self.win.notify("Целевая кривая: " + m))
        self._plot()
        self.changed.emit()

    def _target_ok(self, d):
        self._target_curve = (d["f"], d["db"])
        self._plot()

    # --- предпросмотр: выбранный излучатель (свип, MMM) и целевая кривая ---
    def select(self, c):
        self._sel = c
        for k, path, idx in (("sw", c.file, c.meas_index), ("mm", c.mmm_file, c.mmm_index)):
            key = (path, idx)
            if path and os.path.isfile(path) and key not in self._cache:
                self._cache[key] = None
                self.win.engine.request("preview", {"path": path, "index": idx},
                                        on_result=lambda d, key=key: (self._cache.__setitem__(key, d), self._plot()),
                                        on_error=lambda m, u, key=key: self._cache.__setitem__(key, {"err": m}))
        self._plot()

    def _plot(self):
        c = self._sel
        col = theme.colors()
        series, title = [], "Выберите излучатель в списке, чтобы увидеть его замеры"
        if c is not None:
            title = f"{c.name}: АЧХ замеров"
            ref = None
            for lab_, path, idx, color in (("свип", c.file, c.meas_index, col["accent"]), ("MMM", c.mmm_file, c.mmm_index, col["ok"])):
                d = self._cache.get((path, idx))
                if d and "f" in d:
                    series.append({"x": d["f"], "y": d["db"], "color": color, "label": lab_})
                    ref = ref or d
            if self._target_curve and ref:
                tf, tdb = self._target_curve
                import bisect

                def at(fx, xs, ys):
                    i = min(max(bisect.bisect_left(xs, fx), 1), len(xs) - 1)
                    return ys[i - 1] + (ys[i] - ys[i - 1]) * (fx - xs[i - 1]) / max(xs[i] - xs[i - 1], 1e-9)

                off = at(1000.0, ref["f"], ref["db"]) - at(1000.0, tf, tdb) if ref["f"][0] <= 1000 <= ref["f"][-1] else 0.0
                series.append({"x": tf, "y": [v + off for v in tdb], "color": col["warn"], "label": "цель (по уровню на 1 kHz)", "dash": True})
        self.chart.set_data(title, series, ylabel="dB")

    def rebuild(self):
        while self.lay.count():
            it = self.lay.takeAt(0)
            w_ = it.widget()
            if w_ is not None:
                w_.hide()
                w_.setParent(None)
                w_.deleteLater()
        self._slots = []
        self.target.setText(self.win.project.settings.target_file)
        act = [c for c in self.win.project.channels if c.enabled]
        if not act:
            self.lay.addWidget(label("Сначала выберите систему на первом шаге.", "muted"), 0, 0)
            return
        for j, h in enumerate(("Излучатель", "Свип (время, фаза)", "MMM (уровни, EQ)")):
            self.lay.addWidget(label(h, "muted"), 0, j)
        for i, c in enumerate(act, start=1):
            nm = QWidget()
            nl = QHBoxLayout(nm)
            nl.setContentsMargins(0, 0, 0, 0)
            ic = QLabel("●")
            ic.setStyleSheet(f"color:{theme.colors()[DRV_COLOR.get(c.driver, 'drv_fullrange')]}; font-size:14pt;")
            nl.addWidget(ic)
            sel = QPushButton(c.name)
            sel.setProperty("kind", "flat")
            sel.setCursor(Qt.PointingHandCursor)
            sel.setToolTip("Показать замеры этого излучателя на графике ниже")
            sel.clicked.connect(lambda _=False, c=c: self.select(c))
            nl.addWidget(sel)
            sw = FileSlot(self.win.engine, "Перетащите свип")
            mm = FileSlot(self.win.engine, "Перетащите MMM")
            sw.set_value(c.file, c.meas_index, emit=False)
            mm.set_value(c.mmm_file, c.mmm_index, emit=False)
            sw.changed.connect(lambda c=c, s=sw: self._store(c, s, False))
            mm.changed.connect(lambda c=c, s=mm: self._store(c, s, True))
            self.lay.addWidget(nm, i, 0)
            self.lay.addWidget(sw, i, 1)
            self.lay.addWidget(mm, i, 2)
            self._slots.append((c, sw, mm))
        self.lay.setColumnStretch(1, 1)
        self.lay.setColumnStretch(2, 1)
        self._count()
        self._sel = act[0]
        for c_ in act:
            if c_.file or c_.mmm_file:
                self._sel = c_
                break
        self.select(self._sel)
        if self.win.project.settings.target_file and self._target_curve is None:
            self._target()

    def _store(self, c, slot, mmm):
        path, idx = slot.value()
        if mmm:
            c.mmm_file, c.mmm_index = path, idx
        else:
            c.file, c.meas_index = path, idx
        self._count()
        self.select(c)
        self.changed.emit()

    def _count(self):
        n = len(self._slots)
        sw = sum(1 for c, *_ in self._slots if c.file)
        mm = sum(1 for c, *_ in self._slots if c.mmm_file)
        self.summary.setText(f"Свип: {sw} из {n}  ·  MMM: {mm} из {n}")

    def assign_from_mdat(self, kind):
        path, _ = QFileDialog.getOpenFileName(self, "Проект REW", "", "Проект REW (*.mdat)")
        if not path:
            return
        self.win.engine.request("inspect", {"path": path, "index": 0},
                                on_result=lambda d, p=path, k=kind: self._assign(p, k, d),
                                on_error=lambda m, u: self.win.notify(m))

    def _assign(self, path, kind, d):
        idx, mode = match_titles([c.name for c, *_ in self._slots], d["titles"])
        done = 0
        for (c, sw, mm), j in zip(self._slots, idx):
            if j is not None:
                (sw if kind == "sweep" else mm).set_value(path, j)
                done += 1
        if not done:
            self.win.notify("Названия измерений не совпали с названиями излучателей — назначьте файлы вручную.")
        elif mode == "order":
            self.win.notify(f"Названия не совпали — измерения назначены по порядку ({done}). Проверьте соответствие.")
        else:
            self.win.notify(f"Назначено: {done} из {len(self._slots)}.")


class RunStep(QWidget):
    """Шаг 3: проверка готовности, несколько понятных параметров и одна большая кнопка."""

    changed = Signal()

    def __init__(self, win):
        super().__init__()
        self.win = win
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(10)
        root.addWidget(_title("Автонастройка",
                              "Одна кнопка: программа выберет цифровые кроссоверы, выровняет АЧХ по целевой кривой (PEQ), подберёт "
                              "delay, polarity, phase rotation и gain и проверит запас до клипа."))
        self.check = QLabel()
        self.check.setWordWrap(True)
        self.check.setTextFormat(Qt.RichText)
        root.addWidget(self.check)
        opts = QWidget()
        og = QGridLayout(opts)
        og.setContentsMargins(0, 0, 0, 0)
        og.setHorizontalSpacing(14)
        og.setVerticalSpacing(8)
        self.q = QComboBox()
        for k, t in (("rbj", "RBJ Q (Awave A10D)"), ("classic", "Классический Q"), ("symmetric", "Симметричный Q")):
            self.q.addItem(t, k)
        self.clip = QComboBox()
        self.clip.addItem("Строгая: клип невозможен на любом сигнале", "strict")
        self.clip.addItem("По пику АЧХ (только для синуса)", "tone")
        self.tol = _spin(0.5, 3.0, 1.5, " dB", 0.1, 1)
        self.ap = QCheckBox("Использовать all-pass для доводки фаз на кроссоверах")
        self.ap.setToolTip("Включайте, только если ваш DSP поддерживает all-pass. Принимается лишь при заметном улучшении суммы.")
        self.rot = QCheckBox("Использовать phase rotation")
        self.rot.setChecked(True)
        rows = (("Тип Q в PEQ", self.q), ("Защита от клипа", self.clip), ("Допуск к цели, ±", self.tol))
        for i, (t, w) in enumerate(rows):
            og.addWidget(label(t, "muted"), i, 0)
            og.addWidget(w, i, 1)
        og.addWidget(self.rot, 3, 0, 1, 2)
        og.addWidget(self.ap, 4, 0, 1, 2)
        og.setColumnStretch(2, 1)
        root.addWidget(opts)
        for sig in (self.q.currentIndexChanged, self.clip.currentIndexChanged, self.tol.valueChanged, self.ap.toggled, self.rot.toggled):
            sig.connect(lambda *_: self.apply())
        self.btn = QPushButton("Настроить автоматически")
        self.btn.setProperty("kind", "primary")
        self.btn.setMinimumHeight(56)
        self.btn.setCursor(Qt.PointingHandCursor)
        f = self.btn.font()
        f.setPointSizeF(13)
        f.setBold(True)
        self.btn.setFont(f)
        self.btn.clicked.connect(win.on_run)
        root.addWidget(self.btn)
        self.stage = label("", "muted")
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(8)
        self.bar.setVisible(False)
        root.addWidget(self.bar)
        self.stage_box = QWidget()
        sl = QVBoxLayout(self.stage_box)
        sl.setContentsMargins(0, 4, 0, 0)
        sl.setSpacing(4)
        self.stage_lbls = []
        for name, _t in STAGES:
            lb = QLabel()
            lb.setTextFormat(Qt.RichText)
            sl.addWidget(lb)
            self.stage_lbls.append(lb)
        self.stage_box.setVisible(False)
        root.addWidget(self.stage_box)
        root.addWidget(self.stage)
        self._t0 = 0.0
        root.addStretch(1)
        self._paint_stages(-1)

    def apply(self):
        self._write()
        self.changed.emit()

    def _write(self):
        s = self.win.project.settings
        s.peq_q_type, s.clip_mode, s.eq_tol_db = self.q.currentData(), self.clip.currentData(), float(self.tol.value())
        s.use_allpass, s.use_rotation = self.ap.isChecked(), self.rot.isChecked()
        s.auto_gain = s.auto_xo = s.auto_eq = True
        s.peq_bands = 31

    def refresh(self):
        self._write()
        act = [c for c in self.win.project.channels if c.enabled]
        miss_sw = [c.name for c in act if not (c.file and os.path.isfile(c.file))]
        miss_mm = [c.name for c in act if not (c.mmm_file and os.path.isfile(c.mmm_file))]
        c_ = theme.colors()
        lines = []
        ok_ = bool(act) and not miss_sw
        lines.append(f"<span style='color:{c_['ok'] if act else c_['err']}'>●</span> Излучателей: <b>{len(act)}</b>")
        lines.append(f"<span style='color:{c_['ok'] if not miss_sw else c_['err']}'>●</span> Свипы: " +
                     ("все на месте" if not miss_sw else "не хватает — " + ", ".join(miss_sw)))
        lines.append(f"<span style='color:{c_['ok'] if not miss_mm else c_['warn']}'>●</span> MMM: " +
                     ("все на месте" if not miss_mm else "нет для " + ", ".join(miss_mm) + " — EQ по одной точке менее надёжна"))
        tf = self.win.project.settings.target_file
        lines.append(f"<span style='color:{c_['ok'] if tf else c_['warn']}'>●</span> Целевая кривая: " + (os.path.basename(tf) if tf else "не задана — будет плоской"))
        self.check.setText("<br>".join(lines))
        self.btn.setEnabled(ok_ and not self.bar.isVisible())

    def busy(self, on: bool):
        import time

        self.bar.setVisible(on)
        self.stage_box.setVisible(on)
        self.btn.setEnabled(not on)
        self.btn.setText("Идёт расчёт… не закрывайте окно" if on else "Настроить автоматически")
        if on:
            self._t0 = time.time()
            self._paint_stages(0)
        else:
            self.stage.setText("")

    def _paint_stages(self, cur: int):
        c_ = theme.colors()
        for i, ((name, _t), lb) in enumerate(zip(STAGES, self.stage_lbls)):
            if i < cur:
                lb.setText(f"<span style='color:{c_['ok']}'>✓</span>&nbsp; {name}")
            elif i == cur:
                lb.setText(f"<span style='color:{c_['accent']}'>●</span>&nbsp; <b>{name}</b>")
            else:
                lb.setText(f"<span style='color:{c_['muted']}'>○&nbsp; {name}</span>")

    def progress(self, msg: str, frac: float):
        import time

        frac = max(0.0, min(1.0, frac))
        self.bar.setValue(int(frac * 1000))
        cur = 0
        for i, (_n, t) in enumerate(STAGES):
            if frac >= t:
                cur = i
        self._paint_stages(cur)
        el = time.time() - self._t0
        eta = f", осталось ≈ {int(el * (1 - frac) / frac)} с" if frac > 0.08 else ""
        self.stage.setText(f"{msg}  ·  {int(frac * 100)}%  ·  прошло {int(el)} с{eta}")


class ResultStep(QWidget):
    def __init__(self, win):
        super().__init__()
        self.win = win
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(8)
        head = QHBoxLayout()
        head.addWidget(_title("Результат", "Значения для ввода в DSP и проверка по целевой кривой."), 1)
        self.b_export = QPushButton("Сохранить результаты…")
        self.b_export.clicked.connect(win.on_export)
        self.b_expert = QPushButton("Расширенный режим")
        self.b_expert.setToolTip("Старый мастер: ручные параметры, проверка по новым замерам, калибровка rotation")
        self.b_expert.clicked.connect(win.open_expert)
        head.addWidget(self.b_export)
        head.addWidget(self.b_expert)
        root.addLayout(head)
        self.empty = label("Результата пока нет. Выполните автонастройку на предыдущем шаге.", "muted")
        root.addWidget(self.empty)
        self.table = QTableWidget(0, 9)
        self.table.setHorizontalHeaderLabels(["Channel", "Delay, ms", "Polarity", "Phase rotation", "Gain, dB", "HPF", "LPF", "PEQ", "All-pass"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.tabs = QTabWidget()
        tp = QWidget()
        tl = QVBoxLayout(tp)
        tl.setContentsMargins(0, 10, 0, 0)
        tl.addWidget(label("Введите эти значения в DSP. PEQ-секции — на вкладке «Эквализация и сумма» → «Все секции PEQ».", "hint", wrap=True))
        tl.addWidget(self.table, 1)
        self.eq = EqView(win)
        self.eq.hide_verdict = True  # общий вердикт показывается над вкладками
        self.tabs.addTab(self.eq, "Эквализация и сумма")
        self.tabs.addTab(tp, "Таблица для DSP")
        self.conf = QWidget()
        self.conf_lay = QVBoxLayout(self.conf)
        self.conf_lay.setContentsMargins(4, 10, 4, 10)
        self.conf_lay.setSpacing(6)
        self.tabs.addTab(_scroll(self.conf), "Достоверность и что делать дальше")
        self.vt = QWidget()
        vl = QVBoxLayout(self.vt)
        vl.setContentsMargins(4, 10, 4, 10)
        vl.setSpacing(8)
        vl.addWidget(label("После ввода значений в DSP снимите свип каждого излучателя заново (те же условия и тот же микрофон). "
                           "Программа сравнит замер с прогнозом: АЧХ, уровень, время прихода и полярность.", "hint", wrap=True))
        vb = QHBoxLayout()
        self.b_vt = QPushButton("Выбрать новые замеры…")
        self.b_vt.setProperty("kind", "primary")
        self.b_vt.setToolTip("Файлы свипа (txt) по одному на излучатель — имя файла должно содержать название излучателя — или один проект .mdat")
        self.b_vt.clicked.connect(self.pick_verify)
        vb.addWidget(self.b_vt)
        vb.addStretch(1)
        vl.addLayout(vb)
        self.vt_out = QWidget()
        self.vt_lay = QVBoxLayout(self.vt_out)
        self.vt_lay.setContentsMargins(0, 0, 0, 0)
        self.vt_lay.setSpacing(6)
        vl.addWidget(self.vt_out)
        vl.addStretch(1)
        self.tabs.addTab(_scroll(self.vt), "Проверка после настройки")
        self.verdict = QWidget()
        self.verdict_lay = QVBoxLayout(self.verdict)
        self.verdict_lay.setContentsMargins(0, 0, 0, 0)
        root.insertWidget(1, self.verdict)
        root.addWidget(self.tabs, 1)
        self.tabs.setVisible(False)

    # --- проверка после настройки ---
    def _vt_clear(self):
        while self.vt_lay.count():
            it = self.vt_lay.takeAt(0)
            w_ = it.widget()
            if w_ is not None:
                w_.hide()
                w_.setParent(None)
                w_.deleteLater()

    def _vt_msg(self, text, kind="muted"):
        self._vt_clear()
        self.vt_lay.addWidget(label(text, kind, wrap=True))

    def pick_verify(self):
        if not self.win.result:
            return
        paths, _ = QFileDialog.getOpenFileNames(self, "Новые замеры после настройки", "", "Замеры REW (*.txt *.mdat);;Все файлы (*)")
        if paths:
            self.verify_files(paths)

    def verify_files(self, paths):
        chs = [c for c in self.win.project.channels if c.enabled]
        names = [c.name for c in chs]
        if len(paths) == 1 and paths[0].lower().endswith(".mdat"):
            self._vt_msg("Читаю проект REW…")
            self.win.engine.request("inspect", {"path": paths[0], "index": 0},
                                    on_result=lambda d, p=paths[0]: self._verify_assign(chs, [(p, j) for j in range(len(d["titles"]))], d["titles"]),
                                    on_error=lambda m, u=False: self._vt_msg(m, "err"))
        else:
            stems = [os.path.splitext(os.path.basename(p))[0] for p in paths]
            self._verify_assign(chs, [(p, -1) for p in paths], stems)

    def _verify_assign(self, chs, specs, titles):
        idx, _mode = match_titles([c.name for c in chs], titles)
        miss = [c.name for c, j in zip(chs, idx) if j is None]
        if miss:
            self._vt_msg("Не найден новый замер для: " + ", ".join(miss) + ". Название излучателя должно входить в имя файла (или в название измерения в .mdat).", "err")
            return
        new = [{"file": specs[j][0], "index": specs[j][1]} for j in idx]
        d = self.win.result
        slim = {"channels": d["channels"], "tune": {"channels": [{"name": c["name"], "hp": c["hp"], "lp": c["lp"], "bands": c["bands"]} for c in d["tune"]["channels"]]}}
        self.b_vt.setEnabled(False)
        self._vt_msg("Сравниваю с прогнозом…")
        self.win.engine.request("verify_tune", {"project": self.win.project.to_dict(), "result": slim, "new": new},
                                on_result=self._verify_done, on_error=lambda m, u=False: (self.b_vt.setEnabled(True), self._vt_msg(m, "err")))

    def _verify_done(self, v):
        self.b_vt.setEnabled(True)
        self._vt_clear()
        c_ = theme.colors()
        self.vt_lay.addWidget(banner("ok" if v["ok"] else "warn",
                                     "Замеры совпадают с прогнозом: настройки введены верно." if v["ok"]
                                     else f"Расхождения с прогнозом в каналах: {v['n_bad']}. Подробности ниже."))
        for r in v["channels"]:
            col = c_["ok"] if r["ok"] else c_["warn"]
            if not r["reliable"]:
                col = c_["muted"]
            t = (f"<b>{r['name']}</b>: уровень {r['level_err_db']:+.1f} dB, АЧХ до {r['max_db']:.1f} dB, "
                 f"время {r['arrival_err_ms']:+.2f} ms, фаза rms {r['phase_rms_deg']:.0f}°, SNR {r['snr_db']:.0f} dB")
            if r["advice"]:
                t += "<br><span style='color:%s'>Что делать: %s.</span>" % (c_["muted"], "; ".join(r["advice"]))
            lb = QLabel(f"<span style='color:{col}'>●</span>&nbsp; {t}")
            lb.setTextFormat(Qt.RichText)
            lb.setWordWrap(True)
            self.vt_lay.addWidget(lb)

    def show_result(self, d: dict):
        self._vt_clear()
        self.empty.setVisible(False)
        self.tabs.setVisible(True)
        tune = {c["name"]: c for c in d["tune"]["channels"]}
        rows = d["rows"]
        self.table.setRowCount(len(rows))
        c_ = theme.colors()
        bold = QFont(self.table.font())
        bold.setBold(True)

        def xo(sp):
            return f"{KIND_SHORT.get(sp['kind'], sp['kind'])} {sp['freq']:.0f} / {sp['slope']}" if sp and sp.get("kind") not in (None, "none") else "—"

        for i, r in enumerate(rows):
            t = tune.get(r[0], {})
            bands = t.get("bands", [])
            n_ap = sum(1 for b in bands if b["kind"] == "allpass")
            vals = [r[0], r[3], r[4], r[5], r[6], xo(t.get("hp")), xo(t.get("lp")), str(len(bands) - n_ap), str(n_ap) if n_ap else "—"]
            for j, v in enumerate(vals):
                it = QTableWidgetItem(v)
                if j:
                    it.setTextAlignment(Qt.AlignCenter)
                if j in (1, 2, 3, 4):
                    it.setFont(bold)
                if j == 1:
                    it.setForeground(QColor(c_["accent"]))
                self.table.setItem(i, j, it)
        self.table.verticalHeader().setDefaultSectionSize(30)
        self.eq.show_tune(d)
        self._confidence(d)

    # --- достоверность результата: что подтверждено, что вызывает сомнения, что делать дальше ---
    @staticmethod
    def _advice(w: str) -> str:
        lw = w.lower()
        if "сигнал/шум" in lw:
            return "Повторите замер громче или более длинным свипом; в тихих участках фаза ненадёжна."
        if "нч-излучатель" in lw:
            return "Для низких частот время прихода известно с точностью около 0,1–0,4 ms: проверьте итог повторным замером."
        if "противореч" in lw or "несогласов" in lw:
            return "Данные противоречивы: проверьте положение микрофона и целостность замера, повторите его."
        return "Проверьте этот канал повторным замером."

    def _clear(self, lay):
        while lay.count():
            it = lay.takeAt(0)
            w_ = it.widget()
            if w_ is not None:
                w_.hide()
                w_.setParent(None)
                w_.deleteLater()

    def _confidence(self, d):
        c_ = theme.colors()
        t = d["tune"]
        tol = t["settings"]["tol_db"]
        sums = t["sum"]
        mx = max((v["max_db"] for v in sums.values()), default=0.0)
        warns = d.get("warnings", [])
        pairs = d.get("pairs", [])
        bad_pairs = [p for p in pairs if p["mean_after"] < 0.9 or p["dip_after_db"] < -1.5]
        itd = d.get("scene", {}).get("itd_after_ms")
        bad_eq = [c["name"] for c in t["channels"] if not c.get("eq", {}).get("within_tol", True)]
        head = min((c["clip"]["headroom_db"] for c in t["channels"]), default=1.0)
        problems = []
        if mx > 2 * tol:
            problems.append(f"сумма отклоняется от цели до {mx:.1f} dB")
        if bad_pairs:
            problems.append("есть кроссоверы с плохой когерентностью")
        if head < 0:
            problems.append("нет запаса до клипа")
        notes = []
        if mx > tol:
            notes.append(f"сумма отклоняется от цели до {mx:.1f} dB (допуск ±{tol:g})")
        if bad_eq:
            notes.append(f"каналов вне допуска EQ: {len(bad_eq)}")
        if warns:
            notes.append(f"предупреждений к данным: {len(warns)}")
        if itd is not None and abs(itd) > 0.05:
            notes.append(f"остаточная разность L/R {itd:+.2f} ms")
        self._clear(self.verdict_lay)
        if problems:
            self.verdict_lay.addWidget(banner("err", "Результат вызывает сомнения: " + "; ".join(problems) + ". Не вводите значения в DSP без проверки — см. вкладку «Достоверность»."))
        elif notes:
            self.verdict_lay.addWidget(banner("warn", "Результат пригоден, но есть замечания: " + "; ".join(notes) + "."))
        else:
            self.verdict_lay.addWidget(banner("ok", "Результат подтверждён внутренними проверками: допуск EQ выдержан, кроссоверы когерентны, запас до клипа есть."))
        L = self.conf_lay
        self._clear(L)

        def head_(text):
            h = label(text, "h3")
            L.addWidget(h)

        def line(color, text):
            lb = QLabel(f"<span style='color:{color}'>●</span>&nbsp; {text}")
            lb.setTextFormat(Qt.RichText)
            lb.setWordWrap(True)
            L.addWidget(lb)

        head_("Замечания к данным")
        if warns:
            for w in warns:
                line(c_["warn"], f"{w}<br><span style='color:{c_['muted']}'>Что делать: {self._advice(w)}</span>")
        else:
            line(c_["ok"], "Замечаний к качеству замеров нет.")
        head_("Согласование кроссоверов")
        if pairs:
            for p in pairs:
                ok_ = p["mean_after"] >= 0.9 and p["dip_after_db"] >= -1.5
                col = c_["ok"] if ok_ else (c_["warn"] if p["mean_after"] >= 0.7 else c_["err"])
                line(col, f"{p['a']} + {p['b']} @ {p['fc']:.0f} Hz: когерентность {p['mean_before']:.2f} → {p['mean_after']:.2f}, провал суммы {p['dip_before_db']:+.1f} → {p['dip_after_db']:+.1f} dB")
        else:
            line(c_["muted"], "Пар соседних излучателей для оценки нет.")
        head_("Спад кроссоверов (зона ±1 октава от среза)")
        zl = [(c["name"], z) for c in t["channels"] for z in c.get("xo_zone", [])]
        if zl:
            for nm, z in zl:
                col = c_["ok"] if z["max_db"] <= tol else (c_["warn"] if z["max_db"] <= 2 * tol else c_["err"])
                line(col, f"{nm}: {z['kind']} {z['freq']:.0f} Hz — отклонение от желаемого спада до {z['max_db']:.1f} dB (rms {z['rms_db']:.1f}), допуск ±{tol:g}")
        else:
            line(c_["muted"], "Желаемых акустических срезов не задано.")
        head_("Сцена")
        sc = d.get("scene", {})
        if sc.get("itd_after_ms") is not None:
            col = c_["ok"] if abs(sc["itd_after_ms"]) <= 0.05 else c_["warn"]
            line(col, f"Разность прихода L/R (200–1600 Hz): {sc['itd_before_ms']:+.2f} → {sc['itd_after_ms']:+.2f} ms (цель 0).")
        for r in d.get("rear", []):
            col = c_["ok"] if 1.5 <= r["after"] <= 4.0 else c_["warn"]
            line(col, f"{r['name']}: запаздывание относительно фронта {r['before']:+.1f} → {r['after']:+.1f} ms (цель 1,5–4 ms).")
        head_("Эквализация и запас")
        line(c_["ok"] if mx <= tol else c_["warn"], f"Сумма каналов против цели: максимум {mx:.2f} dB, допуск ±{tol:g}.")
        line(c_["ok"] if head >= 0 else c_["err"], f"Минимальный запас до клипа: {head:+.1f} dB (режим «{'строгая' if t['clip']['mode'] == 'strict' else 'по пику АЧХ'}»).")
        head_("Что делать дальше")
        steps = [
            "Введите в DSP значения из вкладки «Таблица для DSP»: delay, polarity, phase rotation, gain и кроссоверы (HPF/LPF).",
            "Введите секции PEQ каждого канала (вкладка «Эквализация и сумма» → «Все секции PEQ», можно перенести автоматически).",
            "Снимите замеры тех же излучателей заново и проверьте результат — расчёт сделан по замерам одной точки (место водителя).",
            "Абсолютную полярность системы проверьте отдельно: импульс в REW должен быть положительным.",
        ]
        for i, st in enumerate(steps, 1):
            lb = QLabel(f"<b>{i}.</b>&nbsp; {st}")
            lb.setTextFormat(Qt.RichText)
            lb.setWordWrap(True)
            L.addWidget(lb)
        L.addStretch(1)


class StudioWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.project = Project()
        self.result: dict | None = None
        self.step = 0
        self._expert = None
        self.engine = EngineClient(self)
        self.setWindowTitle(f"{APP_NAME} {__version__}")
        self.setWindowIcon(app_icon())
        self.resize(1280, 840)
        self.setMinimumSize(1060, 700)
        root = QWidget()
        self.setCentralWidget(root)
        outer = QVBoxLayout(root)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        header = QWidget()
        header.setObjectName("header")
        hl = QHBoxLayout(header)
        hl.setContentsMargins(18, 8, 14, 8)
        hl.addWidget(Logo(30))
        hl.addSpacing(16)
        self.stepper = Stepper(STEPS)
        self.stepper.selected.connect(self.go)
        hl.addWidget(self.stepper, 1)
        for text, slot in (("Открыть", self.on_open), ("Сохранить", self.on_save), ("Тема", self.toggle_theme)):
            b = QPushButton(text)
            b.setProperty("kind", "flat")
            b.clicked.connect(slot)
            hl.addWidget(b)
        outer.addWidget(header)
        work = QWidget()
        work.setObjectName("workspace")
        wl = QVBoxLayout(work)
        wl.setContentsMargins(26, 20, 26, 10)
        self.stack = QStackedWidget()
        self.s_system, self.s_files = SystemStep(self), FilesStep(self)
        self.s_run, self.s_result = RunStep(self), ResultStep(self)
        for w in (self.s_system, self.s_files, self.s_run, self.s_result):
            self.stack.addWidget(w)
        wl.addWidget(self.stack, 1)
        foot = QHBoxLayout()
        self.hint = label("", "hint", wrap=True)
        self.back_btn = QPushButton("Назад")
        self.back_btn.clicked.connect(lambda: self.go(self.step - 1))
        self.next_btn = QPushButton("Далее")
        self.next_btn.setProperty("kind", "primary")
        self.next_btn.clicked.connect(lambda: self.go(self.step + 1))
        foot.addWidget(self.hint, 1)
        foot.addWidget(self.back_btn)
        foot.addWidget(self.next_btn)
        wl.addLayout(foot)
        wrap = QWidget()
        wlay = QVBoxLayout(wrap)
        wlay.setContentsMargins(10, 8, 14, 10)
        wlay.addWidget(work)
        outer.addWidget(wrap, 1)
        self.engine_lbl = QLabel("● Расчётный модуль: запуск")
        self.engine_lbl.setProperty("chip", "warn")
        self.statusBar().addPermanentWidget(self.engine_lbl)
        self.engine.ready.connect(lambda v: (set_chip(self.engine_lbl, "● Расчётный модуль готов", "ok")))
        self.engine.failed.connect(lambda m: (set_chip(self.engine_lbl, "● Расчётный модуль недоступен", "err"), self.notify(m)))
        for pg in (self.s_system, self.s_files, self.s_run):
            pg.changed.connect(self._refresh)
        self.s_system.rebuild()
        self.go(0)

    # --- навигация ---
    def notify(self, text, ms=9000):
        self.statusBar().showMessage(text, ms)

    def _active(self):
        return [c for c in self.project.channels if c.enabled]

    def _ready_sweeps(self):
        a = self._active()
        return bool(a) and all(c.file and os.path.isfile(c.file) for c in a)

    def _can(self, i):
        if i >= 1 and not self._active():
            return False, "Сначала выберите систему или добавьте излучатели."
        if i >= 1:
            names = [c.name for c in self._active()]
            if len(set(names)) != len(names):
                return False, "Названия излучателей должны быть разными."
            if sum(1 for c in self._active() if c.driver == "subwoofer") > 1:
                return False, "Поддерживается один сабвуфер."
        if i >= 2 and not self._ready_sweeps():
            return False, "Загрузите свип для каждого излучателя."
        if i == 3 and self.result is None:
            return False, "Результат появится после автонастройки."
        return True, ""

    def go(self, i):
        i = max(0, min(len(STEPS) - 1, i))
        ok, why = self._can(i)
        if not ok:
            self.notify(why)
            return
        self.step = i
        if i == 1:
            self.s_files.rebuild()
        if i == 2:
            self.s_run.refresh()
        self.stack.setCurrentIndex(i)
        self._refresh()

    def _refresh(self):
        done = {0} if self._active() else set()
        if self._ready_sweeps():
            done.add(1)
        if self.result is not None:
            done |= {2, 3}
        self.stepper.set_state(self.step, done - {self.step})
        if self.step == 2:
            self.s_run.refresh()
        self.back_btn.setVisible(self.step > 0)
        self.next_btn.setVisible(self.step < 3 and self.step != 2)
        ok, why = self._can(self.step + 1)
        self.next_btn.setEnabled(ok)
        self.hint.setText("" if ok else why)
        self.next_btn.setText(["Далее: замеры", "Далее: автонастройка", "", ""][self.step])

    # --- проект ---
    def _reload(self):
        self.s_system.rebuild()
        self.s_files.rebuild()
        s = self.project.settings
        self.s_run.q.setCurrentIndex(max(0, self.s_run.q.findData(s.peq_q_type)))
        self.s_run.ap.setChecked(bool(s.use_allpass))
        self.result = None
        self.go(0)

    def on_demo(self):
        d = os.path.join(tempfile.gettempdir(), "stagewright_demo")
        self.notify("Создаю демо-проект…")
        self.engine.request("demo_v1", {"dir": d}, on_result=self._demo_ready,
                            on_error=lambda m, u: show_error(self, APP_NAME, m))

    def _demo_ready(self, data):
        self.project = Project.from_dict(data["project"])
        self.project.settings.auto_gain = self.project.settings.auto_xo = self.project.settings.auto_eq = True
        self._reload()
        self.notify("Демо загружено: замеры уже назначены. Перейдите к автонастройке.")
        self.go(2)

    def on_open(self):
        p, _ = QFileDialog.getOpenFileName(self, "Открыть проект", "", "Проект (*.ppilot *.stage *.awave *.json)")
        if p:
            try:
                self.project = Project.load(p)
            except Exception as e:  # noqa: BLE001
                show_error(self, APP_NAME, f"Не удалось открыть проект: {e}")
                return
            self._reload()

    def on_save(self):
        p, _ = QFileDialog.getSaveFileName(self, "Сохранить проект", "project.ppilot", "Проект (*.ppilot)")
        if p:
            self.s_run.apply()
            self.project.save(p)
            self.notify(f"Проект сохранён: {p}")

    def toggle_theme(self):
        name = "light" if theme.current() == "dark" else "dark"
        theme.apply(QApplication.instance(), name)
        try:
            QSettings("Stagewright", "Stagewright").setValue("theme", name)
        except Exception:  # noqa: BLE001
            pass
        self.s_system.rebuild()
        self._refresh()

    # --- расчёт ---
    def on_run(self):
        self.s_run.apply()
        if not self._ready_sweeps():
            self.notify("Загрузите свип для каждого излучателя.")
            return
        self.s_run.busy(True)
        self.s_run.progress("Подготовка…", 0.0)
        self.engine.request("autotune", {"project": self.project.to_dict()},
                            on_result=self._done, on_progress=lambda m, f: self.s_run.progress(m, f), on_error=self._failed)

    def _failed(self, msg, user=False):
        self.s_run.busy(False)
        self.s_run.refresh()
        show_error(self, APP_NAME, msg)

    def _done(self, data):
        self.s_run.busy(False)
        self.result = data
        self.s_result.show_result(data)
        self.go(3)
        self.notify("Готово. Проверьте таблицу и график, затем вводите значения в DSP.", 12000)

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
            self.project.save(os.path.join(d, "project.ppilot"))
        except OSError as e:
            show_error(self, APP_NAME, f"Не удалось записать файлы: {e}")
            return
        self.notify(f"Результаты сохранены в {d}. Готовлю PDF-отчёт…", 8000)
        self.engine.request("pdf_report", {"path": os.path.join(d, "Stagewright-report.pdf"), "name": self.project.name},
                            on_result=lambda r: self.notify(f"Результаты и PDF-отчёт сохранены в {d}", 10000),
                            on_error=lambda m, u=False: self.notify(f"Файлы сохранены, но PDF не создан: {m}", 12000))

    def open_expert(self):
        from .main_window import MainWindow

        w = MainWindow()
        w.project = self.project
        w.show()
        QTimer.singleShot(0, w.engine.start)
        w._reload(0)
        self._expert = w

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
    w = StudioWindow()
    w.show()
    QTimer.singleShot(0, w.engine.start)
    app.aboutToQuit.connect(w.engine.stop)
    if len(sys.argv) > 1 and os.path.isfile(sys.argv[1]):
        try:
            w.project = Project.load(sys.argv[1])
            w._reload()
        except Exception:  # noqa: BLE001
            pass
    sys.exit(app.exec())
