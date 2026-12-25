"""Страницы мастера Stagewright: Система → Замеры → Цели → Расчёт. (Только PySide6: без numpy и тяжёлых библиотек.)"""
from __future__ import annotations

import os

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QColor, QCursor, QFont, QGuiApplication, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QFrame,
    QGridLayout, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QListWidget, QListWidgetItem,
    QPlainTextEdit, QProgressBar, QPushButton, QRadioButton, QScrollArea, QSlider, QStackedWidget,
    QTableWidget, QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget,
)

from ..core.model import (  # только чистый Python
    DRIVERS, FILTER_KINDS, ROT_MODES, SIDES, SLOPES, Channel, FilterSpec,
)
from . import theme
from .brand import mark_pixmap
from .icons import driver_icon
from .charts import LineChart, PlotsView
from .widgets import (
    ChannelStrips,
    Collapsible, FileSlot, Kpi, Segmented, banner, chip, label, repolish, rule, set_chip, side_badge,
)

MAX_CHANNELS = 10


def dspin(lo, hi, step, val, dec=2, suffix=""):
    w = QDoubleSpinBox()
    w.setRange(lo, hi)
    w.setSingleStep(step)
    w.setDecimals(dec)
    w.setValue(val)
    w.setKeyboardTracking(False)
    if suffix:
        w.setSuffix(suffix)
    return w


def combo(mapping, current):
    c = QComboBox()
    for k, v in mapping.items():
        c.addItem(v, k)
    c.setCurrentIndex(max(0, list(mapping).index(current)) if current in mapping else 0)
    return c


def page_header(title: str, lead: str) -> QWidget:
    w = QWidget()
    lay = QVBoxLayout(w)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.setSpacing(4)
    lay.addWidget(label(title, "title"))
    lay.addWidget(label(lead, "lead", wrap=True))
    return w


def section(title: str, hint: str = "") -> QWidget:
    w = QWidget()
    lay = QVBoxLayout(w)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.setSpacing(2)
    lay.addWidget(label(title, "h3"))
    if hint:
        lay.addWidget(label(hint, "hint", wrap=True))
    return w


def side_icon(side: str) -> QIcon:
    pm = QPixmap(14, 14)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    c = theme.colors()
    p.setBrush(QColor(c.get({"L": "side_l", "R": "side_r"}.get(side, "side_c"))))
    p.setPen(Qt.NoPen)
    p.drawEllipse(1, 1, 12, 12)
    p.end()
    return QIcon(pm)


class Tile(QFrame):
    clicked = Signal()

    def __init__(self, title: str, text: str, icons=(), parent=None):
        super().__init__(parent)
        self.setProperty("role", "tile")
        self.setCursor(Qt.PointingHandCursor)
        self.setFocusPolicy(Qt.StrongFocus)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setSpacing(4)
        if icons:
            ir = QHBoxLayout()
            ir.setSpacing(6)
            for d in icons:
                lb = QLabel()
                lb.setPixmap(driver_icon(d, 28).pixmap(28, 28))
                ir.addWidget(lb)
            ir.addStretch(1)
            lay.addLayout(ir)
            lay.addSpacing(4)
        lay.addWidget(label(title, "h3", wrap=True))
        lay.addWidget(label(text, "hint", wrap=True))
        self.setMinimumHeight(96)

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton:
            self.clicked.emit()

    def keyPressEvent(self, e):
        if e.key() in (Qt.Key_Return, Qt.Key_Enter, Qt.Key_Space):
            self.clicked.emit()
        else:
            super().keyPressEvent(e)


# ===========================================================================
class FilterRow(QWidget):
    changed = Signal()

    def __init__(self, title):
        super().__init__()
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(8)
        t = QLabel(title)
        t.setMinimumWidth(70)
        self.kind = combo(FILTER_KINDS, "none")
        self.freq = dspin(10, 20000, 10, 1000, 0, " Hz")
        self.slope = QComboBox()
        for s in SLOPES:
            self.slope.addItem(f"{s} dB/oct", s)
        self.slope.setCurrentIndex(SLOPES.index(24))
        lay.addWidget(t)
        lay.addWidget(self.kind, 2)
        lay.addWidget(self.freq, 1)
        lay.addWidget(self.slope, 1)
        self.kind.currentIndexChanged.connect(self._upd)
        self.slope.currentIndexChanged.connect(self._upd)
        self.freq.valueChanged.connect(self._upd)
        self._upd()

    def _upd(self, *_):
        on = self.kind.currentData() != "none"
        self.freq.setEnabled(on)
        self.slope.setEnabled(on)
        self.changed.emit()

    def get(self) -> FilterSpec:
        return FilterSpec(self.kind.currentData(), self.freq.value(), int(self.slope.currentData()))

    def set(self, f: FilterSpec):
        self.kind.setCurrentIndex(list(FILTER_KINDS).index(f.kind) if f.kind in FILTER_KINDS else 0)
        self.freq.setValue(f.freq)
        self.slope.setCurrentIndex(SLOPES.index(f.slope) if f.slope in SLOPES else SLOPES.index(24))


class ChannelForm(QWidget):
    changed = Signal()

    def __init__(self):
        super().__init__()
        self._loading = False
        self.ch: Channel | None = None
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(10)

        root.addWidget(section("Излучатель"))
        form = QFormLayout()
        form.setHorizontalSpacing(14)
        form.setVerticalSpacing(8)
        self.name = QLineEdit()
        self.side = Segmented([("L", "Левый"), ("R", "Правый"), ("C", "Общий")])
        self.driver = combo(DRIVERS, "fullrange")
        self.enabled = QCheckBox("Учитывать этот канал в расчёте")
        form.addRow("Название", self.name)
        form.addRow("Сторона", self.side)
        form.addRow("Тип", self.driver)
        form.addRow("", self.enabled)
        root.addLayout(form)
        root.addWidget(rule())

        root.addWidget(section("Фильтры канала", "Нужны, чтобы найти соседние полосы и понять, где работает излучатель."))
        self.r_with = QRadioButton("Замер снят с этими фильтрами (они были включены в DSP)")
        self.r_without = QRadioButton("Замер снят без фильтров — применить их программно")
        self.r_with.setChecked(True)
        root.addWidget(self.r_with)
        root.addWidget(self.r_without)
        self.hp = FilterRow("HPF")
        self.lp = FilterRow("LPF")
        root.addWidget(self.hp)
        root.addWidget(self.lp)

        root.addWidget(rule())
        root.addWidget(section("Желаемый акустический кроссовер", "Что должно получиться на выходе излучателя. Цифровые фильтры и EQ подберёт «Автонастройка»."))
        self.xo_hp = FilterRow("HPF")
        self.xo_lp = FilterRow("LPF")
        root.addWidget(self.xo_hp)
        root.addWidget(self.xo_lp)

        adv = QWidget()
        af = QFormLayout(adv)
        af.setHorizontalSpacing(14)
        self.b_delay = dspin(0, 15, 0.01, 0.0, 2, " ms")
        self.b_pol = QComboBox()
        self.b_pol.addItem("0°", 0)
        self.b_pol.addItem("180°", 1)
        self.b_rot = dspin(0, 354, 6, 0, 0, "°")
        self.b_gain = dspin(-60, 12, 0.5, 0.0, 1, " dB")
        self.anchor = dspin(0, 20000, 10, 0, 0, " Hz")
        self.anchor.setSpecialValueText("авто")
        af.addRow(label("Что было включено в DSP при замере этого канала. Лучше снимать с нулями — тогда здесь ничего менять не нужно.", "hint", wrap=True))
        af.addRow("Delay", self.b_delay)
        af.addRow("Polarity", self.b_pol)
        af.addRow("Phase rotation", self.b_rot)
        af.addRow("Gain", self.b_gain)
        af.addRow("Частота привязки rotation", self.anchor)
        root.addWidget(Collapsible("Состояние DSP при замере", adv))
        root.addStretch(1)

        for w in (self.enabled, self.r_without):
            w.toggled.connect(self._edited)
        self.name.textChanged.connect(self._edited)
        self.side.changed.connect(self._edited)
        self.driver.currentIndexChanged.connect(self._edited)
        self.b_pol.currentIndexChanged.connect(self._edited)
        for w in (self.b_delay, self.b_rot, self.b_gain, self.anchor):
            w.valueChanged.connect(self._edited)
        self.hp.changed.connect(self._edited)
        self.lp.changed.connect(self._edited)
        self.xo_hp.changed.connect(self._edited)
        self.xo_lp.changed.connect(self._edited)

    def set_channel(self, ch: Channel | None):
        self._loading = True
        self.ch = ch
        self.setEnabled(ch is not None)
        if ch is not None:
            self.enabled.setChecked(ch.enabled)
            self.name.setText(ch.name)
            self.side.set_value(ch.side)
            self.driver.setCurrentIndex(list(DRIVERS).index(ch.driver))
            (self.r_without if ch.bypass else self.r_with).setChecked(True)
            self.hp.set(ch.hp)
            self.lp.set(ch.lp)
            self.xo_hp.set(ch.xo_hp)
            self.xo_lp.set(ch.xo_lp)
            self.b_delay.setValue(ch.base_delay_ms)
            self.b_pol.setCurrentIndex(1 if ch.base_pol else 0)
            self.b_rot.setValue(ch.base_rot)
            self.b_gain.setValue(ch.base_gain_db)
            self.anchor.setValue(ch.rot_anchor_hz)
        self._loading = False

    def _edited(self, *_):
        if self._loading or self.ch is None:
            return
        c = self.ch
        c.enabled = self.enabled.isChecked()
        c.name = self.name.text()
        c.side = self.side.value()
        c.driver = self.driver.currentData()
        c.bypass = self.r_without.isChecked()
        c.hp, c.lp = self.hp.get(), self.lp.get()
        c.xo_hp, c.xo_lp = self.xo_hp.get(), self.xo_lp.get()
        c.base_delay_ms = self.b_delay.value()
        c.base_pol = int(self.b_pol.currentData())
        c.base_rot = self.b_rot.value()
        c.base_gain_db = self.b_gain.value()
        c.rot_anchor_hz = self.anchor.value()
        self.changed.emit()


TEMPLATES = (
    ("3way_rear_sub1", "3-way + тыл + 1 саб", "Твитер, мидрейндж и вуфер на каждой стороне, rear fill слева и справа, один общий сабвуфер. 9 каналов."),
    ("2way_rear_sub1", "2-way + тыл + 1 саб", "Твитер и мидбас на каждой стороне, rear fill, один сабвуфер. 7 каналов."),
)


class SystemPage(QWidget):
    """Шаг 1. Из каких каналов состоит система."""

    changed = Signal()

    def __init__(self, win):
        super().__init__()
        self.win = win
        root = QVBoxLayout(self)
        root.setContentsMargins(28, 24, 28, 16)
        root.setSpacing(14)
        root.addWidget(page_header("Из чего состоит система", "Добавьте каналы вашего DSP: сторону, тип излучателя и фильтры, которые к нему применены."))
        self.stack = QStackedWidget()
        root.addWidget(self.stack, 1)

        # --- пустая страница: выбор шаблона ---
        empty = QWidget()
        ev = QVBoxLayout(empty)
        ev.setContentsMargins(0, 8, 0, 0)
        ev.setSpacing(12)
        hero = QHBoxLayout()
        hero.setSpacing(18)
        mk = QLabel()
        mk.setPixmap(mark_pixmap(76))
        hero.addWidget(mk)
        ht = QVBoxLayout()
        ht.setSpacing(2)
        ht.addWidget(label("Настройте время и фазу акустики по замерам REW", "h3"))
        ht.addWidget(label("Пять шагов: система → замеры → цели → расчёт → проверка. Результат — задержка, полярность, "
                           "phase rotation и gain для каждого канала вашего DSP.", "muted", wrap=True))
        hero.addLayout(ht, 1)
        ev.addLayout(hero)
        ev.addSpacing(6)
        ev.addWidget(label("Начните с шаблона — фильтры в нём типовые, потом их можно поправить.", "muted"))
        grid = QGridLayout()
        grid.setSpacing(12)
        for i, (key, title, text) in enumerate(TEMPLATES):
            ics = ("tweeter", "midrange", "woofer", "rear_fill", "subwoofer") if key.startswith("3way") else (
                "tweeter", "midbass", "rear_fill", "subwoofer")
            t = Tile(title, text, ics)
            t.clicked.connect(lambda k=key: self.win.on_template(k))
            grid.addWidget(t, 0, i)
        ev.addLayout(grid)
        row = QHBoxLayout()
        demo = Tile("Демо-проект", "Девять синтетических замеров — чтобы посмотреть, как всё работает, без REW.")
        demo.clicked.connect(self.win.on_demo)
        blank = Tile("Пустая система", "Добавить каналы вручную по одному.")
        blank.clicked.connect(self.add_channel)
        row.addWidget(demo)
        row.addWidget(blank)
        row.addStretch(1)
        ev.addLayout(row)
        ev.addStretch(1)
        self.stack.addWidget(empty)

        # --- редактор ---
        ed = QWidget()
        eh = QHBoxLayout(ed)
        eh.setContentsMargins(0, 0, 0, 0)
        eh.setSpacing(18)
        left = QVBoxLayout()
        left.setSpacing(8)
        self.count = label("", "muted")
        left.addWidget(self.count)
        self.chlist = QListWidget()
        self.chlist.setIconSize(QSize(30, 30))
        self.chlist.setMinimumWidth(300)
        self.chlist.setMaximumWidth(360)
        self.chlist.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.chlist.setTextElideMode(Qt.ElideRight)
        self.chlist.currentRowChanged.connect(self._select)
        left.addWidget(self.chlist, 1)
        btns = QHBoxLayout()
        for text, slot in (("Добавить", self.add_channel), ("Копия", self.dup_channel), ("Удалить", self.del_channel)):
            b = QPushButton(text)
            b.clicked.connect(slot)
            btns.addWidget(b)
        left.addLayout(btns)
        other = QPushButton("Заменить шаблоном…")
        other.setProperty("kind", "link")
        other.clicked.connect(self._pick_template)
        left.addWidget(other, 0, Qt.AlignLeft)
        eh.addLayout(left)
        eh.addWidget(rule(vertical=True))
        sc = QScrollArea()
        sc.setWidgetResizable(True)
        self.form = ChannelForm()
        self.form.changed.connect(self._form_changed)
        sc.setWidget(self.form)
        eh.addWidget(sc, 1)
        self.stack.addWidget(ed)

    # --- обновление ---
    def refresh(self, select: int | None = None):
        chs = self.win.project.channels
        row = self.chlist.currentRow() if select is None else select
        self.chlist.blockSignals(True)
        self.chlist.clear()
        for c in chs:
            self.chlist.addItem(self._item(c))
        self.chlist.blockSignals(False)
        self.stack.setCurrentIndex(1 if chs else 0)
        n_on = sum(1 for c in chs if c.enabled)
        self.count.setText(f"Каналов: {len(chs)} из {MAX_CHANNELS}" + (f", в расчёте {n_on}" if n_on != len(chs) else ""))
        if chs:
            self.chlist.setCurrentRow(min(max(row, 0), len(chs) - 1))
            self._select(self.chlist.currentRow())
        else:
            self.form.set_channel(None)

    @staticmethod
    def _item(c: Channel) -> QListWidgetItem:
        flt = []
        if c.hp.active:
            flt.append(f"HPF {c.hp.freq:.0f} Hz")
        if c.lp.active:
            flt.append(f"LPF {c.lp.freq:.0f} Hz")
        sub = DRIVERS.get(c.driver, c.driver) + (" · " + " / ".join(flt) if flt else "")
        it = QListWidgetItem(driver_icon(c.driver, 30, dim=not c.enabled), f"{c.name}{'  (off)' if not c.enabled else ''}\n{sub}")
        return it

    def _select(self, row):
        chs = self.win.project.channels
        self.form.set_channel(chs[row] if 0 <= row < len(chs) else None)

    def _form_changed(self):
        row = self.chlist.currentRow()
        chs = self.win.project.channels
        if 0 <= row < len(chs):
            self.chlist.item(row).setText(self._item(chs[row]).text())
            self.chlist.item(row).setIcon(side_icon(chs[row].side))
        self.changed.emit()

    # --- действия ---
    def add_channel(self):
        chs = self.win.project.channels
        if len(chs) >= MAX_CHANNELS:
            self.win.notify(f"Максимум {MAX_CHANNELS} каналов — по числу каналов DSP.")
            return
        chs.append(Channel(name=f"Канал {len(chs) + 1}"))
        self.refresh(len(chs) - 1)
        self.changed.emit()

    def dup_channel(self):
        chs = self.win.project.channels
        row = self.chlist.currentRow()
        if row < 0:
            return
        if len(chs) >= MAX_CHANNELS:
            self.win.notify(f"Максимум {MAX_CHANNELS} каналов — по числу каналов DSP.")
            return
        import copy

        c = copy.deepcopy(chs[row])
        c.name += " (копия)"
        c.file = c.mmm_file = ""
        c.meas_index = c.mmm_index = -1
        chs.insert(row + 1, c)
        self.refresh(row + 1)
        self.changed.emit()

    def del_channel(self):
        chs = self.win.project.channels
        row = self.chlist.currentRow()
        if row >= 0:
            del chs[row]
            self.refresh(row)
            self.changed.emit()

    def _pick_template(self):
        from PySide6.QtWidgets import QMenu

        m = QMenu(self)
        for key, title, _ in TEMPLATES:
            m.addAction(title, lambda k=key: self.win.on_template(k, confirm=True))
        m.exec(QCursor.pos())


# ===========================================================================
def _norm(s: str) -> str:
    return " ".join(s.casefold().replace("_", " ").replace("-", " ").split())


def _title_code(t: str) -> str:
    import re

    m = re.match(r"^\s*(sw|sub|саб)\w*\s*\d*\s*$", str(t), re.I)
    if m:
        return "SW"
    m = re.match(r"^\s*([LRЛП])\s*([TMWRВТМ])\s*\d*\s*$", str(t), re.I)
    if m:
        side = {"Л": "L", "П": "R"}.get(m.group(1).upper(), m.group(1).upper())
        drv = {"В": "T", "Т": "T", "М": "M"}.get(m.group(2).upper(), m.group(2).upper())
        return side + drv
    return ""


def _name_code(name: str) -> str:
    n = str(name).lower()
    if "саб" in n or "sub" in n:
        return "SW"
    side = "L" if ("лев" in n or "left" in n) else ("R" if ("прав" in n or "right" in n) else "")
    if not side:
        return ""
    if "тыл" in n or "rear" in n:
        drv = "R"
    elif "твит" in n or "tweet" in n or "вч" in n:
        drv = "T"
    elif "мид" in n or "mid" in n:
        drv = "M"
    elif "вуфер" in n or "woof" in n or "нч" in n:
        drv = "W"
    else:
        return ""
    return side + drv


def match_titles(names, titles):
    """Сопоставление названий каналов и измерений в .mdat. Возвращает (список индексов или None, режим)."""
    nn, tt = [_norm(n) for n in names], [_norm(t) for t in titles]
    out = [None] * len(nn)
    used = set()
    for i, n in enumerate(nn):  # точное совпадение
        for j, t in enumerate(tt):
            if j not in used and n and n == t:
                out[i] = j
                used.add(j)
                break
    for i, n in enumerate(nn):  # вхождение названия в название
        if out[i] is not None:
            continue
        cand = [j for j, t in enumerate(tt) if j not in used and n and (n in t or (t and t in n))]
        if len(cand) == 1:
            out[i] = cand[0]
            used.add(cand[0])
    # короткие коды REW-проектов: LT, RM, LR, SW… (сторона + T=твитер, M=мид/мидбас, W=вуфер, R=тыл, SW=сабвуфер)
    tcodes = [_title_code(t) for t in titles]
    for i, name in enumerate(names):
        code = _name_code(name)
        if out[i] is not None or not code:
            continue
        for j, tc in enumerate(tcodes):
            if j not in used and tc == code:
                out[i] = j  # при нескольких одинаковых кодах берётся первый неиспользованный (дубли замеров проверяйте вручную)
                used.add(j)
                break
    mode = "names"
    if all(x is None for x in out) and len(names) == len(titles):
        out, mode = list(range(len(names))), "order"
    return out, mode


class FilesPage(QWidget):
    """Шаг 2. Два файла на каждый излучатель: свип (время и фаза) и MMM (уровни)."""

    changed = Signal()

    def __init__(self, win):
        super().__init__()
        self.win = win
        self._sig = None
        self._slots: list = []
        root = QVBoxLayout(self)
        root.setContentsMargins(28, 24, 28, 16)
        root.setSpacing(12)
        root.addWidget(page_header(
            "Замеры каждого излучателя",
            "Для времени и фазы нужен обычный свип в точке прослушивания. Замер MMM по желанию: по нему считаются уровни."))
        top = QHBoxLayout()
        self.summary = label("", "muted")
        top.addWidget(self.summary, 1)
        b1 = QPushButton("Свипы из проекта REW…")
        b1.setToolTip("Выберите .mdat — Stagewright сопоставит измерения с каналами по названиям")
        b1.clicked.connect(lambda: self.assign_from_mdat("sweep"))
        b2 = QPushButton("MMM из проекта REW…")
        b2.clicked.connect(lambda: self.assign_from_mdat("mmm"))
        top.addWidget(b1)
        top.addWidget(b2)
        root.addLayout(top)
        root.addWidget(rule())
        sc = QScrollArea()
        sc.setWidgetResizable(True)
        self.body = QWidget()
        self.grid = QGridLayout(self.body)
        self.grid.setContentsMargins(0, 0, 8, 0)
        self.grid.setHorizontalSpacing(14)
        self.grid.setVerticalSpacing(8)
        self.grid.setColumnStretch(1, 1)
        self.grid.setColumnStretch(2, 1)
        sc.setWidget(self.body)
        root.addWidget(sc, 1)
        self.note = label("Подсказка: файлы можно перетащить прямо на ячейку. Все замеры — в одной точке, с одинаковой опорой времени REW.", "hint", wrap=True)
        root.addWidget(self.note)

    def refresh(self):
        chs = self.win.project.channels
        sig = tuple((id(c), c.name, c.side, c.enabled) for c in chs)
        if sig != self._sig:
            self._sig = sig
            self._rebuild(chs)
        self._summary()

    def _rebuild(self, chs):
        while self.grid.count():
            it = self.grid.takeAt(0)
            if it.widget():
                it.widget().deleteLater()
        self._slots = []
        for col, (t, h) in enumerate((("Излучатель", ""), ("Свип — время и фаза", "обязательно"), ("MMM — уровни", "по желанию"))):
            box = QWidget()
            bl = QHBoxLayout(box)
            bl.setContentsMargins(0, 0, 0, 0)
            bl.addWidget(label(t, "h3"))
            if h:
                bl.addWidget(chip(h, "warn" if h == "обязательно" else "idle"))
            bl.addStretch(1)
            self.grid.addWidget(box, 0, col)
        r = 1
        for c in chs:
            if not c.enabled:
                continue
            nm = QWidget()
            nl = QHBoxLayout(nm)
            nl.setContentsMargins(0, 0, 0, 0)
            nl.addWidget(side_badge(c.side))
            nlab = QLabel(c.name)
            nlab.setToolTip(DRIVERS.get(c.driver, c.driver))
            nl.addWidget(nlab, 1)
            nm.setMinimumWidth(170)
            sw = FileSlot(self.win.engine, "Перетащите файл или выберите…")
            mm = FileSlot(self.win.engine, "Необязательно")
            sw.set_value(c.file, c.meas_index, emit=False)
            mm.set_value(c.mmm_file, c.mmm_index, emit=False)
            sw.changed.connect(lambda ch=c, s=sw: self._store(ch, s, "sweep"))
            mm.changed.connect(lambda ch=c, s=mm: self._store(ch, s, "mmm"))
            self.grid.addWidget(nm, r, 0)
            self.grid.addWidget(sw, r, 1)
            self.grid.addWidget(mm, r, 2)
            self._slots.append((c, sw, mm))
            r += 1
        self.grid.setRowStretch(r, 1)

    def _store(self, ch, slot, kind):
        path, idx = slot.value()
        if kind == "sweep":
            ch.file, ch.meas_index = path, idx
        else:
            ch.mmm_file, ch.mmm_index = path, idx
        self._summary()
        self.changed.emit()

    def _summary(self):
        act = [c for c in self.win.project.channels if c.enabled]
        n = len(act)
        sw = sum(1 for c in act if c.file)
        mm = sum(1 for c in act if c.mmm_file)
        self.summary.setText(f"Свип: {sw} из {n}   ·   MMM: {mm} из {n}")

    def assign_from_mdat(self, kind: str):
        path, _ = QFileDialog.getOpenFileName(self, "Проект REW", "", "Проект REW (*.mdat)")
        if not path:
            return
        self.win.engine.request(
            "inspect", {"path": path, "index": 0},
            on_result=lambda d, p=path, k=kind: self._assign(p, k, d),
            on_error=lambda m, u: self.win.notify(m),
        )

    def _assign(self, path, kind, d):
        slots = [(c, sw, mm) for c, sw, mm in self._slots]
        titles = d["titles"]
        idx, mode = match_titles([c.name for c, *_ in slots], titles)
        done = 0
        for (c, sw, mm), j in zip(slots, idx):
            if j is None:
                continue
            (sw if kind == "sweep" else mm).set_value(path, j)
            done += 1
        if done == 0:
            self.win.notify("Названия измерений не совпали с названиями каналов. Назначьте файлы вручную или переименуйте измерения в REW.")
        elif mode == "order":
            self.win.notify(f"Названия не совпали — измерения назначены по порядку ({done}). Проверьте соответствие.")
        else:
            miss = len(slots) - done
            self.win.notify(f"Назначено каналов: {done}." + (f" Не найдено для {miss} — выберите вручную." if miss else ""))


# ===========================================================================
class GoalPage(QWidget):
    """Шаг 3. Чего добиваемся: сцена, уровни, тыловые."""

    changed = Signal()

    def __init__(self, win):
        super().__init__()
        self.win = win
        self._token = 0
        outer = QVBoxLayout(self)
        outer.setContentsMargins(28, 24, 28, 16)
        outer.setSpacing(12)
        outer.addWidget(page_header("Чего добиваемся", "Значения по умолчанию подходят для большинства систем. Меняйте, если знаете, зачем."))
        sc = QScrollArea()
        sc.setWidgetResizable(True)
        body = QWidget()
        v = QVBoxLayout(body)
        v.setContentsMargins(0, 0, 12, 0)
        v.setSpacing(12)
        sc.setWidget(body)
        outer.addWidget(sc, 1)

        # --- сцена ---
        v.addWidget(section("Сцена", "Что важнее: симметрия левой и правой сторон или идеальное сложение полос на кроссоверах."))
        self.preset = Segmented([(0.0, "Кроссоверы"), (0.7, "Баланс"), (1.0, "Сцена")])
        row = QHBoxLayout()
        row.addWidget(self.preset)
        self.s_scene = QSlider(Qt.Horizontal)
        self.s_scene.setRange(0, 100)
        self.s_scene.setValue(70)
        self.s_scene_lbl = QLabel("70 %")
        self.s_scene_lbl.setMinimumWidth(46)
        row.addSpacing(16)
        row.addWidget(self.s_scene, 1)
        row.addWidget(self.s_scene_lbl)
        v.addLayout(row)
        v.addWidget(label("Чем выше, тем ближе по времени левые и правые динамики — центр устойчивее. "
                          "Сложение на кроссоверах при этом может стать немного хуже. Обычно хватает 70–100 %.", "hint", wrap=True))
        fr = QFormLayout()
        fr.setHorizontalSpacing(14)
        self.s_bias = dspin(-2, 2, 0.05, 0.0, 2, " ms")
        fr.addRow("Сдвинуть центр", self.s_bias)
        v.addLayout(fr)
        v.addWidget(label("0 — центр посередине между сторонами в точке замера. Плюс смещает образ влево, минус — вправо. Подстраивайте шагами по 0,05 ms.", "hint", wrap=True))
        v.addWidget(rule())

        # --- уровни ---
        v.addWidget(section("Уровни", "Самый тихий излучатель задаёт уровень целевой кривой (его gain 0 dB), остальные подстраиваются так, чтобы сумма каналов легла на целевую кривую. Gain только уменьшает — запас по громкости не тратится на усиление."))
        self.s_autogain = QCheckBox("Рассчитать gain каналов")
        v.addWidget(self.s_autogain)
        tr = QHBoxLayout()
        self.s_target = QLineEdit()
        self.s_target.setReadOnly(True)
        self.s_target.setPlaceholderText("Целевая кривая не выбрана — равняемся по плоской АЧХ")
        tb = QPushButton("Выбрать кривую…")
        tb.clicked.connect(self._browse_target)
        self.t_clear = QPushButton("Убрать")
        self.t_clear.setProperty("kind", "flat")
        self.t_clear.clicked.connect(lambda: self.set_target(""))
        tr.addWidget(self.s_target, 1)
        tr.addWidget(tb)
        tr.addWidget(self.t_clear)
        v.addLayout(tr)
        self.t_status = chip("", "idle")
        self.t_status.setVisible(False)
        v.addWidget(self.t_status, 0, Qt.AlignLeft)
        self.t_chart = LineChart()
        self.t_chart.setFixedHeight(150)
        self.t_chart.setVisible(False)
        v.addWidget(self.t_chart)
        v.addWidget(label("Файл — текст из двух колонок: частота (Hz) и уровень (dB). Важна форма кривой, общий сдвиг по уровню ни на что не влияет. "
                          "Замеры MMM добавляются на странице «Замеры».", "hint", wrap=True))
        fl = QFormLayout()
        fl.setHorizontalSpacing(14)
        self.s_rearoff = dspin(-30, 6, 0.5, -6.0, 1, " dB")
        fl.addRow("Rear fill тише фронта на", self.s_rearoff)
        v.addLayout(fl)
        v.addWidget(rule())

        # --- эквализация и DSP-профиль ---
        v.addWidget(section("Эквализация и профиль DSP", "Автонастройка подбирает цифровые кроссоверы, PEQ и gain. Параметры PEQ ограничены возможностями вашего DSP."))
        eqf = QFormLayout()
        eqf.setHorizontalSpacing(14)
        self.s_qtype = combo({"rbj": "RBJ Q (Cookbook)", "classic": "Classic (несимметричный)", "symmetric": "Symmetric Q"}, "rbj")
        self.s_eqmode = combo({"parametric": "Параметрический (свободные f, gain, Q)", "graphic31": "31 полоса 1/3 окт. (ISO, не рекомендуется для баса)"}, "parametric")
        self.s_bands = dspin(1, 64, 1, 31, 0, " секц.")
        self.s_tol = dspin(0.5, 6, 0.1, 1.5, 1, " dB")
        self.s_boost = dspin(0, 15, 0.5, 6.0, 1, " dB")
        self.s_clip = combo({"strict": "Строгий: клип невозможен на любом сигнале (L1)", "tone": "По пику АЧХ (защита от синуса)"}, "strict")
        self.s_autoxo = QCheckBox("Подбирать цифровые кроссоверы по желаемому акустическому срезу")
        self.s_autoeq = QCheckBox("Автоматическая эквализация (PEQ)")
        self.s_allpass = QCheckBox("Использовать all-pass фильтры у кроссоверов (только если DSP их поддерживает)")
        self.s_apmax = dspin(1, 4, 1, 1, 0, " на канал")
        eqf.addRow("Тип Q в PEQ", self.s_qtype)
        eqf.addRow("Режим EQ", self.s_eqmode)
        eqf.addRow("Секций PEQ на канал", self.s_bands)
        eqf.addRow("Допуск к цели (±)", self.s_tol)
        eqf.addRow("Макс. подъём (базовый)", self.s_boost)
        eqf.addRow("All-pass: максимум", self.s_apmax)
        eqf.addRow("Защита от клипа", self.s_clip)
        v.addLayout(eqf)
        for w_ in (self.s_autoxo, self.s_autoeq, self.s_allpass):
            v.addWidget(w_)
        v.addWidget(label("Подъём на низких частотах «дороже»: он требует мощности усилителя и хода диффузора, поэтому программа поднимает НЧ меньше и "
                          "предпочитает срезать пики. Узкие провалы (интерференция) не поднимаются.", "hint", wrap=True))
        v.addWidget(rule())

        # --- тыловые ---
        v.addWidget(section("Тыловые динамики (rear fill)", "Тыл должен приходить чуть позже фронта: добавляет объём и не тянет сцену назад."))
        fr3 = QFormLayout()
        fr3.setHorizontalSpacing(14)
        lagrow = QHBoxLayout()
        self.s_rl0 = dspin(0, 30, 0.1, 1.5, 1, " ms")
        self.s_rl1 = dspin(0, 30, 0.1, 4.0, 1, " ms")
        lagrow.addWidget(self.s_rl0)
        lagrow.addWidget(QLabel("…"))
        lagrow.addWidget(self.s_rl1)
        lagrow.addStretch(1)
        fr3.addRow("Позже фронта на", lagrow)
        v.addLayout(fr3)

        # --- дополнительно ---
        adv = QWidget()
        af = QFormLayout(adv)
        af.setHorizontalSpacing(14)
        self.s_step = dspin(0.005, 1.0, 0.005, 0.02, 3, " ms")
        self.s_dmax = dspin(1, 100, 1, 15, 1, " ms")
        self.s_userot = QCheckBox("Использовать phase rotation")
        self.s_userot.setChecked(True)
        self.s_rstep = dspin(1, 30, 1, 6, 0, "°")
        self.s_rmax = dspin(6, 360, 6, 354, 0, "°")
        self.s_rmode = combo(ROT_MODES, "a10d")
        self.s_lrlo = dspin(20, 5000, 10, 80, 0, " Hz")
        self.s_lrhi = dspin(100, 20000, 100, 1600, 0, " Hz")
        self.s_rb0 = dspin(20, 5000, 10, 100, 0, " Hz")
        self.s_rb1 = dspin(50, 20000, 10, 500, 0, " Hz")
        self.s_gstep = dspin(0.05, 3, 0.05, 0.5, 2, " dB")
        self.s_gmax = dspin(3, 60, 1, 24, 0, " dB")
        af.addRow("Шаг задержки", self.s_step)
        af.addRow("Максимум задержки", self.s_dmax)
        af.addRow("", self.s_userot)
        af.addRow("Шаг rotation", self.s_rstep)
        af.addRow("Максимум rotation", self.s_rmax)
        af.addRow("Модель rotation", self.s_rmode)
        af.addRow("Сравнение фазы L/R, от", self.s_lrlo)
        af.addRow("до", self.s_lrhi)
        af.addRow("Сложение тыла с фронтом, от", self.s_rb0)
        af.addRow("до", self.s_rb1)
        af.addRow("Шаг gain в DSP", self.s_gstep)
        af.addRow("Максимальное снижение gain", self.s_gmax)
        v.addWidget(Collapsible("Возможности DSP и тонкие настройки", adv))
        v.addStretch(1)

        self.preset.changed.connect(self._preset_changed)
        self.s_scene.valueChanged.connect(self._slider_changed)
        for w in (self.s_bias, self.s_rearoff, self.s_rl0, self.s_rl1, self.s_step, self.s_dmax, self.s_rstep, self.s_rmax,
                  self.s_lrlo, self.s_lrhi, self.s_rb0, self.s_rb1, self.s_gstep, self.s_gmax):
            w.valueChanged.connect(self._edited)
        for w in (self.s_autogain, self.s_userot):
            w.toggled.connect(self._edited)
        self.s_rmode.currentIndexChanged.connect(self._edited)

    # --- сцена ---
    def _preset_changed(self, val):
        self.s_scene.setValue(int(round(float(val) * 100)))

    def _slider_changed(self, v):
        self.s_scene_lbl.setText(f"{v} %")
        match = {0: 0.0, 70: 0.7, 100: 1.0}.get(v)
        self.preset.set_value(match) if match is not None else self.preset.clear()
        self._edited()

    def _edited(self, *_):
        if not getattr(self, "_loading", False):
            self.write(self.win.project.settings)
            self.changed.emit()

    # --- целевая кривая ---
    def _browse_target(self):
        path, _ = QFileDialog.getOpenFileName(self, "Целевая кривая", "", "Текст (*.txt *.csv *.cal *.tgt);;Все файлы (*)")
        if path:
            self.set_target(path)

    def set_target(self, path: str):
        self.s_target.setText(path)
        self._token += 1
        token = self._token
        self.t_clear.setVisible(bool(path))
        if not path:
            self.t_status.setVisible(False)
            self.t_chart.setVisible(False)
            self._edited()
            return
        set_chip(self.t_status, "проверка…", "idle")
        self.t_status.setVisible(True)
        self.win.engine.request(
            "inspect_target", {"path": path},
            on_result=lambda d, t=token: self._target_ok(t, d),
            on_error=lambda m, u, t=token: self._target_bad(t, m),
        )
        self._edited()

    def _target_ok(self, token, d):
        if token != self._token:
            return
        set_chip(self.t_status, f"{d['n']} точек, {d['f_lo']:.0f}–{d['f_hi']:.0f} Hz", "ok")
        self.t_chart.set_data("Целевая кривая", [{"x": d["f"], "y": d["db"], "color": theme.colors()["accent"], "width": 2.0}],
                              ylabel="dB")
        self.t_chart.setVisible(True)

    def _target_bad(self, token, msg):
        if token == self._token:
            set_chip(self.t_status, msg, "err")
            self.t_chart.setVisible(False)

    # --- чтение / запись настроек ---
    def read(self, s):
        self._loading = True
        self.s_step.setValue(s.delay_step_ms)
        self.s_dmax.setValue(s.delay_max_ms)
        self.s_rstep.setValue(s.rot_step_deg)
        self.s_rmax.setValue(s.rot_max_deg)
        self.s_rmode.setCurrentIndex(list(ROT_MODES).index(s.rot_mode) if s.rot_mode in ROT_MODES else 0)
        self.s_userot.setChecked(bool(s.use_rotation))
        self.s_scene.setValue(int(round(s.scene_priority * 100)))
        self.s_bias.setValue(s.lr_bias_ms)
        self.s_lrlo.setValue(s.lr_band_lo)
        self.s_lrhi.setValue(s.lr_band_hi)
        self.s_rl0.setValue(s.rear_lag_min_ms)
        self.s_rl1.setValue(s.rear_lag_max_ms)
        self.s_rb0.setValue(s.rear_band_lo)
        self.s_rb1.setValue(s.rear_band_hi)
        self.s_autogain.setChecked(bool(s.auto_gain))
        self.s_rearoff.setValue(s.rear_offset_db)
        self.s_gstep.setValue(s.gain_step_db)
        self.s_gmax.setValue(s.gain_max_cut_db)
        for cb, key in ((self.s_qtype, s.peq_q_type), (self.s_eqmode, s.eq_mode), (self.s_clip, s.clip_mode)):
            cb.setCurrentIndex(max(0, cb.findData(key)))
        self.s_bands.setValue(s.peq_bands)
        self.s_tol.setValue(s.eq_tol_db)
        self.s_boost.setValue(s.eq_max_boost_db)
        self.s_autoxo.setChecked(bool(s.auto_xo))
        self.s_autoeq.setChecked(bool(s.auto_eq))
        self.s_allpass.setChecked(bool(s.use_allpass))
        self.s_apmax.setValue(s.allpass_max)
        self._loading = False
        if s.target_file != self.s_target.text():
            self._loading = True
            self.set_target(s.target_file)
            self._loading = False

    def write(self, s):
        s.delay_step_ms, s.delay_max_ms = self.s_step.value(), self.s_dmax.value()
        s.rot_step_deg, s.rot_max_deg = self.s_rstep.value(), self.s_rmax.value()
        s.rot_mode = self.s_rmode.currentData()
        s.use_rotation = self.s_userot.isChecked()
        s.scene_priority = self.s_scene.value() / 100.0
        s.lr_bias_ms = self.s_bias.value()
        s.lr_band_lo, s.lr_band_hi = self.s_lrlo.value(), self.s_lrhi.value()
        s.rear_lag_min_ms, s.rear_lag_max_ms = self.s_rl0.value(), self.s_rl1.value()
        s.rear_band_lo, s.rear_band_hi = self.s_rb0.value(), self.s_rb1.value()
        s.auto_gain = self.s_autogain.isChecked()
        s.target_file = self.s_target.text().strip()
        s.rear_offset_db, s.gain_step_db, s.gain_max_cut_db = self.s_rearoff.value(), self.s_gstep.value(), self.s_gmax.value()
        s.peq_q_type, s.eq_mode, s.clip_mode = self.s_qtype.currentData(), self.s_eqmode.currentData(), self.s_clip.currentData()
        s.peq_bands, s.eq_tol_db, s.eq_max_boost_db = int(self.s_bands.value()), self.s_tol.value(), self.s_boost.value()
        s.auto_xo, s.auto_eq, s.use_allpass = self.s_autoxo.isChecked(), self.s_autoeq.isChecked(), self.s_allpass.isChecked()
        s.allpass_max = int(self.s_apmax.value())


# ===========================================================================
class ResultPage(QWidget):
    """Шаг 4. Расчёт и значения для DSP."""

    def __init__(self, win):
        super().__init__()
        self.win = win
        root = QVBoxLayout(self)
        root.setContentsMargins(28, 24, 28, 16)
        root.setSpacing(12)
        root.addWidget(page_header("Значения для DSP", "Stagewright рассчитает задержку, полярность, phase rotation и gain для каждого канала."))
        act = QHBoxLayout()
        self.calc_btn = QPushButton("Рассчитать")
        self.calc_btn.setProperty("kind", "primary")
        self.calc_btn.setMinimumWidth(150)
        self.calc_btn.clicked.connect(win.on_calc)
        act.addWidget(self.calc_btn)
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setMaximumWidth(260)
        self.progress.setVisible(False)
        act.addWidget(self.progress)
        self.progress_lbl = label("", "muted")
        act.addWidget(self.progress_lbl, 1)
        self.tune_btn = QPushButton("Автонастройка (EQ + кроссоверы)")
        self.tune_btn.setProperty("kind", "primary")
        self.tune_btn.setToolTip("Цифровые кроссоверы, PEQ, согласование, gain и защита от клипа — одним расчётом")
        self.tune_btn.clicked.connect(win.on_autotune)
        act.insertWidget(1, self.tune_btn)
        self.b_compare = QPushButton("Сравнить варианты")
        self.b_compare.clicked.connect(win.on_compare)
        self.b_export = QPushButton("Экспорт…")
        self.b_export.clicked.connect(win.on_export)
        self.b_export.setEnabled(False)
        act.addWidget(self.b_compare)
        act.addWidget(self.b_export)
        root.addLayout(act)

        self.empty = QWidget()
        el = QVBoxLayout(self.empty)
        el.setContentsMargins(0, 24, 0, 0)
        self.ready_lbl = label("", "lead", wrap=True)
        el.addWidget(self.ready_lbl)
        el.addStretch(1)
        root.addWidget(self.empty, 1)

        self.done = QWidget()
        dl = QVBoxLayout(self.done)
        dl.setContentsMargins(0, 0, 0, 0)
        dl.setSpacing(12)
        self.stale = banner("info", "Каналы, замеры или цели изменились после расчёта. Нажмите «Рассчитать», чтобы обновить значения.")
        self.stale.setVisible(False)
        dl.addWidget(self.stale)
        self.verdict = banner("ok", "")
        self.verdict.setVisible(False)
        dl.addWidget(self.verdict)
        self.warn_box = QVBoxLayout()
        dl.addLayout(self.warn_box)
        krow = QHBoxLayout()
        krow.setSpacing(24)
        self.k_coh = Kpi("Сложение на кроссоверах")
        self.k_lr = Kpi("Разница L/R по приходу")
        self.k_itd = Kpi("Центр сцены (ITD)")
        self.k_warn = Kpi("Предупреждения")
        for i, k in enumerate((self.k_coh, self.k_lr, self.k_itd, self.k_warn)):
            if i:
                krow.addWidget(rule(vertical=True))
            krow.addWidget(k, 1)
        dl.addLayout(krow)
        self.tabs = QTabWidget()
        tab_vals = QWidget()
        tv = QVBoxLayout(tab_vals)
        tv.setContentsMargins(0, 10, 0, 0)
        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(["Channel", "Side", "Driver", "Delay, ms", "Polarity", "Phase rotation", "Gain, dB"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setAlternatingRowColors(True)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        tv.addWidget(self.table, 1)
        cb = QHBoxLayout()
        self.b_copy = QPushButton("Скопировать таблицу")
        self.b_copy.clicked.connect(self._copy)
        cb.addWidget(self.b_copy)
        cb.addWidget(label("Значения абсолютные: вводите их в DSP целиком.", "hint"))
        cb.addStretch(1)
        tv.addLayout(cb)
        self.plots = PlotsView()
        self.report = QPlainTextEdit()
        self.report.setReadOnly(True)
        self.report.setStyleSheet("font-family: Consolas, 'DejaVu Sans Mono', monospace;")
        self.strips = ChannelStrips()
        from .eq_view import EqView

        self.eq_view = EqView(win)
        self.tabs.addTab(self.eq_view, "Эквалайзер")
        self.tabs.addTab(self.strips, "Каналы")
        self.tabs.addTab(tab_vals, "Таблица")
        self.tabs.addTab(self.plots, "Графики")
        self.tabs.addTab(self.report, "Отчёт")
        dl.addWidget(self.tabs, 1)
        self.done.setVisible(False)
        root.addWidget(self.done, 1)
        self.k_warn.meter.setVisible(False)

    def set_ready_text(self, text: str):
        self.ready_lbl.setText(text)

    def set_busy(self, busy: bool):
        self.calc_btn.setEnabled(not busy)
        self.tune_btn.setEnabled(not busy)
        self.b_compare.setEnabled(not busy)
        self.progress.setVisible(busy)
        if not busy:
            self.progress_lbl.setText("")

    def set_progress(self, msg, frac):
        self.progress.setValue(int(frac * 100))
        self.progress_lbl.setText(msg)

    def _copy(self):
        rows = ["\t".join(self.table.horizontalHeaderItem(j).text() for j in range(self.table.columnCount()))]
        for i in range(self.table.rowCount()):
            rows.append("\t".join(self.table.item(i, j).text() for j in range(self.table.columnCount())))
        QGuiApplication.clipboard().setText("\n".join(rows))
        self.win.notify("Таблица скопирована — можно вставить в Excel или заметки.")

    def show_result(self, data: dict):
        self.empty.setVisible(False)
        self.done.setVisible(True)
        self.b_export.setEnabled(True)
        rows = data["rows"]
        self.table.setRowCount(len(rows))
        c = theme.colors()
        drv_key = {v: k for k, v in DRIVERS.items()}
        bold = QFont(self.table.font())
        bold.setWeight(QFont.Bold)
        bold.setPointSizeF(bold.pointSizeF() + 0.5)
        for i, row in enumerate(rows):
            for j, val in enumerate(row):
                it = QTableWidgetItem(val)
                if j >= 3:
                    it.setTextAlignment(Qt.AlignCenter)
                    it.setFont(bold)
                if j == 0:
                    it.setIcon(driver_icon(drv_key.get(row[2], "fullrange"), 24))
                    it.setFont(bold)
                elif j == 1:
                    it.setForeground(QColor(c[{"L": "side_l", "R": "side_r"}.get(next((k for k, v in SIDES.items() if v == val), "C"), "side_c")]))
                elif j == 3:
                    it.setForeground(QColor(c["accent"]))
                elif j == 4:
                    it.setForeground(QColor(c["warn"] if val.startswith("180") else c["muted"]))
                elif j == 5:
                    it.setForeground(QColor(c["muted"] if val.startswith("0") else c["drv_sub"]))
                elif j == 6:
                    it.setForeground(QColor(c["muted"] if val in ("—", "+0.0", "-0.0", "0.0") else c["ok"]))
                self.table.setItem(i, j, it)
        self.table.verticalHeader().setDefaultSectionSize(36)
        self.report.setPlainText(data["report_text"])
        self.strips.set_channels(data["channels"], bool(data.get("gains")))
        self.plots.show_result(data)
        has_tune = "tune" in data
        self.tabs.setTabVisible(0, has_tune)
        if has_tune:
            self.eq_view.show_tune(data)
            self.tabs.setCurrentIndex(0)
        sm = data["summary"]
        scene = data.get("scene") or {}
        # предупреждения
        while self.warn_box.count():
            it = self.warn_box.takeAt(0)
            if it.widget():
                it.widget().deleteLater()
        ws = data.get("warnings") or []
        if ws:
            shown = "\n".join("• " + w for w in ws[:3]) + (f"\nи ещё {len(ws) - 3} — в отчёте" if len(ws) > 3 else "")
            self.warn_box.addWidget(banner("warn", shown))
        coh, lr = sm.get("coh_after"), sm.get("lr_after")
        good = (coh is None or coh >= 0.95) and (lr is None or lr <= 0.05)
        if coh is not None and coh < 0.85:
            kind, text = "err", "● Результат ненадёжен: сложение на кроссоверах ниже 0.85. Проверьте замеры, фильтры и полярность проводки."
        elif good and not ws:
            kind, text = "ok", "● Готово к вводу в DSP: кроссоверы сходятся, левая и правая стороны симметричны."
        elif good:
            kind, text = "warn", f"● Можно вводить в DSP, но есть замечания по точности ({len(ws)}): они ниже, подробности в отчёте."
        else:
            kind, text = "warn", "● Значения рассчитаны, но кроссоверы или симметрия L/R сходятся не полностью — см. показатели ниже."
        self.verdict.setProperty("kind", kind)
        repolish(self.verdict)
        self.verdict.label.setText(text)
        self.verdict.label.setStyleSheet("font-weight: 600; font-size: 11pt;")
        self.verdict.setVisible(True)
        q = lambda v, full: 1.0 - min(abs(v) / full, 1.0)  # noqa: E731
        if sm.get("coh_after") is not None:
            self.k_coh.set_data(f"{sm['coh_after']:.2f}", f"было {sm['coh_before']:.2f}", sm["coh_before"], sm["coh_after"],
                                "Насколько синфазно складываются соседние полосы на кроссоверах: 1 — идеально.")
        else:
            self.k_coh.clear()
        if sm.get("lr_after") is not None:
            self.k_lr.set_data(f"{sm['lr_after']:.2f} ms", f"было {sm['lr_before']:.2f} ms", q(sm["lr_before"], 1.0), q(sm["lr_after"], 1.0),
                               "Средняя разница времени прихода одноимённых левых и правых динамиков. Чем ближе к нулю, тем лучше.")
        else:
            self.k_lr.clear()
        if scene:
            self.k_itd.set_data(f"{scene['itd_after_ms']:+.2f} ms", f"было {scene['itd_before_ms']:+.2f} ms",
                                q(scene["itd_before_ms"], 1.0), q(scene["itd_after_ms"], 1.0),
                                "Разница времени между суммарными левой и правой сторонами (200–1600 Hz). Около нуля — центр посередине.")
        else:
            self.k_itd.clear()
        n = len(ws)
        self.k_warn.set_data(str(n), "всё в порядке" if n == 0 else "см. отчёт", 0, 0, status="ok" if n == 0 else "warn")

    def mark_stale(self, on: bool):
        self.stale.setVisible(on and self.done.isVisible())

    def reset(self):
        self.done.setVisible(False)
        self.empty.setVisible(True)
        self.b_export.setEnabled(False)
