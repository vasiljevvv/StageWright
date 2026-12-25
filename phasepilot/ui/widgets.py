"""Собственные элементы интерфейса Stagewright: шаги-«тракт», чипы, слот для файла, сворачиваемый блок, показатель «до → после»."""
from __future__ import annotations

import os

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import (
    QButtonGroup, QComboBox, QFileDialog, QFrame, QHBoxLayout, QLabel, QPushButton, QSizePolicy,
    QToolButton, QVBoxLayout, QWidget,
)

from . import theme


def repolish(w: QWidget) -> None:
    w.style().unpolish(w)
    w.style().polish(w)
    w.update()


def label(text: str = "", role: str | None = None, wrap: bool = False) -> QLabel:
    lb = QLabel(text)
    if role:
        lb.setProperty("role", role)
    lb.setWordWrap(wrap)
    return lb


def rule(vertical: bool = False) -> QFrame:
    fr = QFrame()
    fr.setProperty("role", "vrule" if vertical else "rule")
    fr.setFrameShape(QFrame.NoFrame)
    return fr


def chip(text: str, kind: str = "idle") -> QLabel:
    lb = QLabel(text)
    lb.setProperty("chip", kind)
    lb.setAlignment(Qt.AlignCenter)
    lb.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Fixed)
    return lb


def set_chip(lb: QLabel, text: str, kind: str) -> None:
    lb.setText(text)
    lb.setProperty("chip", kind)
    repolish(lb)


SIDE_TEXT = {"L": "L", "R": "R", "C": "C"}


def side_badge(side: str) -> QLabel:
    lb = chip(SIDE_TEXT.get(side, "?"), f"side_{side}" if side in SIDE_TEXT else "idle")
    lb.setFixedWidth(24)
    return lb


# ---------------------------------------------------------------------------
class StepRail(QWidget):
    """Вертикальный «тракт сигнала»: узлы-шаги, соединённые линией. Состояния: done / current / todo / locked."""

    selected = Signal(int)
    ROW = 62

    def __init__(self, steps, tools=(), parent=None):
        super().__init__(parent)
        self.setObjectName("rail")
        self.steps = list(steps)  # [(название, пояснение)]
        self.tools = list(tools)  # [(название, пояснение)] — под чертой
        self.state = ["todo"] * len(self.steps)
        self.tool_state = ["todo"] * len(self.tools)
        self.current = 0  # индекс: 0..n-1 — шаги, n.. — инструменты
        self._hover = -1
        self.setFixedWidth(212)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.TabFocus)
        self.setMinimumHeight(self.ROW * (len(self.steps) + len(self.tools)) + 60)
        self.setAccessibleName("Шаги настройки")

    def set_states(self, states, current: int) -> None:
        self.state, self.current = list(states), current
        self.update()

    def _y(self, i: int) -> float:
        n = len(self.steps)
        if i < n:
            return 28 + i * self.ROW
        return 28 + n * self.ROW + 30 + (i - n) * 52

    def _index_at(self, y: float) -> int:
        total = len(self.steps) + len(self.tools)
        for i in range(total):
            h = self.ROW if i < len(self.steps) else 52
            if self._y(i) - 22 <= y < self._y(i) - 22 + h:
                return i
        return -1

    def paintEvent(self, _e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        c = theme.colors()
        n = len(self.steps)
        x = 30.0
        title_f = QFont(self.font())
        title_f.setPointSizeF(10.5)
        sub_f = QFont(self.font())
        sub_f.setPointSizeF(8.5)
        # линия тракта
        for i in range(n - 1):
            done = self.state[i] == "done"
            p.setPen(QPen(QColor(c["ok"] if done else c["line"]), 2.5))
            p.drawLine(QPointF(x, self._y(i) + 13), QPointF(x, self._y(i + 1) - 13))
        total = n + len(self.tools)
        for i in range(total):
            y = self._y(i)
            is_tool = i >= n
            st = (self.tool_state[i - n] if is_tool else self.state[i])
            cur = i == self.current
            hover = i == self._hover and st != "locked"
            if hover or cur:
                bg = QColor(c["raised"] if cur else c["surface"])
                p.setPen(Qt.NoPen)
                p.setBrush(bg)
                h = self.ROW - 8 if not is_tool else 44
                p.drawRoundedRect(QRectF(8, y - 22, self.width() - 16, h), 9, 9)
            # узел
            r = 12.0
            if cur:
                col = QColor(c["accent"])
            elif st == "done":
                col = QColor(c["ok"])
            else:
                col = QColor(c["line"])
            if cur:  # мягкое свечение вокруг текущего шага
                for k, a in ((7, 28), (4, 46)):
                    g = QColor(c["glow"])
                    g.setAlpha(a)
                    p.setPen(Qt.NoPen)
                    p.setBrush(g)
                    p.drawEllipse(QPointF(x, y), r + k, r + k)
            if st == "done" and not cur:
                p.setPen(Qt.NoPen)
                p.setBrush(col)
                p.drawEllipse(QPointF(x, y), r, r)
                p.setPen(QPen(QColor(c["bg"]), 2.4, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
                p.drawPolyline([QPointF(x - 4.8, y + 0.5), QPointF(x - 1.3, y + 4.2), QPointF(x + 5.2, y - 3.8)])
            elif cur:
                p.setPen(Qt.NoPen)
                p.setBrush(col)
                p.drawEllipse(QPointF(x, y), r, r)
                p.setPen(QColor(c["on_accent"]))
                nf = QFont(self.font())
                nf.setPointSizeF(10)
                nf.setWeight(QFont.Bold)
                p.setFont(nf)
                p.drawText(QRectF(x - r, y - r, 2 * r, 2 * r), Qt.AlignCenter, "•" if is_tool else str(i + 1))
            else:
                p.setPen(QPen(QColor(c["muted"] if st != "locked" else c["line"]), 2.0))
                p.setBrush(QColor(c["surface"]))
                p.drawEllipse(QPointF(x, y), r, r)
                p.setPen(QColor(c["muted"] if st != "locked" else c["line"]))
                nf = QFont(self.font())
                nf.setPointSizeF(9.5)
                nf.setWeight(QFont.DemiBold)
                p.setFont(nf)
                p.drawText(QRectF(x - r, y - r, 2 * r, 2 * r), Qt.AlignCenter, "•" if is_tool else str(i + 1))
            # подписи
            name, sub = (self.tools[i - n] if is_tool else self.steps[i])
            col = c["ink"] if (st != "locked" and (cur or st == "done")) else c["muted"]
            p.setFont(title_f)
            tf = QFont(title_f)
            tf.setWeight(QFont.DemiBold if cur else QFont.Normal)
            p.setFont(tf)
            p.setPen(QColor(col))
            p.drawText(QRectF(52, y - 20, self.width() - 60, 22), Qt.AlignVCenter | Qt.AlignLeft, name)
            p.setFont(sub_f)
            p.setPen(QColor(c["muted"]))
            p.drawText(QRectF(52, y + 1, self.width() - 60, 18), Qt.AlignVCenter | Qt.AlignLeft, sub)
        if self.tools:
            ly = self._y(n) - 24
            p.setPen(QPen(QColor(c["line"]), 1))
            p.drawLine(QPointF(14, ly), QPointF(self.width() - 14, ly))

    def sizeHint(self):
        return QSize(212, self.minimumHeight())

    def mouseMoveEvent(self, e):
        i = self._index_at(e.position().y())
        if i != self._hover:
            self._hover = i
            self.setCursor(Qt.PointingHandCursor if i >= 0 else Qt.ArrowCursor)
            self.update()

    def leaveEvent(self, _e):
        self._hover = -1
        self.update()

    def mousePressEvent(self, e):
        i = self._index_at(e.position().y())
        if i >= 0:
            self.selected.emit(i)

    def keyPressEvent(self, e):
        total = len(self.steps) + len(self.tools)
        if e.key() in (Qt.Key_Down, Qt.Key_Right):
            self.selected.emit(min(self.current + 1, total - 1))
        elif e.key() in (Qt.Key_Up, Qt.Key_Left):
            self.selected.emit(max(self.current - 1, 0))
        else:
            super().keyPressEvent(e)


# ---------------------------------------------------------------------------
class Segmented(QWidget):
    """Переключатель из нескольких кнопок (один выбор)."""

    changed = Signal(object)

    def __init__(self, options, parent=None):
        super().__init__(parent)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        self.group = QButtonGroup(self)
        self.group.setExclusive(True)
        self._values = []
        for i, (val, text) in enumerate(options):
            b = QPushButton(text)
            b.setCheckable(True)
            b.setProperty("seg", "first" if i == 0 else ("last" if i == len(options) - 1 else "true"))
            b.setCursor(Qt.PointingHandCursor)
            self.group.addButton(b, i)
            lay.addWidget(b)
            self._values.append(val)
        self.group.idClicked.connect(lambda i: self.changed.emit(self._values[i]))
        self.set_value(self._values[0])

    def value(self):
        return self._values[max(self.group.checkedId(), 0)]

    def set_value(self, v) -> None:
        if v in self._values:
            self.group.button(self._values.index(v)).setChecked(True)

    def clear(self) -> None:
        """Снимает выбор (значение «своё»)."""
        self.group.setExclusive(False)
        for b in self.group.buttons():
            b.setChecked(False)
        self.group.setExclusive(True)


class Collapsible(QWidget):
    def __init__(self, title: str, body: QWidget, opened: bool = False, parent=None):
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)
        self.btn = QToolButton()
        self.btn.setProperty("role", "fold")
        self.btn.setText(title)
        self.btn.setCheckable(True)
        self.btn.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.btn.setArrowType(Qt.RightArrow)
        self.btn.setCursor(Qt.PointingHandCursor)
        self.body = body
        lay.addWidget(self.btn, 0, Qt.AlignLeft)
        lay.addWidget(body)
        self.btn.toggled.connect(self._toggle)
        self.btn.setChecked(opened)
        self._toggle(opened)

    def _toggle(self, on: bool) -> None:
        self.body.setVisible(on)
        self.btn.setArrowType(Qt.DownArrow if on else Qt.RightArrow)


# ---------------------------------------------------------------------------
class FileSlot(QFrame):
    """Ячейка выбора файла замера: пунктир, пока пусто; перетаскивание файла; для .mdat — выбор измерения."""

    changed = Signal()

    def __init__(self, engine, prompt: str, parent=None):
        super().__init__(parent)
        self.engine = engine
        self.prompt = prompt
        self.path = ""
        self.index = -1
        self._token = 0
        self._titles: list = []
        self.setProperty("role", "slot")
        self.setProperty("filled", "false")
        self.setAcceptDrops(True)
        self.setMinimumHeight(54)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(10, 6, 8, 6)
        lay.setSpacing(8)
        col = QVBoxLayout()
        col.setSpacing(2)
        self.name = QLabel(prompt)
        self.name.setProperty("role", "muted")
        self.name.setMinimumWidth(80)
        self.name.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.meas = QComboBox()
        self.meas.setVisible(False)
        self.meas.setMinimumWidth(120)
        col.addWidget(self.name)
        col.addWidget(self.meas)
        lay.addLayout(col, 1)
        self.status = chip("", "idle")
        self.status.setVisible(False)
        lay.addWidget(self.status)
        self.pick = QPushButton("Выбрать…")
        self.pick.setProperty("kind", "link")
        self.pick.setCursor(Qt.PointingHandCursor)
        self.pick.clicked.connect(self.browse)
        lay.addWidget(self.pick)
        self.clear_btn = QPushButton("✕")
        self.clear_btn.setProperty("kind", "flat")
        self.clear_btn.setFixedWidth(28)
        self.clear_btn.setToolTip("Убрать файл")
        self.clear_btn.clicked.connect(lambda: self.set_value("", -1))
        self.clear_btn.setVisible(False)
        lay.addWidget(self.clear_btn)
        self.meas.currentIndexChanged.connect(self._meas_changed)

    # --- значение ---
    def value(self):
        return self.path, self.index

    def is_valid(self) -> bool:
        return bool(self.path) and os.path.isfile(self.path) and self.status.property("chip") in ("ok", "warn")

    def set_value(self, path: str, index: int = -1, emit: bool = True) -> None:
        self.path, self.index = path, index
        self._token += 1
        filled = bool(path)
        self.setProperty("filled", "true" if filled else "false")
        repolish(self)
        self.name.setText(os.path.basename(path) if filled else self.prompt)
        self.name.setToolTip(path)
        self.name.setProperty("role", "" if filled else "muted")
        repolish(self.name)
        self.pick.setText("Заменить" if filled else "Выбрать…")
        self.clear_btn.setVisible(filled)
        self.meas.setVisible(False)
        self.status.setVisible(filled)
        if filled:
            self._check()
        if emit:
            self.changed.emit()

    def browse(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Замер REW", "", "Замеры REW (*.mdat *.txt *.csv);;Все файлы (*)")
        if path:
            self.set_value(path, -1)

    # --- проверка файла в движке ---
    def _check(self) -> None:
        if not os.path.isfile(self.path):
            set_chip(self.status, "файл не найден", "err")
            return
        set_chip(self.status, "проверка…", "idle")
        token, want = self._token, max(self.index, 0)
        self.engine.request(
            "inspect", {"path": self.path, "index": want},
            on_result=lambda d, t=token: self._inspected(t, d),
            on_error=lambda m, u, t=token: self._failed(t, m),
        )

    def _failed(self, token, msg):
        if token == self._token:
            set_chip(self.status, "ошибка", "err")
            self.status.setToolTip(msg)
            self.name.setToolTip(f"{self.path}\n{msg}")

    def _inspected(self, token, d):
        if token != self._token:
            return
        if d["kind"] == "mdat":
            self._titles = d["titles"]
            self.meas.blockSignals(True)
            self.meas.clear()
            for i, t in enumerate(d["titles"]):
                self.meas.addItem(f"{i + 1}. {t}", i)
            self.meas.setCurrentIndex(d["index"])
            self.meas.blockSignals(False)
            self.meas.setVisible(True)
            if self.index < 0:
                self.index = d["index"]
        if d.get("aliasing"):
            set_chip(self.status, "редкая сетка частот", "warn")
            self.status.setToolTip("Слишком редкая сетка частот для надёжной развёртки фазы. Экспортируйте замер с шагом не реже 1/48 октавы.")
        else:
            set_chip(self.status, f"{d['n']} точек", "ok")
            self.status.setToolTip(f"{d['f_lo']:.0f}–{d['f_hi']:.0f} Hz")
        self.changed.emit()

    def _meas_changed(self, *_):
        if self.meas.isVisible():
            self.index = int(self.meas.currentData())
            self.changed.emit()

    # --- перетаскивание ---
    def dragEnterEvent(self, e):
        if dropped_paths(e.mimeData()):
            e.acceptProposedAction()
            self.setProperty("drag", "true")
            repolish(self)
        else:
            e.ignore()

    def dragMoveEvent(self, e):
        # без явного accept в dragMove Windows показывает «запрещающий» курсор и не доставляет drop
        if dropped_paths(e.mimeData()):
            e.acceptProposedAction()
        else:
            e.ignore()

    def dragLeaveEvent(self, _e):
        self.setProperty("drag", "false")
        repolish(self)

    def dropEvent(self, e):
        self.setProperty("drag", "false")
        repolish(self)
        paths = dropped_paths(e.mimeData())
        if paths:
            e.acceptProposedAction()
            self.set_value(paths[0], -1)


def dropped_paths(mime) -> list:
    """Пути файлов из перетаскивания: file:// URL (Проводник, большинство программ) или текст с путём (некоторые Java-программы)."""
    out: list = []
    try:
        if mime.hasUrls():
            for u in mime.urls():
                lp = u.toLocalFile()
                if lp:
                    out.append(lp)
        if not out and mime.hasText():
            for line in mime.text().replace("\r", "\n").split("\n"):
                t = line.strip().strip('"')
                if t.lower().startswith("file:///"):
                    t = t[8:] if (len(t) > 9 and t[9] == ":") else t[7:]
                if t and os.path.isfile(t):
                    out.append(t)
    except Exception:  # noqa: BLE001
        return []
    return [p for p in out if os.path.isfile(p)]


# ---------------------------------------------------------------------------
class Meter(QWidget):
    """Тонкая полоса «до → после»: серая метка — было, цветная заливка — стало (доля от шкалы 0…1)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.before = 0.0
        self.after = 0.0
        self.status = "ok"
        self.setFixedHeight(12)
        self.setMinimumWidth(120)

    def set_values(self, before: float, after: float) -> None:
        self.before, self.after = max(0.0, min(1.0, before)), max(0.0, min(1.0, after))
        self.update()

    def paintEvent(self, _e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        c = theme.colors()
        r = QRectF(0, 3, self.width(), 6)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(c["raised"]))
        p.drawRoundedRect(r, 3, 3)
        col = QColor(c[self.status])
        # сегменты «как у индикатора уровня»: заливка до значения «после»
        seg_n, gap = 24, 2.0
        sw = (self.width() - gap * (seg_n - 1)) / seg_n
        for i in range(seg_n):
            on = (i + 0.5) / seg_n <= self.after
            cc = QColor(col) if on else QColor(c["line"])
            p.setBrush(cc)
            p.drawRoundedRect(QRectF(i * (sw + gap), 3, sw, 6), 1.5, 1.5)
        x = self.width() * self.before  # белая метка — «было»
        p.setPen(QPen(QColor(c["ink"]), 2))
        p.drawLine(QPointF(x, 0), QPointF(x, 12))


class Kpi(QFrame):
    """Показатель результата: карточка с названием, крупным значением «после», «было …» и индикатором уровня.
    Цвет значения и индикатора — статус: ok (зелёный), warn (янтарный), err (красный)."""

    def __init__(self, name: str, parent=None):
        super().__init__(parent)
        self.setProperty("role", "card")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 12, 16, 14)
        lay.setSpacing(3)
        self.name = label(name, "kpiname")
        self.value = label("—", "kpi")
        self.was = label("", "hint")
        self.meter = Meter()
        for w in (self.name, self.value, self.was, self.meter):
            lay.addWidget(w)

    def set_status(self, status: str) -> None:
        for w in (self, self.value):
            w.setProperty("status", status)
            repolish(w)
        self.meter.status = status
        self.meter.update()

    def set_data(self, after_text: str, was_text: str, before: float, after: float, tip: str = "", status: str | None = None) -> None:
        self.value.setText(after_text)
        self.was.setText(was_text)
        self.meter.set_values(before, after)
        if status is None:
            status = "ok" if after >= 0.8 else ("warn" if after >= 0.5 else "err")
        self.set_status(status)
        self.setToolTip(tip)

    def clear(self) -> None:
        self.value.setText("—")
        self.was.setText("")
        self.meter.set_values(0, 0)
        self.set_status("ok")


def banner(kind: str, text: str) -> QFrame:
    fr = QFrame()
    fr.setProperty("role", "banner")
    fr.setProperty("kind", kind)
    lay = QHBoxLayout(fr)
    lay.setContentsMargins(12, 8, 12, 8)
    lb = QLabel(text)
    lb.setWordWrap(True)
    lay.addWidget(lb)
    fr.label = lb
    return fr


# ---------------------------------------------------------------------------
class ChannelStrips(QWidget):
    """Результат в виде «стрипов» каналов, как в редакторах DSP: значок излучателя, имя и четыре показания —
    delay, polarity, phase rotation, gain. Цвет значения подсказывает, что нужно сделать в DSP."""

    COLS = 3

    def __init__(self, parent=None):
        super().__init__(parent)
        from PySide6.QtWidgets import QGridLayout, QScrollArea

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 8, 0, 0)
        self._scroll = QScrollArea()
        self._scroll.setWidgetResizable(True)
        self._inner = QWidget()
        self._grid = QGridLayout(self._inner)
        self._grid.setContentsMargins(0, 0, 6, 0)
        self._grid.setSpacing(12)
        self._scroll.setWidget(self._inner)
        outer.addWidget(self._scroll)

    def _clear(self):
        while self._grid.count():
            it = self._grid.takeAt(0)
            if it.widget():
                it.widget().deleteLater()

    @staticmethod
    def _readout(caption: str, value: str, color: str, strong: bool = True) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        cap = QLabel(caption)
        cap.setProperty("role", "kpiname")
        val = QLabel(value)
        val.setStyleSheet(f"color: {color}; font-size: 14pt; font-weight: {'700' if strong else '500'};")
        lay.addWidget(cap)
        lay.addWidget(val)
        return w

    def set_channels(self, chans: list, has_gain: bool) -> None:
        from .icons import driver_color, driver_icon
        from ..core.model import DRIVERS

        self._clear()
        c = theme.colors()
        for i, ch in enumerate(chans):
            card = QFrame()
            card.setProperty("role", "card")
            col = driver_color(ch["driver"]).name()
            card.setStyleSheet(f"QFrame[role=\"card\"] {{ border-left: 4px solid {col}; }}")
            lay = QVBoxLayout(card)
            lay.setContentsMargins(14, 12, 14, 12)
            lay.setSpacing(8)
            top = QHBoxLayout()
            ic = QLabel()
            ic.setPixmap(driver_icon(ch["driver"], 34).pixmap(34, 34))
            top.addWidget(ic)
            names = QVBoxLayout()
            names.setSpacing(0)
            nm = QLabel(ch["name"])
            nm.setProperty("role", "h3")
            names.addWidget(nm)
            names.addWidget(label(DRIVERS.get(ch["driver"], ch["driver"]), "muted"))
            top.addLayout(names, 1)
            top.addWidget(side_badge(ch["side"]), 0, Qt.AlignTop)
            lay.addLayout(top)
            lay.addWidget(rule())
            row = QHBoxLayout()
            row.setSpacing(14)
            inv = int(ch["pol_deg"]) == 180
            rot = float(ch["rot_deg"])
            gain = float(ch.get("gain_db", 0.0))
            row.addWidget(self._readout("Delay", f"{ch['delay_ms']:.2f} ms", c["accent"]))
            row.addWidget(self._readout("Polarity", f"{int(ch['pol_deg'])}°", c["warn"] if inv else c["muted"]))
            row.addWidget(self._readout("Rotation", f"{rot:.0f}°", c["drv_sub"] if rot else c["muted"]))
            if has_gain:
                row.addWidget(self._readout("Gain", f"{gain:+.1f} dB", c["ok"] if abs(gain) > 1e-9 else c["muted"]))
            lay.addLayout(row)
            self._grid.addWidget(card, i // self.COLS, i % self.COLS)
        for j in range(self.COLS):
            self._grid.setColumnStretch(j, 1)
        self._grid.setRowStretch(len(chans) // self.COLS + 1, 1)
