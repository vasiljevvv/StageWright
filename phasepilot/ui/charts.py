"""Лёгкие графики на QPainter (без matplotlib): линии с лог-осью частоты и столбчатые диаграммы."""
from __future__ import annotations

import bisect
import math

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QGridLayout, QLabel, QScrollArea, QSizePolicy, QTabWidget, QVBoxLayout, QWidget,
)

C_BEFORE = "#9aa0a6"
C_AFTER = "#1a73e8"
C_REAR = "#e8710a"


def _nice_step(span: float, target: int = 6) -> float:
    raw = span / max(target, 1)
    mag = 10 ** math.floor(math.log10(raw))
    for m in (1, 2, 5, 10):
        if raw <= m * mag:
            return m * mag
    return 10 * mag


def _fmt_hz(v: float) -> str:
    return f"{v / 1000:g}k" if v >= 1000 else f"{v:g}"


class _Base(QWidget):
    ML, MR, MT, MB = 54, 14, 30, 34

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(180)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMouseTracking(True)
        self._title = ""
        self._ylabel = ""
        self._hover_x: float | None = None

    def plot_rect(self) -> QRectF:
        return QRectF(self.ML, self.MT, max(self.width() - self.ML - self.MR, 10), max(self.height() - self.MT - self.MB, 10))

    def _colors(self):
        pal = self.palette()
        text = pal.color(pal.ColorRole.Text)
        grid = QColor(text)
        grid.setAlpha(45)
        return pal.color(pal.ColorRole.Base), text, grid

    def _legend(self, p: QPainter, entries, text: QColor, rect: QRectF, corner="tr"):
        if not entries:
            return
        f = QFont(self.font())
        f.setPointSizeF(max(f.pointSizeF() - 1, 7))
        p.setFont(f)
        fm = p.fontMetrics()
        w = max(fm.horizontalAdvance(name) for name, *_ in entries) + 34
        h = len(entries) * (fm.height() + 2) + 6
        x = rect.right() - w - 6 if corner.endswith("r") else rect.left() + 6
        y = rect.top() + 6 if corner.startswith("t") else rect.bottom() - h - 6
        bg = QColor(self.palette().color(self.palette().ColorRole.Base))
        bg.setAlpha(220)
        p.setPen(Qt.NoPen)
        p.setBrush(bg)
        p.drawRoundedRect(QRectF(x, y, w, h), 4, 4)
        for i, (name, color, dash, dot) in enumerate(entries):
            yy = y + 5 + i * (fm.height() + 2) + fm.height() / 2
            pen = QPen(QColor(color), 2)
            if dash:
                pen.setStyle(Qt.DashLine)
            p.setPen(pen)
            if dot:
                p.setBrush(QColor(color))
                p.drawEllipse(QPointF(x + 14, yy), 3.5, 3.5)
                p.setBrush(Qt.NoBrush)
            else:
                p.drawLine(QPointF(x + 5, yy), QPointF(x + 23, yy))
            p.setPen(text)
            p.drawText(QPointF(x + 28, yy + fm.ascent() / 2 - 1), name)

    def mouseMoveEvent(self, e):
        self._hover_x = e.position().x()
        self.update()

    def leaveEvent(self, e):
        self._hover_x = None
        self.update()


class LineChart(_Base):
    """Линейный график; ось X логарифмическая (частота, Hz)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._series: list = []
        self._vlines: list = []
        self._xlim = (20.0, 20000.0)
        self._ylim: tuple | None = None

    def set_data(self, title, series, xlim=(20.0, 20000.0), ylim=None, ylabel="", vlines=()):
        self._title, self._series, self._xlim, self._ylim = title, list(series), xlim, ylim
        self._ylabel, self._vlines = ylabel, list(vlines)
        self.update()

    def _ylimits(self):
        if self._ylim is not None:
            return self._ylim
        vals = [v for s in self._series for v in s["y"]]
        if not vals:
            return (0.0, 1.0)
        lo, hi = min(vals), max(vals)
        pad = (hi - lo) * 0.08 or 1.0
        return (lo - pad, hi + pad)

    def paintEvent(self, _e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        base, text, grid = self._colors()
        p.fillRect(self.rect(), base)
        r = self.plot_rect()
        x0, x1 = self._xlim
        lx0, lx1 = math.log10(x0), math.log10(x1)
        y0, y1 = self._ylimits()
        sx = lambda x: r.left() + (math.log10(max(x, 1e-9)) - lx0) / (lx1 - lx0) * r.width()  # noqa: E731
        sy = lambda y: r.bottom() - (y - y0) / (y1 - y0) * r.height()  # noqa: E731

        small = QFont(self.font())
        small.setPointSizeF(max(small.pointSizeF() - 1, 7))
        p.setFont(small)
        # сетка X
        ticks = [m * 10.0 ** e for e in range(-1, 6) for m in range(1, 10) if x0 <= m * 10.0 ** e <= x1]
        label_set = (1, 2, 5)
        if sum(1 for t in ticks if round(t / 10 ** math.floor(math.log10(t))) in label_set) < 3:
            label_set = tuple(range(1, 10))
        for t in ticks:
            mant = round(t / 10 ** math.floor(math.log10(t)))
            major = mant in label_set
            c = QColor(grid)
            c.setAlpha(70 if major else 28)
            p.setPen(c)
            p.drawLine(QPointF(sx(t), r.top()), QPointF(sx(t), r.bottom()))
            if major:
                p.setPen(text)
                s = _fmt_hz(t)
                p.drawText(QPointF(sx(t) - p.fontMetrics().horizontalAdvance(s) / 2, r.bottom() + 14), s)
        # сетка Y
        step = _nice_step(y1 - y0)
        v = math.ceil(y0 / step) * step
        while v <= y1 + 1e-9:
            p.setPen(grid)
            p.drawLine(QPointF(r.left(), sy(v)), QPointF(r.right(), sy(v)))
            p.setPen(text)
            s = f"{v:g}"
            p.drawText(QPointF(r.left() - 6 - p.fontMetrics().horizontalAdvance(s), sy(v) + 4), s)
            v += step
        # вертикальные линии (частоты среза)
        for xv in self._vlines:
            if x0 <= xv <= x1:
                pen = QPen(text, 1, Qt.DotLine)
                p.setPen(pen)
                p.drawLine(QPointF(sx(xv), r.top()), QPointF(sx(xv), r.bottom()))
        # кривые
        p.save()
        p.setClipRect(r)
        for s in self._series:
            path = QPainterPath()
            started = False
            for x, y in zip(s["x"], s["y"]):
                pt = QPointF(sx(x), sy(y))
                if not started:
                    path.moveTo(pt)
                    started = True
                else:
                    path.lineTo(pt)
            pen = QPen(QColor(s["color"]), s.get("width", 1.6))
            pen.setJoinStyle(Qt.RoundJoin)
            if s.get("dash"):
                pen.setStyle(Qt.DashLine)
            p.setPen(pen)
            p.setBrush(Qt.NoBrush)
            p.drawPath(path)
        p.restore()
        # рамка, подписи
        p.setPen(QPen(text, 1))
        p.setBrush(Qt.NoBrush)
        p.drawRect(r)
        bold = QFont(self.font())
        bold.setBold(True)
        p.setFont(bold)
        p.drawText(QPointF(r.left(), r.top() - 10), self._title)
        p.setFont(small)
        if self._ylabel:
            p.save()
            p.translate(12, r.center().y())
            p.rotate(-90)
            p.drawText(QPointF(-p.fontMetrics().horizontalAdvance(self._ylabel) / 2, 0), self._ylabel)
            p.restore()
        # легенда
        self._legend(p, [(s["label"], s["color"], s.get("dash"), False) for s in self._series if s.get("label")], text, r,
                     corner=self._legend_corner())
        # курсор
        if self._hover_x is not None and r.left() <= self._hover_x <= r.right() and self._series:
            fx = 10 ** (lx0 + (self._hover_x - r.left()) / r.width() * (lx1 - lx0))
            p.setPen(QPen(text, 1, Qt.DashLine))
            p.drawLine(QPointF(self._hover_x, r.top()), QPointF(self._hover_x, r.bottom()))
            lines = [f"{fx:.0f} Hz" if fx >= 100 else f"{fx:.1f} Hz"]
            for s in self._series:
                if not s.get("label"):
                    continue
                i = min(max(bisect.bisect_left(s["x"], fx), 0), len(s["x"]) - 1)
                lines.append(f"{s['label']}: {s['y'][i]:.2f}")
            fm = p.fontMetrics()
            w = max(fm.horizontalAdvance(t) for t in lines) + 10
            h = len(lines) * (fm.height() + 1) + 6
            bx = self._hover_x + 10 if self._hover_x + 10 + w < r.right() else self._hover_x - w - 10
            bg = QColor(base)
            bg.setAlpha(235)
            p.setPen(QPen(text, 1))
            p.setBrush(bg)
            p.drawRect(QRectF(bx, r.top() + 4, w, h))
            p.setPen(text)
            for i, t in enumerate(lines):
                p.drawText(QPointF(bx + 5, r.top() + 4 + 3 + (i + 1) * (fm.height() + 1) - 3), t)
        p.end()

    def _legend_corner(self):
        return "br" if self._ylim and self._ylim[0] < 0 or (self._ylim and self._ylim[1] > 2) else "bl"


class BarChart(_Base):
    """Группы столбцов по категориям; необязательные точки на правой оси (например, rotation)."""

    MR = 52

    def __init__(self, parent=None):
        super().__init__(parent)
        self.MB = 70
        self._cats: list = []
        self._bars: list = []
        self._dots: dict | None = None

    def set_data(self, title, categories, bars, dots=None, ylabel=""):
        """bars: [{"name","values","color"}]; dots: {"name","values","color","ylim":(lo,hi),"ylabel"} или None."""
        self._title, self._cats, self._bars, self._dots, self._ylabel = title, list(categories), list(bars), dots, ylabel
        self.update()

    def paintEvent(self, _e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        base, text, grid = self._colors()
        p.fillRect(self.rect(), base)
        r = self.plot_rect()
        vals = [v for b in self._bars for v in b["values"]] or [0.0]
        lo, hi = min(0.0, min(vals)), max(0.0, max(vals))
        pad = (hi - lo) * 0.1 or 0.5
        lo = lo - pad if lo < 0 else 0.0
        hi = hi + pad
        sy = lambda y: r.bottom() - (y - lo) / (hi - lo) * r.height()  # noqa: E731
        small = QFont(self.font())
        small.setPointSizeF(max(small.pointSizeF() - 1, 7))
        p.setFont(small)
        step = _nice_step(hi - lo)
        v = math.ceil(lo / step) * step
        while v <= hi + 1e-9:
            p.setPen(grid)
            p.drawLine(QPointF(r.left(), sy(v)), QPointF(r.right(), sy(v)))
            p.setPen(text)
            s = f"{v:g}"
            p.drawText(QPointF(r.left() - 6 - p.fontMetrics().horizontalAdvance(s), sy(v) + 4), s)
            v += step
        n = max(len(self._cats), 1)
        slot = r.width() / n
        nb = max(len(self._bars), 1)
        bw = min(slot * 0.8 / nb, 40)
        for i, cat in enumerate(self._cats):
            cx = r.left() + slot * (i + 0.5)
            for j, b in enumerate(self._bars):
                x = cx - nb * bw / 2 + j * bw
                y = sy(b["values"][i])
                p.setPen(Qt.NoPen)
                p.setBrush(QColor(b["color"]))
                p.drawRect(QRectF(x, min(y, sy(0)), bw * 0.92, abs(sy(0) - y)))
            p.save()
            p.setPen(text)
            p.translate(cx, r.bottom() + 8)
            p.rotate(30)
            p.drawText(QPointF(0, 8), cat)
            p.restore()
        p.setPen(QPen(text, 1))
        p.drawLine(QPointF(r.left(), sy(0)), QPointF(r.right(), sy(0)))
        p.setBrush(Qt.NoBrush)
        p.drawRect(r)
        # правая ось
        if self._dots:
            d0, d1 = self._dots.get("ylim", (0, 360))
            sd = lambda y: r.bottom() - (y - d0) / (d1 - d0) * r.height()  # noqa: E731
            st = _nice_step(d1 - d0, 6)
            t = math.ceil(d0 / st) * st
            while t <= d1 + 1e-9:
                p.setPen(text)
                p.drawText(QPointF(r.right() + 6, sd(t) + 4), f"{t:g}")
                t += st
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(self._dots["color"]))
            for i, y in enumerate(self._dots["values"]):
                p.drawEllipse(QPointF(r.left() + slot * (i + 0.5), sd(y)), 4.5, 4.5)
            if self._dots.get("ylabel"):
                p.save()
                p.setPen(text)
                p.translate(self.width() - 6, r.center().y())
                p.rotate(-90)
                lab = self._dots["ylabel"]
                p.drawText(QPointF(-p.fontMetrics().horizontalAdvance(lab) / 2, 0), lab)
                p.restore()
        bold = QFont(self.font())
        bold.setBold(True)
        p.setFont(bold)
        p.setPen(text)
        p.drawText(QPointF(r.left(), r.top() - 10), self._title)
        p.setFont(small)
        if self._ylabel:
            p.save()
            p.translate(12, r.center().y())
            p.rotate(-90)
            p.drawText(QPointF(-p.fontMetrics().horizontalAdvance(self._ylabel) / 2, 0), self._ylabel)
            p.restore()
        entries = [(b["name"], b["color"], False, False) for b in self._bars]
        if self._dots:
            entries.append((self._dots["name"], self._dots["color"], False, True))
        self._legend(p, entries, text, r, corner="tr")
        p.end()


class PlotsView(QTabWidget):
    """Четыре вкладки графиков; наполняются словарём результата, пришедшим из движка."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._empty = QLabel("Нажмите «Рассчитать», чтобы увидеть графики.")
        self._empty.setAlignment(Qt.AlignCenter)
        self.addTab(self._empty, "Графики")
        self._pages: list = []

    # ---------- наполнение ----------
    def show_result(self, d: dict) -> None:
        while self.count():
            self.removeTab(0)
        self._pages = []
        self._add("Сумма (АЧХ)", self._sums_page(d))
        self._add("Кроссоверы", self._cross_page(d))
        self._add("Сцена L/R", self._scene_page(d))
        self._add("Настройки", self._settings_page(d))

    def _add(self, title, widget):
        self.addTab(widget, title)
        self._pages.append((title, widget))

    def pages(self):
        return list(self._pages)

    def render_pngs(self, width: int = 1200):
        """[(название, QPixmap)] — страницы графиков, отрисованные в фиксированном размере для экспорта."""
        out = []
        for title, w in self._pages:
            if isinstance(w, QScrollArea):
                inner = w.widget()
                rows = (inner.layout().count() + 1) // 2
                inner.resize(width, max(700, rows * 260))
                target = inner
            else:
                w.resize(width, 700)
                target = w
            out.append((title, target.grab()))
        return out

    @staticmethod
    def _sums_page(d):
        page = QWidget()
        v = QVBoxLayout(page)
        f = d["f"]
        names = {"L": "Левая сторона", "R": "Правая сторона"}
        for side in ("L", "R"):
            s = d["sums"].get(side)
            if not s:
                continue
            ch = LineChart()
            series = [
                {"x": f, "y": s["before"], "color": C_BEFORE, "width": 1.3, "label": "до"},
                {"x": f, "y": s["after"], "color": C_AFTER, "width": 1.8, "label": "после (прогноз)"},
            ]
            if s.get("after_rear"):
                series.append({"x": f, "y": s["after_rear"], "color": C_REAR, "width": 1.0, "dash": True,
                               "label": "после, вместе с rear fill"})
            if d.get("target_curve"):
                series.append({"x": f, "y": d["target_curve"], "color": "#188038", "width": 1.2, "dash": True,
                               "label": "целевая кривая (по уровню сумм)"})
            top = max(max(s["before"]), max(s["after"]))
            ch.set_data(f"Сумма фронта — {names[side]}", series, ylim=(top - 40, top + 3), ylabel="dB")
            v.addWidget(ch)
        return page

    @staticmethod
    def _cross_page(d):
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        page = QWidget()
        scroll.setWidget(page)
        grid = QGridLayout(page)
        pairs = d["pairs"]
        if not pairs:
            grid.addWidget(QLabel("Нет пар кроссовера — проверьте частоты и типы фильтров."), 0, 0)
            return scroll
        cols = 2 if len(pairs) > 1 else 1
        for i, pr in enumerate(pairs):
            ch = LineChart()
            ch.setMinimumHeight(220)
            ch.set_data(
                f"{pr['a']} + {pr['b']} ({pr['fc']:.0f} Hz): {pr['mean_before']:.2f} → {pr['mean_after']:.2f}",
                [{"x": pr["f"], "y": pr["before"], "color": C_BEFORE, "width": 1.3, "label": "до"},
                 {"x": pr["f"], "y": pr["after"], "color": C_AFTER, "width": 1.8, "label": "после"}],
                xlim=(pr["f"][0], pr["f"][-1]), ylim=(0.0, 1.05), vlines=[pr["fc"]],
            )
            grid.addWidget(ch, i // cols, i % cols)
        return scroll

    @staticmethod
    def _scene_page(d):
        page = QWidget()
        v = QVBoxLayout(page)
        ch = BarChart()
        if d["lr"]:
            ch.set_data(
                "Симметрия сцены: разница прихода правых и левых излучателей",
                [x["driver"] for x in d["lr"]],
                [{"name": "до", "values": [x["before"] for x in d["lr"]], "color": C_BEFORE},
                 {"name": "после", "values": [x["after"] for x in d["lr"]], "color": C_AFTER}],
                ylabel="приход R − L, ms",
            )
        else:
            ch.set_data("Нет пар L/R", [], [])
        v.addWidget(ch)
        return page

    @staticmethod
    def _settings_page(d):
        page = QWidget()
        v = QVBoxLayout(page)
        ch = BarChart()
        chs = d["channels"]
        ch.set_data(
            "Рекомендуемые задержки и phase rotation",
            [c["name"] for c in chs],
            [{"name": "задержка DSP, ms", "values": [c["delay_ms"] for c in chs], "color": C_AFTER}],
            dots={"name": "rotation, °", "values": [c["rot_deg"] for c in chs], "color": C_REAR,
                  "ylim": (0, 360), "ylabel": "rotation, °"},
            ylabel="ms",
        )
        v.addWidget(ch)
        return page
