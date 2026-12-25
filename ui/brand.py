"""Фирменный знак PhasePilot: плитка с двумя синусоидами — левый (синий) и правый (коралловый) каналы приходят со сдвигом
фаз и сводятся в одну линию. Рисуется кодом (QPainter), поэтому одинаково резок на любом размере; те же функции
используются для значка окна, логотипа в шапке и файлов assets/ (tools/make_icons.py).
"""
from __future__ import annotations

import math

from PySide6.QtCore import QPointF, QRectF, QSize, Qt
from PySide6.QtGui import (
    QBrush, QColor, QFont, QIcon, QLinearGradient, QPainter, QPainterPath, QPen, QPixmap, QRadialGradient,
)
from PySide6.QtWidgets import QHBoxLayout, QLabel, QWidget

from . import theme

NAME = "Stagewright"
TAGLINE = "Automatic soundstage tuning for car audio"
TAGLINE_RU = "Сцена в салоне: автоматическая настройка по замерам REW"

BLUE = QColor("#5B9BFF")
CORAL = QColor("#FF8060")
WHITE = QColor("#F4F8FF")
TILE_TOP = QColor("#1E2635")
TILE_BOT = QColor("#090B10")


def _smooth(a: float, b: float, x: float) -> float:
    t = min(max((x - a) / (b - a), 0.0), 1.0)
    return t * t * (3 - 2 * t)


def _wave(x0, x1, cy, amp, cycles, theta0, sign, n=120, t_from=0.0, t_to=1.0):
    """Синусоида с затухающим сдвигом фазы theta: к концу сдвиг исчезает, и линии совпадают."""
    path = QPainterPath()
    first = True
    for i in range(n + 1):
        t = t_from + (t_to - t_from) * i / n
        x = x0 + (x1 - x0) * t
        th = theta0 * (1.0 - _smooth(0.34, 0.78, t))
        y = cy - amp * math.sin(2 * math.pi * cycles * t + sign * th)
        if first:
            path.moveTo(x, y)
            first = False
        else:
            path.lineTo(x, y)
    return path


def draw_mark(p: QPainter, rect: QRectF, tile: bool = True, glow: bool = True) -> None:
    """Знак Stagewright: две колонки внизу (левая — синяя, правая — коралловая) излучают дуги-фронты волн;
    дуги сходятся в одной светящейся точке — центре сцены. Рисуется кодом, резок на любом размере."""
    p.save()
    p.setRenderHint(QPainter.Antialiasing)
    s = min(rect.width(), rect.height())
    p.translate(rect.center().x() - s / 2, rect.center().y() - s / 2)
    p.scale(s, s)
    if tile:
        g = QLinearGradient(0, 0, 0, 1)
        g.setColorAt(0, TILE_TOP)
        g.setColorAt(1, TILE_BOT)
        p.setPen(QPen(QColor("#33405A"), 0.012))
        p.setBrush(QBrush(g))
        p.drawRoundedRect(QRectF(0.01, 0.01, 0.98, 0.98), 0.23, 0.23)
        p.setClipPath(_rounded(0.01, 0.01, 0.98, 0.98, 0.23))
    small = s < 30
    cx, cy = 0.5, 0.36            # центр сцены
    spk = ((0.20, 0.80, BLUE), (0.80, 0.80, CORAL))
    n_arcs = 2 if small else 3
    w = 0.085 if small else 0.042
    for sx, sy, col in spk:
        d = math.hypot(cx - sx, cy - sy)
        ang = math.degrees(math.atan2(-(cy - sy), cx - sx))  # направление на центр (Qt: y вверх инвертирован)
        for i in range(n_arcs):
            r = d * (0.36 + 0.25 * i) if not small else d * (0.5 + 0.38 * i)
            c = QColor(col)
            c.setAlphaF(0.45 + 0.55 * (i / max(1, n_arcs - 1)))
            span = 36 if not small else 44
            path = QPainterPath()
            path.arcMoveTo(QRectF(sx - r, sy - r, 2 * r, 2 * r), ang + span / 2)
            path.arcTo(QRectF(sx - r, sy - r, 2 * r, 2 * r), ang + span / 2, -span)
            if glow and not small:
                gc = QColor(col)
                gc.setAlpha(40)
                p.setPen(QPen(gc, w * 2.0, Qt.SolidLine, Qt.RoundCap))
                p.setBrush(Qt.NoBrush)
                p.drawPath(path)
            p.setPen(QPen(c, w, Qt.SolidLine, Qt.RoundCap))
            p.setBrush(Qt.NoBrush)
            p.drawPath(path)
        # колонка
        p.setPen(Qt.NoPen)
        p.setBrush(col)
        p.drawEllipse(QPointF(sx, sy), 0.055 if not small else 0.07, 0.055 if not small else 0.07)
    if not small:
        rg = QRadialGradient(QPointF(cx, cy), 0.14)
        rg.setColorAt(0, QColor(255, 255, 255, 150))
        rg.setColorAt(1, QColor(255, 255, 255, 0))
        p.setPen(Qt.NoPen)
        p.setBrush(QBrush(rg))
        p.drawEllipse(QPointF(cx, cy), 0.14, 0.14)
    p.setPen(Qt.NoPen)
    p.setBrush(WHITE)
    p.drawEllipse(QPointF(cx, cy), 0.06 if not small else 0.085, 0.06 if not small else 0.085)
    p.restore()


def _rounded(x, y, w, h, r) -> QPainterPath:
    path = QPainterPath()
    path.addRoundedRect(QRectF(x, y, w, h), r, r)
    return path


def mark_pixmap(size: int, tile: bool = True, dpr: float = 2.0) -> QPixmap:
    px = int(size * dpr)
    pm = QPixmap(px, px)
    pm.setDevicePixelRatio(dpr)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    draw_mark(p, QRectF(0, 0, size, size), tile=tile)
    p.end()
    return pm


def app_icon() -> QIcon:
    ic = QIcon()
    for sz in (16, 20, 24, 32, 40, 48, 64, 128, 256):
        ic.addPixmap(mark_pixmap(sz, dpr=1.0))
    return ic


class Logo(QWidget):
    """Знак + название для шапки. compact=True — только знак."""

    def __init__(self, size: int = 30, compact: bool = False, parent=None):
        super().__init__(parent)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(9)
        self._mark = QLabel()
        self._mark.setPixmap(mark_pixmap(size))
        lay.addWidget(self._mark)
        if not compact:
            self._name = QLabel(NAME)
            self._name.setProperty("role", "brandname")
            lay.addWidget(self._name)
        self.setToolTip(f"{NAME} — {TAGLINE_RU}")

    def refresh(self) -> None:
        self._mark.setPixmap(mark_pixmap(30))
