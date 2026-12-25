"""Значки излучателей (рисуются кодом, без файлов): цветная плитка и контурный рисунок диффузора/купола/короба."""
from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPainterPath, QPen, QPixmap

from . import theme

DRIVER_KEY = {
    "tweeter": "drv_tweeter", "midrange": "drv_midrange", "midbass": "drv_midbass", "woofer": "drv_woofer",
    "fullrange": "drv_fullrange", "subwoofer": "drv_sub", "rear_fill": "drv_rear",
}


def driver_color(driver: str) -> QColor:
    return QColor(theme.colors()[DRIVER_KEY.get(driver, "drv_fullrange")])


def _glyph(p: QPainter, driver: str, r: QRectF, col: QColor) -> None:
    """Рисунок внутри плитки: линия цвета col."""
    cx, cy = r.center().x(), r.center().y()
    s = min(r.width(), r.height())
    pen = QPen(col, max(1.4, s * 0.075), Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
    p.setPen(pen)
    p.setBrush(Qt.NoBrush)
    if driver == "tweeter":  # купол с кольцом подвеса
        p.drawEllipse(QPointF(cx, cy), s * 0.40, s * 0.40)
        p.setBrush(col)
        p.drawEllipse(QPointF(cx, cy), s * 0.17, s * 0.17)
    elif driver in ("midrange", "midbass", "fullrange"):
        p.drawEllipse(QPointF(cx, cy), s * 0.42, s * 0.42)
        p.drawEllipse(QPointF(cx, cy), s * 0.27, s * 0.27)
        p.setBrush(col)
        p.drawEllipse(QPointF(cx, cy), s * 0.09, s * 0.09)
    elif driver == "woofer":
        p.drawEllipse(QPointF(cx, cy), s * 0.44, s * 0.44)
        p.drawEllipse(QPointF(cx, cy), s * 0.31, s * 0.31)
        p.drawEllipse(QPointF(cx, cy), s * 0.17, s * 0.17)
        p.setBrush(col)
        p.drawEllipse(QPointF(cx, cy), s * 0.06, s * 0.06)
    elif driver == "subwoofer":  # короб с большим драйвером
        p.drawRoundedRect(QRectF(cx - s * 0.42, cy - s * 0.38, s * 0.84, s * 0.76), s * 0.1, s * 0.1)
        p.drawEllipse(QPointF(cx, cy), s * 0.24, s * 0.24)
        p.setBrush(col)
        p.drawEllipse(QPointF(cx, cy), s * 0.08, s * 0.08)
    elif driver == "rear_fill":  # динамик с дугами, смотрящий назад
        path = QPainterPath()
        path.moveTo(cx - s * 0.38, cy - s * 0.12)
        path.lineTo(cx - s * 0.20, cy - s * 0.12)
        path.lineTo(cx, cy - s * 0.30)
        path.lineTo(cx, cy + s * 0.30)
        path.lineTo(cx - s * 0.20, cy + s * 0.12)
        path.lineTo(cx - s * 0.38, cy + s * 0.12)
        path.closeSubpath()
        p.drawPath(path)
        for k, rad in enumerate((0.16, 0.30)):
            p.drawArc(QRectF(cx + s * 0.05 - s * rad, cy - s * rad, 2 * s * rad, 2 * s * rad), -50 * 16, 100 * 16)
    else:
        p.drawEllipse(QPointF(cx, cy), s * 0.4, s * 0.4)


def driver_pixmap(driver: str, size: int = 28, dim: bool = False, dpr: float = 2.0) -> QPixmap:
    px = int(size * dpr)
    pm = QPixmap(px, px)
    pm.setDevicePixelRatio(dpr)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    col = driver_color(driver)
    if dim:
        col.setAlpha(110)
    bg = QColor(col)
    bg.setAlpha(46 if not dim else 24)
    p.setPen(QPen(col, 1.2))
    p.setBrush(bg)
    p.drawRoundedRect(QRectF(0.6, 0.6, size - 1.2, size - 1.2), size * 0.26, size * 0.26)
    _glyph(p, driver, QRectF(size * 0.16, size * 0.16, size * 0.68, size * 0.68), col)
    p.end()
    return pm


def driver_icon(driver: str, size: int = 28, dim: bool = False) -> QIcon:
    return QIcon(driver_pixmap(driver, size, dim))
