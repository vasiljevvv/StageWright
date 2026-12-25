"""Линейные значки для кнопок шапки (рисуются кодом, цвет берётся из темы)."""
from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPainterPath, QPen, QPixmap


def glyph(name: str, color: str, size: int = 18, dpr: float = 2.0) -> QIcon:
    px = int(size * dpr)
    pm = QPixmap(px, px)
    pm.setDevicePixelRatio(dpr)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    p.setPen(QPen(QColor(color), 1.6, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
    p.setBrush(Qt.NoBrush)
    s = float(size)
    if name == "new":  # лист с плюсом
        p.drawRoundedRect(QRectF(s * .2, s * .1, s * .6, s * .8), 2, 2)
        p.drawLine(QPointF(s * .5, s * .35), QPointF(s * .5, s * .65))
        p.drawLine(QPointF(s * .35, s * .5), QPointF(s * .65, s * .5))
    elif name == "open":  # папка
        path = QPainterPath()
        path.moveTo(s * .1, s * .3)
        path.lineTo(s * .4, s * .3)
        path.lineTo(s * .5, s * .42)
        path.lineTo(s * .9, s * .42)
        path.lineTo(s * .9, s * .8)
        path.lineTo(s * .1, s * .8)
        path.closeSubpath()
        p.drawPath(path)
    elif name == "save":  # дискета
        p.drawRoundedRect(QRectF(s * .15, s * .15, s * .7, s * .7), 2, 2)
        p.drawRect(QRectF(s * .3, s * .15, s * .35, s * .22))
        p.drawRect(QRectF(s * .3, s * .55, s * .4, s * .3))
    elif name == "theme":  # полумесяц/солнце: круг, половина залита
        p.drawEllipse(QPointF(s * .5, s * .5), s * .33, s * .33)
        path = QPainterPath()
        path.moveTo(s * .5, s * .17)
        path.arcTo(QRectF(s * .17, s * .17, s * .66, s * .66), 90, -180)
        path.closeSubpath()
        p.setBrush(QColor(color))
        p.drawPath(path)
    elif name == "info":
        p.drawEllipse(QPointF(s * .5, s * .5), s * .38, s * .38)
        p.drawLine(QPointF(s * .5, s * .46), QPointF(s * .5, s * .7))
        p.drawPoint(QPointF(s * .5, s * .3))
    elif name == "calc":  # волна → стрелка
        p.drawPolyline([QPointF(s * .12, s * .55), QPointF(s * .3, s * .3), QPointF(s * .5, s * .7), QPointF(s * .7, s * .3), QPointF(s * .88, s * .5)])
    p.end()
    return QIcon(pm)
