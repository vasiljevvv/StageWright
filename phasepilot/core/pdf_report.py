"""PDF-отчёт о настройке (для клиента и архива): вердикт, таблица значений DSP, графики суммы и EQ, PEQ по каналам, достоверность.

Рисуется средствами reportlab (без matplotlib); шрифт DejaVu Sans лежит в assets/fonts (кириллица). Параметры DSP — на английском.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Flowable, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

INK, MUTED, ACCENT, OK, WARN, ERR = (colors.HexColor(x) for x in ("#1b2230", "#667085", "#2f6df6", "#1f9d61", "#c98a00", "#d64545"))


def _font_dir() -> Path:
    here = Path(__file__).resolve().parent.parent.parent / "assets" / "fonts"
    if here.exists():
        return here
    base = Path(getattr(sys, "_MEIPASS", ""))
    return base / "assets" / "fonts"


def _register():
    d = _font_dir()
    if "DejaVu" not in pdfmetrics.getRegisteredFontNames():
        pdfmetrics.registerFont(TTFont("DejaVu", str(d / "DejaVuSans.ttf")))
        pdfmetrics.registerFont(TTFont("DejaVu-Bold", str(d / "DejaVuSans-Bold.ttf")))
        pdfmetrics.registerFontFamily("DejaVu", normal="DejaVu", bold="DejaVu-Bold")


class Chart(Flowable):
    """Простой линейный график на логарифмической оси частоты."""

    def __init__(self, fd, series, title, width, height=62 * mm, ylim=(-12, 12)):
        super().__init__()
        self.fd, self.series, self.title, self.width, self.height, self.ylim = fd, series, title, width, height, ylim

    def wrap(self, aw, ah):
        return self.width, self.height

    def draw(self):
        import math
        c = self.canv
        w, h = self.width, self.height
        l, b, r, t = 30, 18, 6, 14
        pw, ph = w - l - r, h - b - t
        lo, hi = self.ylim
        x0, x1 = math.log10(20), math.log10(20000)
        X = lambda f: l + (math.log10(max(f, 20)) - x0) / (x1 - x0) * pw  # noqa: E731
        Y = lambda v: b + (min(max(v, lo), hi) - lo) / (hi - lo) * ph  # noqa: E731
        c.setFont("DejaVu-Bold", 8)
        c.setFillColor(INK)
        c.drawString(l, h - 9, self.title)
        tw = pdfmetrics.stringWidth(self.title, "DejaVu-Bold", 8)
        c.setFont("DejaVu", 6.5)
        c.setStrokeColor(colors.HexColor("#e3e7ee"))
        step = 3 if hi - lo <= 30 else 10
        v = math.ceil(lo / step) * step
        while v <= hi:
            c.line(l, Y(v), l + pw, Y(v))
            c.setFillColor(MUTED)
            c.drawRightString(l - 3, Y(v) - 2, f"{v:g}")
            v += step
        for f in (20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000):
            c.line(X(f), b, X(f), b + ph)
            c.setFillColor(MUTED)
            c.drawCentredString(X(f), b - 9, f"{f / 1000:g}k" if f >= 1000 else f"{f}")
        for label, ys, col, wd in self.series:
            c.setStrokeColor(col)
            c.setLineWidth(wd)
            p = c.beginPath()
            first = True
            for f, y in zip(self.fd, ys):
                if y is None:
                    continue
                (p.moveTo if first else p.lineTo)(X(f), Y(y))
                first = False
            c.drawPath(p, stroke=1, fill=0)
        c.setLineWidth(1)
        x = l + tw + 16
        for label, ys, col, wd in self.series:
            c.setFillColor(col)
            c.rect(x, h - 8, 8, 3, stroke=0, fill=1)
            c.setFillColor(INK)
            c.drawString(x + 11, h - 9, label)
            x += 14 + pdfmetrics.stringWidth(label, "DejaVu", 6.5) + 8


def build_pdf(result: dict, project_name: str, path: str, version: str = "") -> str:
    _register()
    st = lambda n, **k: ParagraphStyle(n, fontName=k.pop("fontName", "DejaVu"), **k)  # noqa: E731
    h1 = st("h1", fontSize=20, leading=24, textColor=INK, fontName="DejaVu-Bold", spaceAfter=2)
    h2 = st("h2", fontSize=12.5, leading=16, textColor=INK, fontName="DejaVu-Bold", spaceBefore=10, spaceAfter=4)
    body = st("b", fontSize=8.6, leading=12, textColor=INK)
    muted = st("m", fontSize=7.8, leading=11, textColor=MUTED)
    cell = st("c", fontSize=7.8, leading=10, textColor=INK)
    doc = SimpleDocTemplate(path, pagesize=A4, leftMargin=16 * mm, rightMargin=16 * mm, topMargin=14 * mm, bottomMargin=14 * mm,
                            title=f"Stagewright — {project_name}", author="Stagewright")
    W = A4[0] - 32 * mm
    t = result["tune"]
    tol = t["settings"]["tol_db"]
    sums = t["sum"]
    mx = max((v["max_db"] for v in sums.values()), default=0.0)
    head = min((c["clip"]["headroom_db"] for c in t["channels"]), default=1.0)
    zones = [(c["name"], z) for c in t["channels"] for z in c.get("xo_zone", [])]
    story = [Paragraph("Отчёт о настройке", h1), Paragraph(f"{project_name} · Stagewright {version}", muted), Spacer(1, 6)]
    problems = []
    if mx > 2 * tol:
        problems.append(f"сумма отклоняется от цели до {mx:.1f} dB")
    if head < 0:
        problems.append("нет запаса до клипа")
    notes = []
    if mx > tol:
        notes.append(f"сумма отклоняется от цели до {mx:.1f} dB (допуск ±{tol:g})")
    bad = [c["name"] for c in t["channels"] if not c.get("eq", {}).get("within_tol", True)]
    if bad:
        notes.append(f"каналов вне допуска EQ: {len(bad)}")
    verdict, col = (("Результат вызывает сомнения: " + "; ".join(problems), ERR) if problems else
                    (("Результат пригоден, есть замечания: " + "; ".join(notes), WARN) if notes else
                     ("Результат подтверждён внутренними проверками: допуск EQ выдержан, запас до клипа есть.", OK)))
    vt = Table([[Paragraph(f"<font color='white'><b>{verdict}</b></font>", body)]], colWidths=[W])
    vt.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), col), ("LEFTPADDING", (0, 0), (-1, -1), 8), ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
    story += [vt, Spacer(1, 4)]
    story.append(Paragraph(f"Сумма каналов против целевой кривой: максимум {mx:.2f} dB (допуск ±{tol:g}). "
                           f"Минимальный запас до клипа: {head:+.1f} dB. Расчёт по замерам одной точки (место водителя); "
                           "значения подтверждены только внутренними проверками — после ввода в DSP снимите контрольные замеры.", body))
    # таблица DSP
    story.append(Paragraph("Значения для ввода в DSP", h2))
    short = {"linkwitz_riley": "LR", "butterworth": "BW", "bessel": "BS"}
    xo = lambda sp: (f"{short.get(sp['kind'], sp['kind'])} {sp['freq']:.0f} Hz / {sp['slope']}" if sp else "—")  # noqa: E731
    tune = {c["name"]: c for c in t["channels"]}
    rows = [["Channel", "Delay, ms", "Polarity", "Phase rot.", "Gain, dB", "HPF", "LPF", "PEQ"]]
    for c in result["channels"]:
        tc = tune.get(c["name"], {})
        rows.append([Paragraph(c["name"], cell), f"{c['delay_ms']:.2f}", f"{c['pol_deg']}°", f"{c['rot_deg']:.0f}°", f"{c['gain_db']:+.1f}",
                     Paragraph(xo(tc.get("hp")), cell), Paragraph(xo(tc.get("lp")), cell), str(len(tc.get("bands", [])))])
    tb = Table(rows, colWidths=[W * x for x in (.2, .09, .09, .1, .09, .17, .17, .09)], repeatRows=1)
    tb.setStyle(TableStyle([("FONT", (0, 0), (-1, -1), "DejaVu", 7.8), ("FONT", (0, 0), (-1, 0), "DejaVu-Bold", 7.8),
                            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eef2fb")), ("LINEBELOW", (0, 0), (-1, -1), 0.3, colors.HexColor("#dde2ea")),
                            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]))
    story.append(tb)
    # графики суммы
    fd = t["fd"]
    story.append(Paragraph("Сумма фронтальных каналов и цель", h2))
    for side, sc in t["sum_curves"].items():
        story.append(Chart(fd, [("сумма", sc["sum"], ACCENT, 1.2), ("цель", sc["target"], colors.HexColor("#999999"), 0.9)],
                           f"Сторона {side}: сумма и целевая кривая, dB", W, ylim=(-18, 12)))
        story.append(Chart(fd, [("отклонение от цели", sc["dev"], ERR, 1.0)], f"Сторона {side}: отклонение суммы от цели, dB (допуск ±{tol:g})", W, 42 * mm, ylim=(-6, 6)))
        story.append(Spacer(1, 4))
    # зоны кроссоверов
    story.append(Paragraph("Спад кроссоверов (зона ±1 октава от среза)", h2))
    if zones:
        rows = [["Channel", "Фильтр", "Частота", "Макс. отклонение", "rms"]]
        for nm, z in zones:
            rows.append([Paragraph(nm, cell), z["kind"], f"{z['freq']:.0f} Hz", f"{z['max_db']:.1f} dB", f"{z['rms_db']:.1f} dB"])
        zt = Table(rows, colWidths=[W * x for x in (.34, .12, .16, .22, .16)], repeatRows=1)
        zt.setStyle(TableStyle([("FONT", (0, 0), (-1, -1), "DejaVu", 7.8), ("FONT", (0, 0), (-1, 0), "DejaVu-Bold", 7.8),
                                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eef2fb")), ("LINEBELOW", (0, 0), (-1, -1), 0.3, colors.HexColor("#dde2ea"))]))
        story.append(zt)
    else:
        story.append(Paragraph("Желаемых акустических срезов не задано.", muted))
    # когерентность
    pairs = result.get("pairs", [])
    if pairs:
        story.append(Paragraph("Согласование кроссоверов", h2))
        for p in pairs:
            story.append(Paragraph(f"{p['a']} + {p['b']} @ {p['fc']:.0f} Hz: когерентность {p['mean_before']:.2f} → {p['mean_after']:.2f}, "
                                   f"провал суммы {p['dip_before_db']:+.1f} → {p['dip_after_db']:+.1f} dB", body))
    warns = result.get("warnings", [])
    if warns:
        story.append(Paragraph("Замечания к данным", h2))
        for w in warns:
            story.append(Paragraph("• " + w, body))
    # PEQ
    story.append(PageBreak())
    story.append(Paragraph("Секции PEQ по каналам (RBJ Q, 31 band max)", h2))
    for c in t["channels"]:
        if not c.get("bands"):
            continue
        story.append(Paragraph(f"<b>{c['name']}</b> — секций: {len(c['bands'])}", body))
        rows = [["#", "Type", "Freq, Hz", "Gain, dB", "Q"]] + [[str(i + 1), b["kind"], f"{b['freq']:.0f}", f"{b['gain_db']:+.1f}", f"{b['q']:.2f}"] for i, b in enumerate(c["bands"])]
        bt = Table(rows, colWidths=[W * x for x in (.08, .2, .2, .2, .2)], repeatRows=1, hAlign="LEFT")
        bt.setStyle(TableStyle([("FONT", (0, 0), (-1, -1), "DejaVu", 7), ("FONT", (0, 0), (-1, 0), "DejaVu-Bold", 7),
                                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eef2fb")), ("LINEBELOW", (0, 0), (-1, -1), 0.25, colors.HexColor("#e3e7ee")),
                                ("TOPPADDING", (0, 0), (-1, -1), 1.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5)]))
        story += [bt, Spacer(1, 6)]
    doc.build(story)
    return path
