"""Параметрический эквалайзер для DSP: биквады RBJ (peak, low/high shelf, all-pass), типы Q и квантование под сетку DSP.

Типы Q (определения как в документации REW, Equaliser → Configurable PEQ; bandwidth — по уровню половины усиления в dB):
  rbj        BW = f0 / Q                       — «RBJ Q», Cookbook Роберта Бристоу-Джонсона; буст и срез симметричны.
  classic    BW = √g · f0 / Q,  g = 10^(G/20)  — «классический» (несимметричный): срез (g<1) уже буста при том же Q.
  symmetric  BW = √max(g, 1/g) · f0 / Q        — буст и срез с одним |G| имеют одинаковую полосу при одном Q.
Внутри везде используется RBJ-Q: Q_rbj = Q_classic/√g = Q_symmetric/√max(g,1/g). Наружу Q выдаётся в выбранном типе.
Shelf и all-pass: Q в смысле RBJ без пересчёта (у них нет зависимости от знака усиления).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

Q_TYPES = {
    "rbj": "RBJ Q (Cookbook)",
    "classic": "Classic (несимметричный)",
    "symmetric": "Symmetric Q",
}
BAND_TYPES = ("peak", "lowshelf", "highshelf", "allpass")
BAND_NAMES = {"peak": "Peak", "lowshelf": "Low shelf (LS)", "highshelf": "High shelf (HS)", "allpass": "All-pass"}


@dataclass
class Band:
    kind: str = "peak"
    freq: float = 1000.0  # Hz
    gain_db: float = 0.0
    q: float = 1.0  # в выбранном ТИПЕ Q (см. DspLimits.q_type); для shelf/all-pass — RBJ-Q

    def to_dict(self) -> dict:
        return {"kind": self.kind, "freq": float(self.freq), "gain_db": float(self.gain_db), "q": float(self.q)}


@dataclass
class DspLimits:
    """Возможности PEQ DSP. Значения по умолчанию — Awave A10D по ТЗ: целые герцы, ±15 dB шаг 0.1, Q 0.3–15 шаг 0.01."""

    fs: float = 48000.0
    bands: int = 16
    f_min: float = 20.0
    f_max: float = 20000.0
    f_step: float = 1.0
    g_min: float = -15.0
    g_max: float = 15.0
    g_step: float = 0.1
    q_min: float = 0.3
    q_max: float = 15.0
    q_step: float = 0.01
    q_type: str = "rbj"
    shelves: bool = True
    allpass: bool = False

    @staticmethod
    def from_settings(s) -> "DspLimits":
        return DspLimits(
            fs=s.fs_hz, bands=s.peq_bands, f_min=s.peq_f_min, f_max=s.peq_f_max, g_min=s.peq_gain_min, g_max=s.peq_gain_max,
            g_step=s.peq_gain_step, q_min=s.peq_q_min, q_max=s.peq_q_max, q_step=s.peq_q_step, q_type=s.peq_q_type,
            shelves=s.peq_shelves, allpass=s.use_allpass,
        )


def q_to_rbj(q: float, gain_db: float, q_type: str) -> float:
    g = 10 ** (gain_db / 20.0)
    if q_type == "classic":
        return q / np.sqrt(g)
    if q_type == "symmetric":
        return q / np.sqrt(max(g, 1.0 / g))
    return q


def q_from_rbj(q_rbj: float, gain_db: float, q_type: str) -> float:
    g = 10 ** (gain_db / 20.0)
    if q_type == "classic":
        return q_rbj * np.sqrt(g)
    if q_type == "symmetric":
        return q_rbj * np.sqrt(max(g, 1.0 / g))
    return q_rbj


def biquad_coeffs(kind: str, f0: float, gain_db: float, q_rbj: float, fs: float):
    """Коэффициенты (b0,b1,b2,a1,a2), нормированные на a0, по Audio EQ Cookbook (RBJ)."""
    w0 = 2 * np.pi * f0 / fs
    c, sn = np.cos(w0), np.sin(w0)
    al = sn / (2.0 * q_rbj)
    A = 10 ** (gain_db / 40.0)
    if kind == "peak":
        b = [1 + al * A, -2 * c, 1 - al * A]
        a = [1 + al / A, -2 * c, 1 - al / A]
    elif kind == "lowshelf":
        sa = 2 * np.sqrt(A) * al
        b = [A * ((A + 1) - (A - 1) * c + sa), 2 * A * ((A - 1) - (A + 1) * c), A * ((A + 1) - (A - 1) * c - sa)]
        a = [(A + 1) + (A - 1) * c + sa, -2 * ((A - 1) + (A + 1) * c), (A + 1) + (A - 1) * c - sa]
    elif kind == "highshelf":
        sa = 2 * np.sqrt(A) * al
        b = [A * ((A + 1) + (A - 1) * c + sa), -2 * A * ((A - 1) + (A + 1) * c), A * ((A + 1) + (A - 1) * c - sa)]
        a = [(A + 1) - (A - 1) * c + sa, 2 * ((A - 1) - (A + 1) * c), (A + 1) - (A - 1) * c - sa]
    elif kind == "allpass":
        b = [1 - al, -2 * c, 1 + al]
        a = [1 + al, -2 * c, 1 - al]
    else:
        raise ValueError(kind)
    a0 = a[0]
    return b[0] / a0, b[1] / a0, b[2] / a0, a[1] / a0, a[2] / a0


def band_response(band: Band, f, fs: float, q_type: str = "rbj"):
    """Комплексная характеристика одной секции на частотах f."""
    f = np.asarray(f, float)
    q_rbj = q_to_rbj(band.q, band.gain_db, q_type) if band.kind == "peak" else band.q
    b0, b1, b2, a1, a2 = biquad_coeffs(band.kind, band.freq, band.gain_db if band.kind != "allpass" else 0.0, q_rbj, fs)
    z1 = np.exp(-1j * 2 * np.pi * f / fs)
    z2 = z1 * z1
    return (b0 + b1 * z1 + b2 * z2) / (1.0 + a1 * z1 + a2 * z2)


def chain_response(bands, f, fs: float, q_type: str = "rbj"):
    h = np.ones(len(np.asarray(f)), dtype=complex)
    for b in bands:
        h = h * band_response(b, f, fs, q_type)
    return h


def quantize_band(b: Band, lim: DspLimits) -> Band:
    """Округляет параметры секции до сетки DSP и ограничивает диапазонами."""
    f = float(np.clip(round(b.freq / lim.f_step) * lim.f_step, lim.f_min, lim.f_max))
    q = float(np.clip(round(b.q / lim.q_step) * lim.q_step, lim.q_min, lim.q_max))
    g = b.gain_db
    if b.kind != "allpass":
        g = float(np.clip(round(g / lim.g_step) * lim.g_step, lim.g_min, lim.g_max))
    else:
        g = 0.0
    return Band(b.kind, f, round(g, 4), round(q, 4))


def to_output_q(rbj_band: Band, lim: DspLimits) -> Band:
    """Секция с RBJ-Q → секция с Q в выбранном типе (без квантования)."""
    if rbj_band.kind != "peak":
        return Band(rbj_band.kind, rbj_band.freq, rbj_band.gain_db, rbj_band.q)
    return Band("peak", rbj_band.freq, rbj_band.gain_db, q_from_rbj(rbj_band.q, rbj_band.gain_db, lim.q_type))


@dataclass
class EqDesign:
    bands: list = field(default_factory=list)  # Band в типе Q DSP (уже квантованные)
    fs: float = 48000.0
    q_type: str = "rbj"

    def response(self, f):
        return chain_response(self.bands, f, self.fs, self.q_type)
