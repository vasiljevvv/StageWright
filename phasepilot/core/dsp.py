"""Модели элементов DSP: задержка, полярность, phase rotation; аналоговые фильтры (для демо/тестов)."""
from __future__ import annotations

import numpy as np

# Параметры phase rotation Awave A10D, подобранные по замерам (см. README)
A10D_F0 = 20424.0  # Hz, частота all-pass при угле 0°
A10D_T = 38.11  # градусов угла на октаву смещения f0
A10D_Q = 1.015


def delay_phase(f, tau_s: float):
    return -2.0 * np.pi * f * tau_s


def polarity_phase(pol: int) -> float:
    return np.pi if pol else 0.0


def rotation_phase(f, angle_deg: float, anchor_hz: float, mode: str = "allpass", params=None):
    """Развёрнутая фаза (≤ 0) блока phase rotation.

    allpass  : all-pass 1-го порядка, фаза на anchor_hz равна −angle.
    constant : одинаковый сдвиг на всех частотах.
    """
    a = float(angle_deg)
    if mode == "a10d":
        # По замерам Awave A10D (мидбас, 0–360° с шагом 36°): all-pass 2-го порядка,
        # частота f0 падает на октаву каждые ~38° угла; Q ≈ 1. 360° эквивалентно 0°.
        a = a % 360.0
        if a == 0.0:
            return np.zeros_like(f, dtype=float)
        F0, T, Q = (A10D_F0, A10D_T, A10D_Q) if params is None else params
        f0 = F0 * 2.0 ** (-a / T)
        x = np.asarray(f, dtype=float) / f0
        return -2.0 * np.arctan2(x / Q, 1.0 - x * x)
    if a <= 0.0:
        return np.zeros_like(f, dtype=float)
    if mode == "constant":
        return np.full_like(f, -np.deg2rad(a), dtype=float)
    if a >= 179.999:
        return np.full_like(f, -np.pi, dtype=float)
    f0 = anchor_hz / np.tan(np.deg2rad(a) / 2.0)
    return -2.0 * np.arctan(f / f0)


def state_phase(f, tau_s, pol, rot_deg, anchor_hz, mode, params=None):
    return delay_phase(f, tau_s) + polarity_phase(pol) + rotation_phase(f, rot_deg, anchor_hz, mode, params)


def group_delay(f, phi):
    """Групповая задержка (с) по развёрнутой фазе."""
    return -np.gradient(phi, 2.0 * np.pi * f)


def _butter_lp(n: int, x):
    """Аналоговый ФНЧ Баттерворта порядка n, s = j·x (x = f/fc), единичное усиление на нуле."""
    k = np.arange(n)
    poles = np.exp(1j * np.pi * (2 * k + n + 1) / (2 * n))  # в левой полуплоскости
    s = 1j * np.asarray(x, dtype=float)
    h = np.ones_like(s, dtype=complex)
    for p in poles:
        h = h * (-p) / (s - p)
    return h


def _bessel_theta(n: int, s):
    """Обратный полином Бесселя θ_n(s) (рекуррентно)."""
    t0, t1 = np.ones_like(s), s + 1.0
    if n == 0:
        return t0
    for m in range(2, n + 1):
        t0, t1 = t1, (2 * m - 1) * t1 + s * s * t0
    return t1


_BESSEL_WC: dict = {}


def _bessel_lp(n: int, x):
    """ФНЧ Бесселя, нормированный по уровню −3 dB на x = 1 (как norm='mag' в scipy)."""
    if n not in _BESSEL_WC:
        lo, hi = 0.1, 20.0
        theta0 = _bessel_theta(n, np.array([0j]))[0].real
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            g = abs(theta0 / _bessel_theta(n, np.array([1j * mid]))[0])
            lo, hi = (mid, hi) if g > 1 / np.sqrt(2) else (lo, mid)
        _BESSEL_WC[n] = 0.5 * (lo + hi)
    wc = _BESSEL_WC[n]
    s = 1j * np.asarray(x, dtype=float) * wc
    return _bessel_theta(n, np.zeros(1, dtype=complex))[0] / _bessel_theta(n, s)


def filter_response(f, kind: str, slope_db: float, fc: float, highpass: bool):
    """Комплексная АЧХ аналогового фильтра (для генерации демо-данных); только numpy."""
    f = np.asarray(f, dtype=float)
    if kind == "none":
        return np.ones_like(f, dtype=complex)
    n = max(1, int(round(slope_db / 6.0)))
    x = f / fc
    if highpass:  # ФВЧ из ФНЧ подстановкой s → 1/s
        x = -1.0 / np.maximum(x, 1e-12)
        x = np.where(f > 0, x, 0.0)
    if kind == "butterworth":
        h = _butter_lp(n, x)
    elif kind == "linkwitz_riley":
        m = max(1, n // 2)
        h = _butter_lp(m, x)
        h = h * h
    elif kind == "bessel":
        h = _bessel_lp(n, x)
    else:
        raise ValueError(kind)
    return h


def min_phase(f, mag, fmax: float = 24000.0, df: float = 1.0, slope_clip_db: float = 24.0):
    """Минимально-фазовая фаза (рад, непрерывная) для АЧХ mag(f) (линейная амплитуда) на сетке f.

    Гомоморфный метод (кепстр). За пределами сетки АЧХ продолжается наклоном крайней октавы
    (не круче slope_clip_db dB/oct), чтобы края не искажали результат в рабочей полосе.
    """
    f = np.asarray(f, float)
    lin = np.arange(0.0, fmax + df / 2, df)
    lm = np.log(np.maximum(np.asarray(mag, float), 1e-12))
    clip = slope_clip_db * np.log(10.0) / 20.0  # неперов на октаву
    i_hi = int(np.searchsorted(f, 2 * f[0]))
    s_lo = float(np.clip((lm[min(i_hi, len(lm) - 1)] - lm[0]), 0.0, clip))
    i_lo = int(np.searchsorted(f, f[-1] / 2))
    s_hi = float(np.clip((lm[-1] - lm[max(i_lo, 0)]), -clip, 0.0))
    out = np.interp(lin, f, lm)
    lo, hi = lin < f[0], lin > f[-1]
    out[lo] = np.maximum(lm[0] + s_lo * np.log2(np.maximum(lin[lo], 0.25) / f[0]), lm[0] - 7.0)
    out[hi] = np.maximum(lm[-1] + s_hi * np.log2(lin[hi] / f[-1]), lm[-1] - 7.0)
    c = np.fft.irfft(out)
    n = len(c)
    fold = np.zeros(n)
    fold[0] = c[0]
    fold[1 : n // 2] = 2.0 * c[1 : n // 2]
    fold[n // 2] = c[n // 2]
    ph_lin = np.fft.rfft(fold).imag
    return np.interp(f, lin, ph_lin)
