"""Метрики сцены по суммам левой и правой сторон: ITD, ILD, когерентность L/R, уровни пар.

Все величины считаются по комплексным откликам на общей лог-сетке; интегрирование по частоте
идёт с весом df ~ f, чтобы низкие частоты не перевешивали из-за густой сетки.
"""
from __future__ import annotations

import numpy as np

SCENE_BANDS = ((80, 200), (200, 500), (500, 1000), (1000, 2000), (2000, 5000))
ITD_BAND = (200.0, 1600.0)
ITD_MAX_S = 1.5e-3


def _w(f):
    return np.gradient(f)


def itd(f, L, R, band=ITD_BAND, tmax=ITD_MAX_S, step=2e-6) -> float:
    """Задержка R относительно L (с): положительная, если правый приходит позже.

    Максимум модуля нормированного взаимного спектра по задержке, параболическое уточнение.
    """
    m = (f >= band[0]) & (f <= band[1])
    if m.sum() < 10:
        return 0.0
    ff = f[m]
    x = R[m] * np.conj(L[m])
    wt = _w(ff)  # вес df; амплитуда нормирована на sqrt(|L||R|) ниже
    x = x / np.maximum(np.abs(x), 1e-12) * np.sqrt(np.abs(L[m]) * np.abs(R[m]))
    taus = np.arange(-tmax, tmax + step / 2, step)
    acc = np.empty(len(taus))
    for i in range(0, len(taus), 400):
        t = taus[i : i + 400]
        acc[i : i + 400] = np.abs(np.exp(2j * np.pi * np.outer(t, ff)) @ (x * wt))
    i = int(np.argmax(acc))
    if 0 < i < len(acc) - 1:
        a, b, c = acc[i - 1], acc[i], acc[i + 1]
        den = a - 2 * b + c
        if den != 0:
            return float(taus[i] + 0.5 * (a - c) / den * step)
    return float(taus[i])


def band_stats(f, L, R, lo, hi):
    """(ILD dB = R − L, когерентность 0…1) в полосе."""
    m = (f >= lo) & (f <= hi)
    if m.sum() < 3:
        return 0.0, 0.0
    w = _w(f)[m]
    pl, pr = np.sum(w * np.abs(L[m]) ** 2), np.sum(w * np.abs(R[m]) ** 2)
    ild = 10 * np.log10(max(pr, 1e-30) / max(pl, 1e-30))
    cross = np.abs(np.sum(w * R[m] * np.conj(L[m])))
    coh = cross / max(np.sqrt(pl * pr), 1e-30)
    return float(ild), float(min(coh, 1.0))


def scene_metrics(f, L_before, R_before, L_after, R_after) -> dict:
    bands = []
    for lo, hi in SCENE_BANDS:
        ib, cb = band_stats(f, L_before, R_before, lo, hi)
        ia, ca = band_stats(f, L_after, R_after, lo, hi)
        bands.append({"lo": lo, "hi": hi, "ild_before": ib, "ild_after": ia, "coh_before": cb, "coh_after": ca})
    return {
        "itd_before_ms": itd(f, L_before, R_before) * 1e3,
        "itd_after_ms": itd(f, L_after, R_after) * 1e3,
        "bands": bands,
    }


def level_diffs(f, resp, mirror, chs) -> list:
    """Разница уровней правого и левого одноимённых излучателей в их рабочей полосе.

    Это только рекомендация: gain в DSP оптимизатор не меняет.
    """
    out = []
    for kl, kr in mirror:
        lo_l, hi_l = chs[kl].passband(80.0, 5000.0)
        lo_r, hi_r = chs[kr].passband(80.0, 5000.0)
        lo, hi = max(lo_l, lo_r), min(hi_l, hi_r)
        if hi <= lo * 1.2:
            continue
        d, _ = band_stats(f, resp[chs[kl].name], resp[chs[kr].name], lo, hi)
        out.append({"driver": chs[kl].driver, "left": chs[kl].name, "right": chs[kr].name,
                    "lo": float(lo), "hi": float(hi), "diff_db": d})
    return out
