"""Оценка времени прихода сигнала по избыточной фазе (excess phase) — без систематических ошибок от полосы и фильтров.

Идея: измеренная фаза = минимально-фазовая часть (однозначно определяется АЧХ) + чистая задержка + константа (полярность).
Минимально-фазовая фаза считается интегралом Боде по наклону АЧХ на логарифмической оси
(φ(ω₀) = (1/π)∫ s(u)·ln coth(|u|/2) du, u = ln(ω/ω₀), s = d ln|H| / d ln ω), что:
  • не требует равномерной сетки и не «заворачивает» хвосты (в отличие от кепстра на 1 Hz-сетке);
  • позволяет ограничить влияние участков АЧХ, лежащих у шумовой полки (клип снизу `floor_db`);
  • допускает явное продолжение АЧХ за границы замера.
Время прихода — взвешенная (по мощности сигнала) МНК-оценка наклона избыточной фазы по рабочей полосе.
"""
from __future__ import annotations

import numpy as np

_KERNEL_CACHE: dict = {}


def _kernel_cells(n: int, h: float):
    """Матрица K[i, j] = ∫_{ячейка j} ln coth(|u_i − t|/2) dt  /  π  — интеграл ядра по ячейке сетки."""
    key = (n, round(h, 9))
    if key in _KERNEL_CACHE:
        return _KERNEL_CACHE[key]
    sub = 32
    hs = h / sub
    # первообразная ядра на мелкой сетке (центральные точки ячеек, особенность в 0 интегрируема)
    umax = (n + 1) * h
    m = int(np.ceil(umax / hs)) + 2
    t = (np.arange(m) + 0.5) * hs
    kern = np.log(1.0 / np.tanh(np.maximum(t, 1e-12) / 2.0))
    cum = np.concatenate([[0.0], np.cumsum(kern) * hs])  # G(k·hs)

    def G(x):  # интеграл ядра от 0 до |x|, нечётно продолжённый
        ax = np.abs(x) / hs
        i = np.minimum(ax.astype(int), m - 1)
        fr = ax - i
        return np.sign(x) * (cum[i] + fr * (cum[np.minimum(i + 1, m)] - cum[i]))

    idx = np.arange(n)
    # ячейка j покрывает [ (j-0.5)h, (j+0.5)h ] относительно узла j; интеграл по u = t − u_i
    lo = (idx[None, :] - idx[:, None] - 0.5) * h
    hi = (idx[None, :] - idx[:, None] + 0.5) * h
    K = (G(hi) - G(lo)) / np.pi
    _KERNEL_CACHE[key] = K
    return K


def _edge_slopes(f, lm, span_oct: float = 0.5, max_db: float = 110.0):
    """Наклоны АЧХ на краях (dB/oct, + — растёт с частотой) по МНК на последней половине октавы. Нужны для
    продолжения АЧХ за границы замера: падающий к краю участок продолжаем с тем же наклоном, растущий к краю
    (сигнал уходит за границу — продолжение неизвестно) продолжаем постоянным уровнем."""
    out = []
    for sl in (slice(0, None), slice(None, None)):
        pass
    x = np.log2(f)
    res = []
    for lo_side in (True, False):
        m = (x <= x[0] + span_oct) if lo_side else (x >= x[-1] - span_oct)
        if m.sum() < 4:
            res.append(0.0)
            continue
        a = np.polyfit(x[m], 20 * np.log10(np.exp(lm[m])), 1)[0]
        res.append(float(np.clip(a, -max_db, max_db)))
    return res[0], res[1]


def min_phase_bode(f, mag, floor_db: float = 90.0, ext_slope_db=None, ext_oct: float = 10.0):
    """Минимально-фазовая фаза (рад) для АЧХ mag(f) (линейная) на ЛОГ-сетке f (равномерной по ln f).

    АЧХ ограничивается снизу уровнем peak·10^(−floor_db/20). За границами сетки продолжается
    с наклоном ±ext_slope_db dB/oct (в сторону падения) на ext_oct октав, затем постоянно.
    """
    f = np.asarray(f, float)
    lm = np.log(np.maximum(np.asarray(mag, float), 1e-30))
    lm = np.maximum(lm, lm.max() - floor_db * np.log(10) / 20.0)
    n0 = len(f)
    h = float(np.log(f[-1] / f[0]) / (n0 - 1))
    ne = int(round(ext_oct * np.log(2.0) / h))
    k = np.arange(1, ne + 1)
    if ext_slope_db is None:  # автоматически по краям
        s_lo, s_hi = _edge_slopes(f, lm)
        s_lo = s_lo if s_lo > 0 else 0.0  # к НЧ-краю АЧХ падает, если растёт с частотой (наклон > 0)
        s_hi = s_hi if s_hi < 0 else 0.0
    else:
        s_lo, s_hi = ext_slope_db, -ext_slope_db
    c = np.log(10) / 20.0  # dB → неперы; наклон на октаву → на ln f: делим на ln2
    lo_ext = lm[0] - (s_lo * c) * (k * h / np.log(2.0))
    hi_ext = lm[-1] + (s_hi * c) * (k * h / np.log(2.0))
    lm_e = np.concatenate([np.maximum(lo_ext[::-1], lm.max() - floor_db * np.log(10) / 20.0), lm,
                           np.maximum(hi_ext, lm.max() - floor_db * np.log(10) / 20.0)])
    n = len(lm_e)
    s = np.gradient(lm_e, h)  # наклон по ln f в узлах
    # φ_i = Σ_j s_j · K_ij · h   (s в ячейке считаем постоянной = значению в узле)
    K = _kernel_cells(n, h)
    phi = K @ s
    return phi[ne : ne + n0]


def filter_chain(f, ch):
    """(ln|F|, непрерывная фаза F) электрических фильтров канала (hp/lp) на сетке f; (None, None) если фильтров нет."""
    from .dsp import filter_response

    lm = np.zeros(len(f))
    ph = np.zeros(len(f))
    any_ = False
    for spec, hp in ((ch.hp, True), (ch.lp, False)):
        if not spec.active:
            continue
        h = filter_response(f, spec.kind, spec.slope, spec.freq, hp)
        a = np.angle(h)
        a = np.unwrap(a[::-1])[::-1] if hp else np.unwrap(a)
        lm += np.log(np.maximum(np.abs(h), 1e-300))
        ph += a
        any_ = True
    return (lm, ph) if any_ else (None, None)


def _reliable(lm, valid, d_db):
    """Непрерывная область вокруг пика, где уровень не ниже peak − d_db (и есть данные)."""
    thr = lm[valid].max() - d_db * np.log(10) / 20.0
    ip = int(np.argmax(np.where(valid, lm, -np.inf)))
    a = ip
    while a > 0 and lm[a - 1] >= thr:
        a -= 1
    b = ip
    while b < len(lm) - 1 and lm[b + 1] >= thr:
        b += 1
    return a, b


def _regularize(f, lm, a, b, span_oct: float = 1.0):
    """Заменяет участки вне надёжной области [a, b] продолжением тренда (наклон по ближайшей октаве внутри области).

    Клип по уровню искажает минимально-фазовую фазу в полосе пропускания (особенно у крутых фильтров);
    продолжение наклона даёт точную минимальную фазу для степенных асимптот. Растущий к краю участок
    не экстраполируем «вверх» — продолжаем постоянным уровнем.
    """
    lm = lm.copy()
    x = np.log2(f)
    for edge, j, direction in ((a, a, -1), (b, b, 1)):
        if (direction < 0 and j <= 0) or (direction > 0 and j >= len(f) - 1):
            continue
        idx = np.arange(a, b + 1)
        m = np.abs(x[idx] - x[j]) <= span_oct
        if m.sum() < 5:
            m = np.abs(x[idx] - x[j]) <= 2 * span_oct
        slope = 0.0
        if m.sum() >= 5:
            slope = float(np.polyfit(x[idx][m], lm[idx][m], 1)[0])  # непер/окт
        if (direction > 0 and slope > 0) or (direction < 0 and slope < 0):
            slope = 0.0
        out = np.arange(j + 1, len(f)) if direction > 0 else np.arange(0, j)
        lm[out] = lm[j] + slope * (x[out] - x[j])
    return lm


def estimate_arrival(f, mag, phi, valid=None, filt=None, sigma=None, snr_floor_db: float = 90.0, band_db: float = 30.0,
                     power: float = 2.0, smooth_oct: float = 0.0, sig_rel: float = 0.35, sig0: float = 0.02):
    """Время прихода (с) и параметры оценки.

    f — равномерная по ln f сетка; mag — линейная амплитуда; phi — развёрнутая фаза (рад) с вычтенным состоянием DSP;
    valid — маска «точка замера есть»; filt — (ln|F|, фаза F) известных электрических фильтров канала: если заданы,
    они исключаются аналитически, и минимально-фазовая часть восстанавливается по АЧХ самого излучателя
    (пологой, без крутых срезов) — это убирает систематику от фильтров и ограниченной полосы.
    """
    f = np.asarray(f, float)
    v = np.ones(len(f), bool) if valid is None else np.asarray(valid, bool)
    lm = np.log(np.maximum(np.asarray(mag, float), 1e-30))
    if not v.all() and v.sum() > 4:
        lm = np.interp(np.log(f), np.log(f[v]), lm[v])
    lev = (lm[v] - lm[v].max()) * 20 / np.log(10) if v.any() else np.zeros(1)
    snr_est = -float(np.percentile(lev, 5))
    d_db = float(np.clip(snr_est - 12.0, 30.0, snr_floor_db))
    vr = v if sigma is None else (v & (np.asarray(sigma) <= sig_rel))  # где фаза не «шумовая»
    if vr.sum() < 8:
        vr = v
    a, b = _reliable(lm, vr, d_db)  # по ИЗМЕРЕННОМУ уровню и шуму фазы
    i0, i1 = (int(np.argmax(v)), len(v) - int(np.argmax(v[::-1])))
    phi = np.asarray(phi, float)
    if filt is not None and filt[0] is not None:
        lm_d, phi_d = lm - filt[0], phi - filt[1]
    else:
        lm_d, phi_d = lm, phi
    if smooth_oct > 0 and len(f) > 8:
        hh = float(np.log2(f[1] / f[0]))
        sig = smooth_oct / hh
        kx = np.arange(-int(4 * sig) - 1, int(4 * sig) + 2)
        ker = np.exp(-0.5 * (kx / max(sig, 1e-6)) ** 2)
        ker /= ker.sum()
        pad = len(kx) // 2
        lp_ = np.concatenate([np.full(pad, lm_d[0]), lm_d, np.full(pad, lm_d[-1])])
        lm_d = np.convolve(lp_, ker, mode="valid")[: len(lm_d)]
    lm_r = _regularize(f, lm_d, a, b)
    pm = np.full(len(f), np.nan)
    pm[i0:i1] = min_phase_bode(f[i0:i1], np.exp(lm_r[i0:i1]), 1000.0)
    mag_m = np.exp(lm)
    ok = v & np.isfinite(pm)
    pk = mag_m[ok].max()
    ok = ok & (vr if sigma is not None else True)
    sel = ok & (mag_m >= pk * 10 ** (-band_db / 20.0)) & (f >= 5.0)
    if sel.sum() < 6:
        sel = ok & (mag_m >= pk * 10 ** (-45 / 20.0))
    if sel.sum() < 4:
        return 0.0, {"n": int(sel.sum()), "band": (0, 0), "x": None, "w": None, "sel": sel}
    x = 2 * np.pi * f[sel]
    y = (phi_d - pm)[sel]
    if sigma is None:
        w = (mag_m[sel] / pk) ** power * np.gradient(np.log(f))[sel]
    else:  # обратная дисперсия: шумные участки весят мало; sig0 — «потолок доверия» к модели (~1°)
        w = np.gradient(np.log(f))[sel] / (np.asarray(sigma)[sel] ** 2 + sig0 ** 2)
    xm, ym = np.sum(w * x) / np.sum(w), np.sum(w * y) / np.sum(w)
    tau = -float(np.sum(w * (x - xm) * (y - ym)) / np.sum(w * (x - xm) ** 2))
    return tau, {"n": int(sel.sum()), "band": (float(f[sel][0]), float(f[sel][-1])), "sel": sel, "w": w,
                 "lf_db": float(lev[0]), "hf_db": float(lev[-1]),
                 "f_lo": float(f[v][0]), "f_hi": float(f[v][-1])}


def slope_of(f, sel, w, extra_phase):
    """Взвешенный наклон (с) для добавочной фазы extra_phase(f) теми же полосой и весами, что у estimate_arrival
    (оценка линейна по фазе, поэтому прирост прихода от задержки/rotation = наклон их фазы)."""
    x = 2 * np.pi * np.asarray(f)[sel]
    y = np.asarray(extra_phase)[sel]
    xm, ym = np.sum(w * x) / np.sum(w), np.sum(w * y) / np.sum(w)
    return -float(np.sum(w * (x - xm) * (y - ym)) / np.sum(w * (x - xm) ** 2))
