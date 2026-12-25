"""Метрики качества и оценка результата оптимизатора по ИСТИННЫМ откликам (без шума, полная полоса).

Все функции независимы от внутренних оценок ядра: используется прямое вычисление откликов и
взаимная корреляция (GCC) — «независимый метод».
"""
from __future__ import annotations

import os
import sys

import numpy as np

if "phasepilot" not in sys.modules:
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from phasepilot.core.dsp import rotation_phase  # noqa: E402
from phasepilot.core.rew_io import make_grid  # noqa: E402

FH = make_grid(20.0, 20000.0, 192)


def gcc_lag(f, A, B, band, tmax=3e-3, step=2e-6):
    """Задержка B относительно A (с) по взаимной корреляции (PHAT-взвешивание) в полосе band.

    |·| учитывает возможную инверсию полярности: лаг определяется положением пика корреляции по модулю.
    """
    m = (f >= band[0]) & (f <= band[1])
    ff = f[m]
    if len(ff) < 10:
        return np.nan
    x = B[m] * np.conj(A[m])
    w = np.gradient(ff) * np.sqrt(np.abs(A[m]) * np.abs(B[m]))
    z = w * x / np.maximum(np.abs(x), 1e-30)
    taus = np.arange(-tmax, tmax + step / 2, step)
    acc = np.empty(len(taus))
    for i in range(0, len(taus), 500):
        t = taus[i : i + 500]
        acc[i : i + 500] = np.abs(np.exp(2j * np.pi * np.outer(t, ff)) @ z)
    i = int(np.argmax(acc))
    if 0 < i < len(acc) - 1:
        a, b, c = acc[i - 1], acc[i], acc[i + 1]
        den = a - 2 * b + c
        if den != 0:
            return float(taus[i] + 0.5 * (a - c) / den * step)
    return float(taus[i])


def coherence(f, A, B, fc, hw):
    """Взвешенная когерентность суммы двух каналов вокруг fc (окно cos² на ±hw октав)."""
    m = (f >= fc * 2 ** -hw) & (f <= fc * 2 ** hw)
    x = np.log2(f[m] / fc) / hw
    w = np.cos(0.5 * np.pi * x) ** 2 + 1e-3
    a, b = A[m], B[m]
    c = np.abs(a + b) ** 2 / (np.abs(a) + np.abs(b)) ** 2
    return float(np.sum(w * c) / w.sum())


def apply_state(sc, k, d_ms, pol, rot, f=FH):
    """Истинный отклик канала k после применения результата (задержка, полярность, rotation)."""
    ch = sc.project.channels[k]
    h = sc.truth["fn"][k](f)
    ph = -2 * np.pi * f * d_ms * 1e-3 + (np.pi if pol else 0.0) + rotation_phase(f, rot, ch.anchor(), "a10d", sc.truth["pr"])
    return h * np.exp(1j * ph)


def neighbours(sc):
    """Пары соседних по кроссоверу каналов (a выше по частоте → индексы a,b) и их fc / ширина окна."""
    chs = sc.project.channels
    out = []
    for a, ca in enumerate(chs):
        for b, cb in enumerate(chs):
            if a == b or "rear_fill" in (ca.driver, cb.driver) or not (ca.side == cb.side or "C" in (ca.side, cb.side)):
                continue
            if ca.hp.active and cb.lp.active and abs(np.log2(cb.lp.freq / ca.hp.freq)) < 0.1:
                fc = float(np.sqrt(ca.hp.freq * cb.lp.freq))
                hw = float(np.clip(18.0 / min(ca.hp.slope, cb.lp.slope), 0.4, 2.0))
                out.append((a, b, fc, hw))
    return out


def evaluate(sc, res) -> dict:
    """Оценка результата `res` (optimizer.Result) на сценарии sc. Возвращает словарь метрик."""
    chs = sc.project.channels
    n = len(chs)
    tau = sc.truth["tau"]
    d = np.array([c.delay_ms for c in res.channels])
    pol = np.array([c.pol_deg // 180 for c in res.channels])
    rot = np.array([c.rot_deg for c in res.channels])
    out = {"seed": sc.seed, "n": n}
    fronts = [k for k in range(n) if chs[k].driver != "rear_fill"]
    rears = [k for k in range(n) if chs[k].driver == "rear_fill"]
    # --- ограничения DSP ---
    out["constraints_ok"] = bool(
        np.all(d >= -1e-9) and np.all(d <= 15.0 + 1e-9) and np.all(np.abs(rot / 6 - np.round(rot / 6)) < 1e-6)
        and np.all(np.abs(d / 0.02 - np.round(d / 0.02)) < 1e-4)
    )
    # --- 1) параметрическая ошибка задержки относительно истины (после вычитания общего сдвига) ---
    e_all = (tau + d * 1e-3)  # итоговое время прихода по истине (чистая задержка), с
    ref = float(np.median(e_all[fronts]))
    e = (e_all - ref) * 1e3  # мс
    out["delay_err_ms"] = [float(e[k]) for k in fronts]
    out["delay_err_max_ms"] = float(np.max(np.abs(e[fronts])))
    # --- 2) физическая остаточная рассогласованность: взаимная корреляция L/R и соседей ---
    H = [apply_state(sc, k, d[k], pol[k], rot[k]) for k in range(n)]
    H0 = [apply_state(sc, k, (tau.max() - tau[k]) * 1e3 if chs[k].driver != "rear_fill" else 0.0, 0, 0.0) for k in range(n)]
    # эталон «идеально выровнено»: чистые задержки, rotation 0 (рабочая полоса сравнения L/R 200–1600 Гц)
    lr = []
    byd = {}
    for k in fronts:
        byd.setdefault(chs[k].driver, {}).setdefault(chs[k].side, k)
    for drv, sd in byd.items():
        if "L" in sd and "R" in sd and drv != "subwoofer":
            kl, kr = sd["L"], sd["R"]
            lo, hi = 200.0, 1600.0
            pl, pr_ = chs[kl].passband(), chs[kr].passband()
            lo, hi = max(lo, pl[0] * 1.2, pr_[0] * 1.2), min(hi, pl[1] / 1.2, pr_[1] / 1.2)
            if hi > lo * 1.3:
                got = gcc_lag(FH, H[kl], H[kr], (lo, hi))
                ideal = gcc_lag(FH, H0[kl], H0[kr], (lo, hi))
                lr.append((got - ideal) * 1e3)
    out["lr_resid_ms"] = [float(x) for x in lr if np.isfinite(x)]
    # --- 3) полярность и когерентность соседей ---
    nb = neighbours(sc)
    pol_ok, coh_gap, xo_lag = [], [], []
    for a, b, fc, hw in nb:
        c_res = coherence(FH, H[a], H[b], fc, hw)
        c_flip = coherence(FH, H[a], -H[b], fc, hw)
        pol_ok.append(bool(c_res >= c_flip - 1e-9))
        # идеал: чистые задержки + лучшая полярность
        ci = max(coherence(FH, H0[a], H0[b], fc, hw), coherence(FH, H0[a], -H0[b], fc, hw))
        coh_gap.append(ci - c_res)
        band = (fc / 2 ** (0.5 * hw), fc * 2 ** (0.5 * hw))
        xo_lag.append((gcc_lag(FH, H[a], H[b], band) - gcc_lag(FH, H0[a], H0[b], band)) * 1e3)
    out["pol_ok"] = pol_ok
    out["coh_gap"] = [float(x) for x in coh_gap]
    out["xo_resid_ms"] = [float(x) for x in xo_lag if np.isfinite(x)]
    # --- 4) rotation: «ложный» rotation при чистой задержке в истине ---
    out["rot_nonzero"] = [int(rot[k] != 0) for k in fronts]
    out["rot_vals"] = [float(rot[k]) for k in fronts]
    # --- 5) rear fill: окно запаздывания и симметрия тыла ---
    rl = []
    if rears and fronts:
        for r in rears:
            ks = [k for k in fronts if chs[k].driver != "subwoofer" and chs[k].side == chs[r].side] or fronts
            rl.append(float((e_all[r] - np.median(e_all[ks])) * 1e3))
    out["rear_lag_ms"] = rl
    if len(rears) == 2:
        out["rear_lr_ms"] = float((e_all[rears[0]] - e_all[rears[1]]) * 1e3)
    out["coh_after"] = float(np.mean([coherence(FH, H[a], H[b], fc, hw) for a, b, fc, hw in nb])) if nb else None
    return out


# ======================= v2: оракул и остаточные сдвиги =======================
def xo_shift(sc, res, a, b, fc, hw, rng_ms=0.8):
    """Остаточный временной сдвиг пары (мс): на сколько надо сдвинуть b, чтобы когерентность на кроссовере была
    максимальной при зафиксированных полярности и rotation. 0 — сдвигать нечего. (Независимый метод.)"""
    chs = sc.project.channels
    d = [c.delay_ms for c in res.channels]
    pol = [c.pol_deg // 180 for c in res.channels]
    rot = [c.rot_deg for c in res.channels]
    A = apply_state(sc, a, d[a], pol[a], rot[a])
    B = apply_state(sc, b, d[b], pol[b], rot[b])
    m = (FH >= fc * 2 ** -hw) & (FH <= fc * 2 ** hw)
    f = FH[m]
    x = np.log2(f / fc) / hw
    w = np.cos(0.5 * np.pi * x) ** 2 + 1e-3
    a_, b_ = A[m], B[m]
    den = (np.abs(a_) + np.abs(b_)) ** 2
    ds = np.arange(-rng_ms, rng_ms + 1e-9, 0.002) * 1e-3
    best = []
    for dd in ds:
        bb = b_ * np.exp(-2j * np.pi * f * dd)
        best.append(np.sum(w * np.abs(a_ + bb) ** 2 / den) / w.sum())
    best = np.array(best)
    i = int(np.argmax(best))
    # плато (почти одинаковая когерентность): берём ближайшее к нулю в пределах 1e-4
    ok = np.where(best >= best[i] - 1e-4)[0]
    i = int(ok[np.argmin(np.abs(ds[ok]))])
    return float(ds[i] * 1e3), float(best[i])


def pair_oracle_gap(sc, res, a, b, fc, hw):
    """Зазор когерентности между результатом и точным (полным перебором) оптимумом пары.

    Перебор: rotation a (60), rotation b (60), полярность b (2), задержка b относительно a (−7.5…+7.5 мс, шаг 0.02).
    Полярность и задержка a фиксируем (общий сдвиг/инверсия эквивалентны). Возвращает (gap, best, got).
    """
    m = (FH >= fc * 2 ** -hw) & (FH <= fc * 2 ** hw)
    f = FH[m]
    x = np.log2(f / fc) / hw
    w = np.cos(0.5 * np.pi * x) ** 2 + 1e-3
    chs = sc.project.channels
    A0 = sc.truth["fn"][a](f)
    B0 = sc.truth["fn"][b](f)
    pr = sc.truth["pr"]
    rots = np.arange(0, 355, 6.0)
    rpa = np.array([rotation_phase(f, r, chs[a].anchor(), "a10d", pr) for r in rots])
    rpb = np.array([rotation_phase(f, r, chs[b].anchor(), "a10d", pr) for r in rots])
    taus = np.arange(-15.0, 15.0 + 1e-9, 0.02) * 1e-3
    D = np.exp(-2j * np.pi * np.outer(taus, f))  # (nd, F)
    best = -1.0
    mag_a, mag_b = np.abs(A0), np.abs(B0)
    den = (mag_a + mag_b) ** 2
    W = w.sum()
    base = np.sum(w * (mag_a ** 2 + mag_b ** 2) / den) / W
    for ia in range(len(rots)):
        Ar = A0 * np.exp(1j * rpa[ia])
        G = w * Ar[None, :] * np.conj(B0[None, :] * np.exp(1j * rpb)) / den  # (nr, F)
        S = np.conj(D) @ G.T  # (nd, nr)  = Σ_f G e^{+j2πf τ}... знак: см. ниже
        re = 2.0 * S.real / W
        c = base + np.abs(re)  # |re| — лучшая из двух полярностей
        best = max(best, float(c.max()))
    d = [c.delay_ms for c in res.channels]
    pol = [c.pol_deg // 180 for c in res.channels]
    rot = [c.rot_deg for c in res.channels]
    A = apply_state(sc, a, d[a], pol[a], rot[a], f)
    B = apply_state(sc, b, d[b], pol[b], rot[b], f)
    got = float(np.sum(w * np.abs(A + B) ** 2 / (np.abs(A) + np.abs(B)) ** 2) / W)
    return best - got, best, got


def evaluate2(sc, res) -> dict:
    """Расширенная оценка: остаточные сдвиги на кроссоверах, зазор к оракулу пары, согласованность L/R."""
    out = evaluate(sc, res)
    chs = sc.project.channels
    nb = neighbours(sc)
    sh, gaps = [], []
    for a, b, fc, hw in nb:
        s_, c_ = xo_shift(sc, res, a, b, fc, hw)
        sh.append(s_)
    out["xo_shift_ms"] = sh
    d = [c.delay_ms for c in res.channels]
    pol = [c.pol_deg // 180 for c in res.channels]
    rot = [c.rot_deg for c in res.channels]
    tau = sc.truth["tau"]
    inv = sc.truth["inv"]
    lrp = []
    for k, c in enumerate(chs):
        if c.side != "L" or c.driver in ("subwoofer",):
            continue
        for k2, c2 in enumerate(chs):
            if c2.side == "R" and c2.driver == c.driver:
                lrp.append({
                    "drv": c.driver,
                    "pol_consistent": int((pol[k] ^ inv[k]) == (pol[k2] ^ inv[k2])),
                    "rot_equal": int(rot[k] == rot[k2]),
                    "delay_err_ms": float((d[k2] - d[k]) - (tau[k] - tau[k2]) * 1e3),
                })
    out["lr_params"] = lrp
    return out
