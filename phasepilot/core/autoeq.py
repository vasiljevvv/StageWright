"""Автоматическая эквализация канала: подбор секций PEQ (peak, LS, HS), чтобы АЧХ канала легла на целевую форму.

Метод: жадный подбор секций (каждый шаг — секция, максимально уменьшающая взвешенную сумму квадратов ошибки в dB), затем
покоординатная доводка частот/Q/усилений, затем квантование под сетку DSP и повторная проверка. RBJ-Q (полоса по половине
усиления) делает форму отклика в dB почти линейной по усилению, поэтому оценка усиления секции — в замкнутом виде.
Ограничения: число секций, диапазоны DSP, потолок буста (запас по мощности), узкие подъёмы не допускаются (вероятнее всего это
интерференционные провалы MMM/точки, а не свойство излучателя).
"""
from __future__ import annotations

import numpy as np

from .peq import Band, DspLimits, band_response, chain_response, q_from_rbj, q_to_rbj, quantize_band

Q_SET = (0.5, 0.7, 1.0, 1.4, 2.0, 3.0, 4.5, 7.0)
SHELF_Q = 0.71


def _boost_cap(q: float, max_boost: float) -> float:
    """Чем уже секция, тем меньший подъём допустим: узкий подъём почти всегда подгонка под провал."""
    return max_boost if q <= 2.0 else max(1.0, max_boost * 2.0 / q)


def _db(h):
    return 20 * np.log10(np.maximum(np.abs(h), 1e-12))


def _tri(x, x0, x1):
    """0 при x<=x0, 1 при x>=x1, линейно между (x в лог-шкале)."""
    return np.clip((np.log2(x) - np.log2(x0)) / (np.log2(x1) - np.log2(x0)), 0.0, 1.0)


def boost_limit_curve(f, base_db=6.0, hp_hz=0.0, lp_hz=0.0, zone_boost_db=3.0):
    """Частотно-зависимый потолок буста (dB) — суммарный отклик EQ канала не должен его превышать.

    • ниже акустического HPF буст запрещён, до 2×HPF плавно растёт (запас по ходу диффузора и мощности);
    • выше LPF/2 буст запрещён до LPF; в самом НЧ (<80 Гц) потолок ниже: 3 dB на 40 Гц, 6 dB на 80 Гц;
    • выше 10 кГц потолок не больше 4 dB (твитеры, жёсткие пики, клипирование усилителя).
    """
    f = np.asarray(f, float)
    lim = np.full_like(f, float(base_db))
    lim = np.minimum(lim, np.clip(3.0 + 3.0 * np.log2(np.maximum(f, 1.0) / 40.0), 0.0, 99.0))
    lim = np.where(f > 10000.0, np.minimum(lim, 4.0), lim)
    zone = np.zeros_like(f)
    if hp_hz and hp_hz > 0:
        lim = lim * _tri(f, hp_hz, 2.0 * hp_hz)
        zone = np.maximum(zone, ((f >= hp_hz / 2.0) & (f <= 2.0 * hp_hz)).astype(float))
    if lp_hz and lp_hz > 0:
        lim = lim * (1.0 - _tri(f, lp_hz / 2.0, lp_hz))
        zone = np.maximum(zone, ((f >= lp_hz / 2.0) & (f <= 2.0 * lp_hz)).astype(float))
    if zone_boost_db > 0:  # зона ±1 окт. у кроссовера: небольшой буст разрешён, чтобы довести крутизну спада до желаемой
        lim = np.maximum(lim, np.minimum(zone_boost_db, base_db) * zone)
    return lim


def smooth_freq_dependent(f, db):
    """Частотно-зависимое сглаживание АЧХ (по мощности): 1/12 окт. ниже 200 Гц → 1/6 на 1 кГц → 1/3 выше 6 кГц.
    Низкие частоты резонансны и стабильны по положению микрофона — корректируем детально; выше — только то, что общее для всех точек."""
    f = np.asarray(f, float)
    db = np.asarray(db, float)
    ppo = 1.0 / np.log2(f[1] / f[0])
    frac = np.interp(np.log2(f), np.log2([200.0, 1000.0, 6000.0]), [12.0, 6.0, 3.0])
    half = np.maximum(0, np.round(0.5 * ppo / frac).astype(int))
    db = np.clip(db, float(np.max(db)) - 140.0, None)  # динамический диапазон ограничен: иначе cumsum теряет малые значения
    p = 10 ** (db.astype(np.longdouble) / 10)
    cs = np.concatenate([[0.0], np.cumsum(p)]).astype(np.longdouble)
    i = np.arange(len(f))
    lo = np.clip(i - half, 0, len(f) - 1)
    hi = np.clip(i + half, 0, len(f) - 1)
    mean = np.maximum((cs[hi + 1] - cs[lo]) / (hi - lo + 1), 1e-30).astype(float)
    return 10 * np.log10(mean)


def fine_grid(lim: DspLimits, ppo=48):
    return np.geomspace(max(10.0, lim.f_min / 2), min(lim.fs / 2 * 0.98, 24000.0), int(np.log2(2400) * ppo))


def chain_peak_db(bands, lim: DspLimits, extra_db=None, fgrid=None) -> float:
    """Максимум суммарного усиления цепочки (EQ [+ кроссовер]) по всей полосе 10 Гц–24 кГц, dB. Для защиты от клипа."""
    fg = fgrid if fgrid is not None else fine_grid(lim)
    t = _db(chain_response(bands, fg, lim.fs, lim.q_type)) if bands else np.zeros_like(fg)
    if extra_db is not None:
        t = t + extra_db
    return float(t.max())


def clip_guard(peaks_db, gains_db, margin_db=0.5, g_step=0.1, g_floor=-60.0):
    """Защита от клипа. Для каждого канала должно выполняться: gain + пик цепочки фильтров ≤ −margin.
    Если нарушено — ВСЕ усиления сдвигаются вниз одним общим сдвигом (относительные уровни каналов не меняются).
    Возвращает (new_gains, shift_db, ok). shift ≤ 0, кратен g_step; ok=False если сдвиг упёрся в нижнюю границу gain."""
    peaks = np.asarray(peaks_db, float)
    g = np.asarray(gains_db, float)
    need = float(np.max(g + peaks) + margin_db)
    shift = 0.0
    if need > 1e-9:
        shift = -np.ceil(need / g_step - 1e-9) * g_step
    ng = g + shift
    ok = bool(np.all(ng >= g_floor - 1e-9))
    return ng, float(shift), ok


def _tolerance_report(f, e, resp_db, w, tol):
    """Отклонение результата от целевой формы: максимум, частота максимума, доля полосы в допуске, проблемные диапазоны."""
    m = w > 0.5
    r = (e - resp_db)
    r = r - float(np.average(r[m], weights=w[m])) if m.any() else r
    ar = np.abs(r)
    if not m.any():
        return {"max_dev_db": 0.0, "within_tol": True, "worst_hz": 0.0, "frac_in_tol": 1.0, "bad_ranges": []}
    idx = np.where(m)[0]
    worst = int(idx[np.argmax(ar[idx])])
    bad = m & (ar > tol)
    ranges, start = [], None
    for i in range(len(f)):
        if bad[i] and start is None:
            start = i
        if (not bad[i] or i == len(f) - 1) and start is not None:
            end = i if bad[i] else i - 1
            ranges.append((float(f[start]), float(f[end]), float(r[start:end + 1][np.argmax(ar[start:end + 1])])))
            start = None
    return {"max_dev_db": float(ar[idx].max()), "within_tol": bool(ar[idx].max() <= tol + 1e-9), "worst_hz": float(f[worst]),
            "frac_in_tol": float(np.mean(ar[idx] <= tol)), "bad_ranges": ranges}


# --------------------------------------------------------------------------- политика «профессиональной» эквализации
from dataclasses import dataclass


@dataclass
class EqPolicy:
    """Правила, по которым авто-EQ решает, что можно корректировать (по REW, Toole, Välimäki & Reiss; см. README).

    • t60_max_s       — буст не должен «звенеть» дольше этого времени затухания 60 dB (REW: ≈0.5 с);
    • q_max_lf/q_max_hf — потолок добротности: 10 на ≤200 Гц, плавно до 3 на ≥10 кГц (REW «Vary max Q above 200 Hz»); узкие ВЧ-фильтры
      работают только в одной точке (гребенчатая интерференция) и на другом месте ухудшают звук;
    • power_budget_db — прирост мощности усилителя на программном сигнале (розовый шум, НЧ-ограниченный) по сравнению с
      канал без EQ; НЧ-буст «дорогой», т.к. там сосредоточена энергия музыки;
    • exc_budget_db   — то же для хода диффузора (смещение ∝ 1/f²: энергия смещения весит 1/f⁴);
    • edges           — не корректировать (и не бустить) за естественными границами излучателя: ниже частоты, где замер впервые
      выходит на цель, и выше частоты, где он в последний раз на неё выходит (REW);
    • ignore_dips     — игнорировать узкие провалы (≤ dip_width_oct, глубже dip_depth_db от локального тренда): интерференция, не лечится EQ (Toole);
    • prune           — удалять секции, без которых допуск не ухудшается (меньше секций → устойчивее при смене точки прослушивания).
    """

    t60_max_s: float = 0.5
    q_max_lf: float = 10.0
    q_max_hf: float = 3.0
    power_budget_db: float = 1.0
    exc_budget_db: float = 1.5
    edges: bool = True
    ignore_dips: bool = True
    dip_width_oct: float = 1.0 / 3.0
    dip_depth_db: float = 2.5
    prune: bool = True
    drop_db: float = 0.3
    pairs: bool = True  # пары «подъём + срез» рядом (совместная подгонка); polish: совместная доводка всех секций
    polish: bool = False  # совместная доводка всех секций: точнее по каналу, но на демо-системах не улучшила сумму (см. docs) — по умолчанию выкл.
    band_boost_max_db: float = 6.0  # потолок подъёма ОДНОЙ секции (REW: individual max boost): внутри DSP каждая секция — отдельный каскад


def program_weight(f):
    """Спектральная плотность программного сигнала × f (мера на лог-оси): розовый шум (−3 dB/окт), ограниченный снизу 2-м порядком
    на 40 Гц и сверху 1-м порядком на 8 кГц. Допущение, не измерение: типовая музыка имеет больше энергии на НЧ, чем это."""
    f = np.asarray(f, float)
    hp = (f / 40.0) ** 4 / (1.0 + (f / 40.0) ** 4)
    lp = 1.0 / (1.0 + (f / 8000.0) ** 2)
    return hp * lp  # S(f)·f с S ∝ 1/f


def q_max_at(f, pol: EqPolicy):
    f = np.asarray(f, float)
    t = np.clip(np.log(np.maximum(f, 1.0) / 200.0) / np.log(50.0), 0.0, 1.0)
    return pol.q_max_lf + (pol.q_max_hf - pol.q_max_lf) * t


def q_boost_ring_limit(f0, t60_s):
    """Предел RBJ-Q·A буста по времени затухания 60 dB: t60 ≈ 2.2·Q_pole/f0, Q_pole = Q_rbj·A, A = 10^(G/40)."""
    return t60_s * f0 / 2.2


def boost_gain_cap(f0, q, t60_s):
    """Максимум усиления буста (dB) для данной (f0, Q_rbj) по времени звона."""
    lim = q_boost_ring_limit(f0, t60_s)
    return 0.0 if lim <= q else float(40.0 * np.log10(lim / q))


def natural_edges(f, cur_db, want_db, w, thr_db: float = 6.0):
    """Естественные границы излучателя (как в REW): (f1, f2) — первая и последняя частота рабочей полосы, на которых замер не ниже цели
    (цель проведена через середину замера — по медиане; «спад» — ниже уровня полосы более чем на thr_db=6 dB). Вне [f1, f2] излучатель просто спадает: это работа кроссовера, а не EQ."""
    m = w > 0.5
    if m.sum() < 8:
        return float(f[0]), float(f[-1])
    d = np.asarray(cur_db, float) - np.asarray(want_db, float)
    d = d - float(np.median(d[m]))
    idx = np.where(m & (d >= -thr_db))[0]  # спад глубже thr_db от уровня полосы — естественный спад излучателя
    if len(idx) == 0:
        return float(f[0]), float(f[-1])
    return float(f[idx[0]]), float(f[idx[-1]])


def narrow_dips(f, cur_db, pol: EqPolicy):
    """Узкие провалы замера относительно локального тренда (±1/2 окт.): список (f_lo, f_hi). Их EQ не поднимает (Toole)."""
    f = np.asarray(f, float)
    ppo = 1.0 / np.log2(f[1] / f[0])
    h = max(1, int(round(0.5 * ppo)))
    x = np.asarray(cur_db, float)
    k = np.ones(2 * h + 1) / (2 * h + 1)
    pad = np.pad(x, h, mode="edge")
    trend = np.convolve(pad, k, mode="valid")
    loc = x - trend
    out, i, n = [], 0, len(f)
    while i < n:
        if loc[i] < -0.5 * pol.dip_depth_db:
            j = i
            while j + 1 < n and loc[j + 1] < -0.5 * pol.dip_depth_db:
                j += 1
            if loc[i:j + 1].min() < -pol.dip_depth_db and np.log2(f[j] / f[i]) <= pol.dip_width_oct:
                out.append((float(f[i]), float(f[j])))
            i = j + 1
        else:
            i += 1
    return out


def chain_l1_db(bands, lim: DspLimits, extra_h=None, n=1 << 16) -> float:
    """Норма L1 импульсной характеристики цепочки (EQ [× кроссовер]), dB. Это точная верхняя граница выхода при входе |x| ≤ 1:
    max|y| ≤ ‖h‖₁·max|x|. Если gain + L1 ≤ −margin, клип невозможен ни на каком сигнале (в отличие от пика АЧХ, который
    защищает только от синуса). extra_h(f) → комплексный отклик (например, цифровой кроссовер)."""
    fl = np.linspace(0.0, lim.fs / 2.0, n // 2 + 1)
    H = chain_response(bands, np.maximum(fl, 1e-3), lim.fs, lim.q_type) if bands else np.ones_like(fl, dtype=complex)
    if extra_h is not None:
        H = H * extra_h(fl)
    h = np.fft.irfft(H, n)
    return float(20.0 * np.log10(max(float(np.sum(np.abs(h))), 1e-12)))


def design_eq(f, cur_db, want_db, weight, lim: DspLimits, max_boost_db: float = 6.0, max_bands: int | None = None,
              boost_limit=None, tol_db: float = 1.5, level_shift_db: float = 0.0, xo_db=None, policy: EqPolicy | None = None,
              level_weight=None):
    """Подбирает PEQ (до lim.bands секций: peak, LS, HS со свободными f, gain, Q) по правилам EqPolicy.

    cur_db — текущая АЧХ канала (dB), want_db — желаемая; weight — вес частоты (0 вне рабочей полосы); xo_db — отклик цифрового
    кроссовера (для расчёта мощности); boost_limit — частотно-зависимый потолок буста (см. boost_limit_curve).
    Подбор идёт с перевзвешиванием (участки с отклонением > 0.6·tol получают больший вес). Что не удалось — в info["bad_ranges"].
    Общий уровень полосы здесь не подгоняется (его задаёт gain): из ошибки вычитается её взвешенное среднее и level_shift_db.
    """
    pol = policy or EqPolicy()
    f = np.asarray(f, float)
    cur_db = np.asarray(cur_db, float)
    w = np.asarray(weight, float).copy()
    BL = (np.full_like(f, max_boost_db) if boost_limit is None else np.asarray(boost_limit, float)).copy()
    xo_lin = np.ones_like(f) if xo_db is None else 10 ** (np.asarray(xo_db, float) / 10)
    empty = {"rms_before": 0.0, "rms_after": 0.0, "level_db": 0.0, "n": 0, "max_dev_db": 0.0, "within_tol": True, "worst_hz": 0.0,
             "frac_in_tol": 1.0, "bad_ranges": [], "peak_db": 0.0, "l1_db": 0.0, "max_boost_db": 0.0, "tol_db": tol_db,
             "edges_hz": (float(f[0]), float(f[-1])), "ignored_dips": [], "power_gain_db": 0.0, "exc_gain_db": 0.0,
             "shift_db": float(level_shift_db), "eq_level_db": 0.0}
    if float(w.sum()) <= 0:
        return [], empty

    # 1) границы излучателя и узкие провалы — не корректируем (REW / Toole)
    edges = (float(f[w > 0.25][0]), float(f[w > 0.25][-1]))
    if pol.edges:
        f1, f2 = natural_edges(f, cur_db, want_db, w)
        win = ((f >= f1 / 1.06) & (f <= f2 * 1.06)).astype(float)
        w = w * win
        BL = BL * win  # вне границ буст запрещён
        edges = (f1, f2)
    dips = narrow_dips(f, cur_db, pol) if pol.ignore_dips else []
    for lo, hi in dips:
        w[(f >= lo / 1.05) & (f <= hi * 1.05)] *= 0.05
        BL[(f >= lo) & (f <= hi)] = 0.0
    if float(w.sum()) <= 0 or (w > 0.25).sum() < 4:
        return [], {**empty, "edges_hz": edges, "ignored_dips": dips}
    e0 = np.asarray(want_db, float) - cur_db
    wl = w if level_weight is None else np.asarray(level_weight, float) * (w > 0)
    off = float(np.average(e0, weights=wl if float(wl.sum()) > 0 else w))  # уровень — по полосе пропускания, не по зоне спада
    e = e0 - off - level_shift_db  # level_shift_db ≥ 0: канал опускается целиком — режем пики вместо подъёма провалов
    nmax = int(max_bands if max_bands is not None else lim.bands)
    act = f[w > 0.25]
    f_lo, f_hi = float(act[0]), float(act[-1])
    n_f = max(8, int(np.log2(f_hi / f_lo) * 8))  # 1/8 окт.
    cand_f = np.geomspace(max(f_lo, lim.f_min), min(f_hi, lim.f_max), n_f)

    keys, rows = [], []
    for fc in cand_f:
        qcap = float(q_max_at(fc, pol))
        for q in Q_SET:
            if q <= qcap + 1e-9:
                keys.append(("peak", fc, q))
                rows.append(_db(band_response(Band("peak", fc, 1.0, q), f, lim.fs, "rbj")))
    if lim.shelves:
        for fc in np.geomspace(max(f_lo * 1.2, lim.f_min), min(f_hi / 1.2, lim.f_max), max(4, n_f // 2)):
            for kind in ("lowshelf", "highshelf"):
                keys.append((kind, fc, SHELF_Q))
                rows.append(_db(band_response(Band(kind, fc, 1.0, SHELF_Q), f, lim.fs)))
    B = np.array(rows)
    fc_arr = np.array([k[1] for k in keys])
    cap_i = np.interp(np.log2(fc_arr), np.log2(f), BL)  # потолок буста для центра каждой секции
    ring_cap = np.array([boost_gain_cap(k[1], k[2], pol.t60_max_s) if k[0] == "peak" else np.inf for k in keys])

    Wp = program_weight(f)
    Wx = Wp / np.maximum(f, 1.0) ** 4
    ref_p = float(np.sum(Wp * xo_lin))
    ref_x = float(np.sum(Wx * xo_lin))

    def budgets(t_db):
        lin = 10 ** (t_db / 10) * xo_lin
        return (10 * np.log10(float(np.sum(Wp * lin)) / ref_p), 10 * np.log10(float(np.sum(Wx * lin)) / ref_x))

    def total_db(bl):
        return _db(chain_response(bl, f, lim.fs, "rbj")) if bl else np.zeros_like(f)

    def valid(bl):
        t = total_db(bl)
        if np.any(t > BL + 0.3):
            return False
        pw, ex = budgets(t)
        if pw > pol.power_budget_db + 0.05 or ex > pol.exc_budget_db + 0.05:
            return False
        for b in bl:
            if b.kind == "peak":
                if b.q > float(q_max_at(b.freq, pol)) + 1e-6:
                    return False
                if b.gain_db > 0 and b.q * 10 ** (b.gain_db / 40) > q_boost_ring_limit(b.freq, pol.t60_max_s) + 1e-6:
                    return False
        return True

    def cost(bl):
        r = e - total_db(bl)
        return float(np.sum(w * (r * r + 10.0 * np.maximum(np.abs(r) - 0.8 * tol_db, 0.0) ** 2)))

    bands: list = []
    cur_cost = cost(bands)
    sse0 = float(np.sum(w * e * e)) + 1e-9
    m_act = w > 0.5
    is_peak = np.array([k[0] == "peak" for k in keys])
    q_arr = np.array([k[2] for k in keys])

    def try_single(r, wt, Bw, bb, num):
        """Лучшая одиночная секция (как раньше): подъём ограничен потолком суммарной АЧХ, Q и временем затухания."""
        gain = num / bb
        head = BL + 0.3 - total_db(bands)
        with np.errstate(divide="ignore", invalid="ignore"):
            gmax = np.where(B > 0.01, head[None, :] / B, np.inf).min(axis=1)
        for i, (kind, fc, q) in enumerate(keys):
            cap = min(cap_i[i], _boost_cap(q, max_boost_db) if kind == "peak" else cap_i[i], ring_cap[i])
            gain[i] = np.clip(gain[i], lim.g_min, max(min(cap, gmax[i]), 0.0))
        red = num * gain - 0.5 * bb * gain ** 2
        for i in np.argsort(-red)[:20]:
            if red[i] <= 1e-4 * sse0 or abs(gain[i]) < lim.g_step:
                break
            kind, fc, q = keys[i]
            g = float(gain[i])
            cand = bands + [Band(kind, float(fc), g, float(q))]
            for _k in range(6):  # бюджеты мощности/хода нелинейны — уменьшаем подъём, пока не уложимся
                if valid(cand) or g <= 0:
                    break
                g *= 0.7
                cand = bands + [Band(kind, float(fc), g, float(q))]
            if abs(g) < lim.g_step or not valid(cand):
                continue
            c_new = cost(cand)
            if c_new < cur_cost * 0.995:
                return cand, c_new
        return None

    def try_pair(r, Bw, bb, num, k_top: int = 24, span_oct: float = 1.0):
        """Пара «подъём + срез» рядом (+6 dB и −6.5 dB): по отдельности подъём нарушил бы потолок или бюджет, а в сумме
        суммарная АЧХ остаётся в пределах, и кривая ровнее. Усиления пары решаются совместно (МНК 2×2), потолок проверяется
        по СУММАРНОЙ АЧХ всех секций — так же, как раньше для одиночных."""
        peaks = np.where(is_peak)[0]
        free = num[peaks] ** 2 / (2 * bb[peaks])
        top = peaks[np.argsort(-free)[:k_top]]
        t_cur = total_db(bands)
        best = []
        lf = np.log2(fc_arr)
        for i in top:
            js = peaks[(np.abs(lf[peaks] - lf[i]) <= span_oct) & (peaks != i)]
            if js.size == 0:
                continue
            cij = B[js] @ Bw[i]
            det = bb[i] * bb[js] - cij ** 2
            ok = det > 1e-9 * bb[i] * bb[js]
            gi = np.where(ok, (num[i] * bb[js] - num[js] * cij) / np.where(ok, det, 1.0), 0.0)
            gj = np.where(ok, (num[js] * bb[i] - num[i] * cij) / np.where(ok, det, 1.0), 0.0)
            ok &= (gi * gj < 0)
            for sc in (1.0, 0.85, 0.7, 0.55):
                gi_c, gj_c = gi * sc, gj * sc
                # подъём ограничен временем затухания (ring_cap) и пределом DSP; срез — пределом DSP
                gi_c = np.where(gi_c > 0, np.minimum(gi_c, min(ring_cap[i], lim.g_max, pol.band_boost_max_db)), np.maximum(gi_c, lim.g_min))
                gj_c = np.where(gj_c > 0, np.minimum(gj_c, np.minimum(ring_cap[js], min(lim.g_max, pol.band_boost_max_db))), np.maximum(gj_c, lim.g_min))
                t_new = t_cur[None, :] + gi_c[:, None] * B[i][None, :] + gj_c[:, None] * B[js]
                ok_bl = (t_new <= BL[None, :] + 0.3).all(axis=1)
                red = (gi_c * num[i] + gj_c * num[js]
                       - 0.5 * (gi_c ** 2 * bb[i] + 2 * gi_c * gj_c * cij + gj_c ** 2 * bb[js]))
                good = ok & ok_bl & (np.abs(gi_c) >= lim.g_step) & (np.abs(gj_c) >= lim.g_step) & (red > 2e-4 * sse0)
                for jj in np.where(good)[0]:
                    best.append((float(red[jj]), int(i), int(js[jj]), float(gi_c[jj]), float(gj_c[jj])))
        best.sort(reverse=True)
        for _red, i, j, g1, g2 in best[:10]:
            cand = bands + [Band(keys[i][0], float(keys[i][1]), g1, float(keys[i][2])),
                            Band(keys[j][0], float(keys[j][1]), g2, float(keys[j][2]))]
            if not valid(cand):
                continue
            c_new = cost(cand)
            if c_new < cur_cost * 0.99:
                return cand, c_new
        return None

    for _ in range(nmax):
        r = e - total_db(bands)
        if float(np.abs(r[m_act]).max()) <= 0.6 * tol_db or len(bands) >= nmax:
            break
        wt = w * (1.0 + 6.0 * np.clip((np.abs(r) - 0.6 * tol_db) / (0.6 * tol_db), 0.0, 1.0))
        Bw = B * wt
        bb = np.einsum("ij,ij->i", Bw, B) + 1e-12
        num = Bw @ r
        one = try_single(r, wt, Bw, bb, num)
        pair = try_pair(r, Bw, bb, num) if (pol.pairs and len(bands) + 2 <= nmax) else None
        pick = None
        if one and pair:  # пара занимает две секции — берём её, только если она заметно лучше одиночной
            pick = pair if pair[1] < one[1] * 0.93 else one
        else:
            pick = one or pair
        if pick is None:
            break
        bands, cur_cost = pick

    def polish(bl):
        """Совместная непрерывная доводка f, gain, Q ВСЕХ секций (МНК с мягкими штрафами: потолок суммарной АЧХ, бюджеты мощности и
        хода, время затухания). Соседние секции взаимодействуют (Välimäki & Reiss, 2016, разд. 4.2), поэтому подбирать их
        по одной хуже, чем вместе. Результат принимается, только если он проходит жёсткую проверку valid() и снижает стоимость."""
        from scipy.optimize import least_squares

        n = len(bl)
        if n == 0:
            return bl
        ln2 = float(np.log(2.0))
        x0, lo, hi = [], [], []
        for b in bl:
            pk = b.kind == "peak"
            qc = float(q_max_at(b.freq * 1.19, pol)) if pk else b.q * 1.25
            x0 += [float(np.log(b.freq)), float(b.gain_db), float(np.log(b.q))]
            lo += [float(np.log(max(b.freq, 1.0))) - 0.25 * ln2, lim.g_min, float(np.log(0.3 if pk else b.q * 0.8))]
            hi += [float(np.log(b.freq)) + 0.25 * ln2, min(lim.g_max, pol.band_boost_max_db), float(np.log(max(qc, 0.31)))]
        x0 = np.clip(np.array(x0), np.array(lo), np.array(hi))
        sw = np.sqrt(w)
        pen_scale = float(np.sqrt(max(w.mean(), 0.05)))
        reg = 0.03 * float(np.sqrt(w.sum()))  # слабая регуляризация: не раздувать взаимно компенсирующие секции

        def unpack(x):
            return [Band(bl[i].kind, float(np.exp(x[3 * i])), float(x[3 * i + 1]), float(np.exp(x[3 * i + 2]))) for i in range(n)]

        def res(x):
            b2 = unpack(x)
            t = total_db(b2)
            r = e - t
            parts = [sw * r, sw * np.sqrt(10.0) * np.maximum(np.abs(r) - 0.8 * tol_db, 0.0),
                     8.0 * pen_scale * np.maximum(t - (BL + 0.1), 0.0)]
            pw_, ex_ = budgets(t)
            ring = [max(0.0, bb_.q * 10 ** (bb_.gain_db / 40) - q_boost_ring_limit(bb_.freq, pol.t60_max_s)) if (bb_.kind == "peak" and bb_.gain_db > 0) else 0.0
                    for bb_ in b2]
            parts.append(reg * np.array([b_.gain_db for b_ in b2]))
            parts.append(np.array([100.0 * max(pw_ - pol.power_budget_db, 0.0), 100.0 * max(ex_ - pol.exc_budget_db, 0.0)] + [20.0 * x_ for x_ in ring]))
            return np.concatenate(parts)

        try:
            sol = least_squares(res, x0, bounds=(np.array(lo), np.array(hi)), method="trf", max_nfev=25, x_scale=1.0, diff_step=1e-3)
        except Exception:  # noqa: BLE001
            return bl
        out_ = unpack(sol.x)
        if valid(out_) and cost(out_) < cur_cost * 0.995:
            return out_
        for k_ in (0.9, 0.8):  # потолок мог быть превышен на доли dB — слегка сжимаем подъёмы
            tr = [Band(b_.kind, b_.freq, b_.gain_db * (k_ if b_.gain_db > 0 else 1.0), b_.q) for b_ in out_]
            if valid(tr) and cost(tr) < cur_cost * 0.995:
                return tr
        return bl

    if pol.polish and len(bands) >= 2:
        pb = polish(bands)
        if pb is not bands:
            bands, cur_cost = pb, cost(pb)

    # покоординатная доводка f, Q, gain (только допустимые состояния)
    for _ in range(3):
        moved = False
        for i in range(len(bands)):
            b0 = bands[i]
            best_b, best_s = b0, cur_cost
            for df in (2 ** (-1 / 24), 1.0, 2 ** (1 / 24)):
                for dq in (1 / 1.15, 1.0, 1.15):
                    for dg in (-0.4, 0.0, 0.4):
                        if df == 1.0 and dq == 1.0 and dg == 0.0:
                            continue
                        nb = Band(b0.kind, float(np.clip(b0.freq * df, lim.f_min, lim.f_max)),
                                  float(np.clip(b0.gain_db + dg, lim.g_min, lim.g_max)), float(np.clip(b0.q * dq, 0.3, 15.0)))
                        trial = bands[:i] + [nb] + bands[i + 1:]
                        if not valid(trial):
                            continue
                        s_t = cost(trial)
                        if s_t < best_s - 1e-6:
                            best_b, best_s = nb, s_t
            if best_b is not b0:
                bands[i], cur_cost, moved = best_b, best_s, True
        if not moved:
            break

    def maxdev(bl):
        r = e - total_db(bl)
        r = r - float(np.average(r, weights=w))
        return float(np.abs(r[m_act]).max())

    # прюнинг: убираем секции, без которых допуск не ухудшается (меньше секций — устойчивее к смене точки прослушивания)
    if pol.prune and len(bands) > 1:
        md0 = maxdev(bands)
        for b0 in sorted(bands, key=lambda b: abs(b.gain_db)):
            trial = [b for b in bands if b is not b0]
            c_t = cost(trial)
            if c_t <= cur_cost + 0.004 * sse0 and maxdev(trial) <= max(md0 + 0.05, 0.8 * tol_db) and valid(trial):
                bands, cur_cost = trial, c_t

    # убираем пренебрежимо малые секции, переводим Q в тип DSP и квантуем
    out = []
    for b in bands:
        if abs(b.gain_db) < max(lim.g_step, pol.drop_db):
            continue
        out.append(quantize_band(Band(b.kind, b.freq, b.gain_db, q_from_rbj(b.q, b.gain_db, lim.q_type) if b.kind == "peak" else b.q), lim))
    out = [b for b in out if abs(b.gain_db) >= lim.g_step - 1e-9]

    def resp_of(bl):
        return _db(chain_response(bl, f, lim.fs, lim.q_type)) if bl else np.zeros_like(f)

    # квантование могло чуть нарушить потолок/бюджеты — срезаем подъёмы по 0.1 dB, пока всё не уложится (гарантия)
    for _ in range(200):
        t = resp_of(out)
        pw, ex = budgets(t)
        over_bl = float((t - BL).max())
        if (over_bl <= 0.3 and pw <= pol.power_budget_db + 0.05 and ex <= pol.exc_budget_db + 0.05) or not out:
            break
        pos = [i for i, b in enumerate(out) if b.gain_db > 0]
        if not pos:
            break
        if over_bl > 0.3:
            k = int(np.argmax(t - BL))
            j = max(pos, key=lambda i: out[i].gain_db * abs(band_response(out[i], f[k:k + 1], lim.fs, lim.q_type)[0]))
        else:
            j = max(pos, key=lambda i: out[i].gain_db * float(np.interp(np.log2(out[i].freq), np.log2(f), Wp)))
        out[j] = quantize_band(Band(out[j].kind, out[j].freq, out[j].gain_db - lim.g_step, out[j].q), lim)
        out = [b for b in out if abs(b.gain_db) >= lim.g_step - 1e-9]
    out.sort(key=lambda b: (b.gain_db, b.freq))  # срезы идут первыми: промежуточный уровень в каскаде DSP не выше необходимого
    stage_peak = 0.0
    if out:
        acc = np.zeros_like(f)
        for b_ in out:
            acc = acc + _db(band_response(b_, f, lim.fs, lim.q_type))
            stage_peak = max(stage_peak, float(acc.max()))
    resp_db = resp_of(out)
    pw, ex = budgets(resp_db)
    r_after = e - resp_db
    r_after = r_after - float(np.average(r_after, weights=w))
    info = {
        "rms_before": float(np.sqrt(np.average(e * e, weights=w))),
        "rms_after": float(np.sqrt(np.average(r_after * r_after, weights=w))),
        "level_db": off, "n": len(out), "max_boost_db": float(resp_db[w > 0.1].max()) if out else 0.0,
        "peak_db": chain_peak_db(out, lim), "l1_db": chain_l1_db(out, lim), "tol_db": tol_db, "resp_db": resp_db,
        "shift_db": float(level_shift_db), "eq_level_db": float(np.average(resp_db, weights=w)),
        "edges_hz": edges, "ignored_dips": dips, "power_gain_db": float(pw), "exc_gain_db": float(ex),
        "stage_peak_db": stage_peak, "max_band_boost_db": float(max([b.gain_db for b in out] + [0.0])),
    }
    info.update(_tolerance_report(f, e, resp_db, w, tol_db))
    return out, info


# ---------------------------------------------------------------- 31-полосный графический эквалайзер
ISO31 = (20, 25, 32, 40, 50, 63, 80, 100, 125, 160, 200, 250, 315, 400, 500, 630, 800, 1000, 1250, 1600, 2000, 2500, 3150,
         4000, 5000, 6300, 8000, 10000, 12500, 16000, 20000)  # 31.5 Гц округлено до целых герц (сетка DSP — целые Гц)
GEQ_Q = 1.0 / (2.0 * np.sinh(np.log(2.0) / 2.0 * (1.0 / 3.0)))  # RBJ-Q для полосы 1/3 октавы ≈ 4.32


def design_geq31(f, cur_db, want_db, weight, lim: DspLimits, max_boost_db: float = 6.0, boost_limit=None, tol_db: float = 1.5, level_shift_db: float = 0.0):
    """31 полоса 1/3 октавы: фиксированные ISO-частоты и Q (полоса 1/3 окт.), подбираются только усиления.

    Секции RBJ соседних полос перекрываются, поэтому усиления решаются совместно: ограниченный МНК по базису «1 dB на полосу»
    (RBJ почти линеен по усилению), затем 4 прохода уточнения по точному отклику цепочки. Полосы вне рабочей полосы канала
    (вес ≈ 0) не трогаем. Буст ограничен max_boost_db, срез — до g_min. Результат квантуется на сетку усиления DSP.
    """
    from scipy.optimize import lsq_linear

    f = np.asarray(f, float)
    w = np.asarray(weight, float)
    if float(w.sum()) <= 0:
        return [], {"rms_before": 0.0, "rms_after": 0.0, "level_db": 0.0, "n": 0}
    e0 = np.asarray(want_db, float) - np.asarray(cur_db, float)
    off = float(np.average(e0, weights=w))
    e = e0 - off - level_shift_db
    centers = [c for c in ISO31 if lim.f_min <= c <= min(lim.f_max, lim.fs / 2 * 0.9)]
    # полосы, лежащие в рабочей области (в пределах ±1/3 окт. от неё)
    act = f[w > 0.25]
    f_lo, f_hi = float(act[0]) / 1.26, float(act[-1]) * 1.26
    centers = [c for c in centers if f_lo <= c <= f_hi]
    if not centers:
        return [], {"rms_before": 0.0, "rms_after": 0.0, "level_db": off, "n": 0}
    qrbj = float(GEQ_Q)
    B = np.array([_db(band_response(Band("peak", c, 1.0, qrbj), f, lim.fs, "rbj")) for c in centers]).T  # (nf, nb)
    sw = np.sqrt(w)[:, None]
    # лёгкая регуляризация: гасит соседние «пилы» +/-, не влияя на гладкий результат
    lam = 0.02
    A = np.vstack([B * sw, lam * np.eye(len(centers))])
    y = np.concatenate([e * sw[:, 0], np.zeros(len(centers))])
    def mk(gains):
        return [Band("peak", float(c), float(x), qrbj) for c, x in zip(centers, gains)]

    def err(gains):
        t = _db(chain_response(mk(gains), f, lim.fs, "rbj"))
        return e - t

    BL = np.full_like(f, max_boost_db) if boost_limit is None else np.asarray(boost_limit, float)
    capc = np.interp(np.log2(centers), np.log2(f), BL)
    ub = capc.copy()
    for _try in range(8):  # соседние полосы суммируются: снижаем верхнюю границу, пока суммарный буст не уложится в потолок
        g = lsq_linear(A, y, bounds=(lim.g_min, ub)).x
        for _ in range(4):  # уточнение по точному отклику (нелинейность RBJ при больших усилениях)
            r = err(g)
            dg = lsq_linear(A, np.concatenate([r * sw[:, 0], -lam * g]), bounds=(lim.g_min - g, ub - g)).x
            g = g + dg
        g = np.clip(np.round(g / lim.g_step) * lim.g_step, lim.g_min, ub)
        over = float((_db(chain_response(mk(g), f, lim.fs, "rbj")) - BL).max())
        if over <= 0.3:
            break
        ub = np.maximum(0.0, ub - max(0.5, over * 0.8))
    # после квантования — подстройка по одной полосе шагом g_step (2 прохода) без превышения потолка
    cur = float(np.sum(w * err(g) ** 2))
    for _ in range(2):
        for i in range(len(g)):
            for d in (-lim.g_step, lim.g_step):
                t = g.copy()
                t[i] = np.clip(t[i] + d, lim.g_min, ub[i])
                if float((_db(chain_response(mk(t), f, lim.fs, "rbj")) - BL).max()) > 0.3:
                    continue
                sc = float(np.sum(w * err(t) ** 2))
                if sc < cur - 1e-9:
                    g, cur = t, sc
    out = []
    for c, x in zip(centers, g):
        if abs(x) < lim.g_step - 1e-9:
            continue
        out.append(quantize_band(Band("peak", float(c), float(x), q_from_rbj(qrbj, float(x), lim.q_type)), lim))
    resp = _db(chain_response(out, f, lim.fs, lim.q_type)) if out else np.zeros_like(f)
    r = e - resp
    info = {
        "rms_before": float(np.sqrt(np.average(e * e, weights=w))),
        "rms_after": float(np.sqrt(np.average(r * r, weights=w))),
        "level_db": off, "n": len(out), "max_boost_db": float(resp[w > 0.1].max()),
        "peak_db": chain_peak_db(out, lim), "tol_db": tol_db, "resp_db": resp, "mode": "graphic31", "shift_db": float(level_shift_db),
        "eq_level_db": float(np.average(resp, weights=w)),
    }
    info.update(_tolerance_report(f, e, resp, w, tol_db))
    return out, info


SHIFTS = (0.0, 1.5, 3.0, 4.5, 6.0, 8.0, 10.0)


def design(f, cur_db, want_db, weight, lim: DspLimits, mode: str = "parametric", max_boost_db: float = 6.0, boost_limit=None,
           tol_db: float = 1.5, auto_shift: bool = True, max_shift_db: float = 10.0, xo_db=None, policy: EqPolicy | None = None, level_weight=None):
    """Единая точка входа: режим «parametric» (до lim.bands секций) или «graphic31».

    auto_shift: если при нулевом сдвиге уровня допуск ±tol_db не достигнут, канал опускается целиком (3–10 dB) — вместо подъёма
    провалов режутся пики. Берётся наименьший сдвиг, при котором допуск выполнен; иначе — сдвиг с наименьшим максимальным отклонением.
    Сдвиг уровня компенсируется общим каскадом gain (уровни каналов считаются по уже эквализованным АЧХ), см. info["eq_level_db"].
    """
    best = None
    for sh in (SHIFTS if auto_shift else (0.0,)):
        if sh > max_shift_db + 1e-9:
            break
        if mode == "graphic31":
            lim2 = DspLimits(**{**lim.__dict__, "bands": max(lim.bands, 31)})
            r = design_geq31(f, cur_db, want_db, weight, lim2, max_boost_db, boost_limit, tol_db, sh)
        else:
            r = design_eq(f, cur_db, want_db, weight, lim, max_boost_db, None, boost_limit, tol_db, sh, xo_db, policy, level_weight)
        if best is None or r[1]["max_dev_db"] < best[1]["max_dev_db"] - 0.05:
            best = r
        if r[1]["within_tol"]:
            best = r
            break
    return best
