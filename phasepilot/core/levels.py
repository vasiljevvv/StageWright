"""Уровни каналов: целевая кривая, замеры MMM и расчёт gain «по самому тихому излучателю».

Принцип. Для каждого канала берётся уровень его АЧХ в рабочей полосе (между частотами среза фильтров),
отсчитанный от целевой кривой: e = 10·lg среднее(10^((L − T)/10)) — мощностное среднее, устойчивое к узким провалам.
Самый тихий (относительно цели) излучатель остаётся без изменений, остальные уменьшаются до него:
gain = e_min − e ≤ 0. Усиления нет — запас по громкости не расходуется.
Rear fill ставится на заданный сдвиг ниже фронта (rear_offset_db) и участвует в выборе самого тихого по этому правилу.

Фазу и время прихода MMM не даёт (усреднение по позициям размазывает их), поэтому здесь используется только амплитуда.
"""
from __future__ import annotations

import numpy as np

from .rew_io import RewFormatError, _parse_line

LO_OPEN = 30.0  # нижняя граница полосы канала без ВЧ-фильтра, Hz
HI_OPEN = 16000.0  # верхняя граница полосы канала без НЧ-фильтра, Hz


def read_target(path: str):
    """Целевая кривая: текст «частота, dB» (комментарии *, #, ;). Возвращает (f, dB), отсортированные по частоте."""
    rows = []
    try:
        with open(path, "r", encoding="utf-8-sig", errors="replace") as fh:
            for line in fh:
                s = line.strip()
                if not s or s[0] in "*#;":
                    continue
                v = _parse_line(s)
                if v is not None and len(v) >= 2 and v[0] > 0:
                    rows.append(v[:2])
    except OSError as e:
        raise RewFormatError(f"Целевая кривая: {e}") from e
    if len(rows) < 5:
        raise RewFormatError("Целевая кривая: нужен текстовый файл с парами «частота, dB» (не менее 5 точек).")
    a = np.asarray(rows, dtype=float)
    a = a[np.isfinite(a).all(axis=1)]
    a = a[np.argsort(a[:, 0])]
    _, u = np.unique(a[:, 0], return_index=True)
    a = a[u]
    return a[:, 0], a[:, 1]


def target_on_grid(grid, target):
    """Целевая кривая (dB) на сетке grid; вне заданного диапазона — значения крайних точек."""
    if target is None:
        return np.zeros_like(grid, dtype=float)
    tf, td = target
    return np.interp(np.log(grid), np.log(tf), td)


def channel_band(ch):
    lo = ch.hp.freq if ch.hp.active else LO_OPEN
    hi = ch.lp.freq if ch.lp.active else HI_OPEN
    if hi <= lo * 1.15:  # вырожденная полоса — расширяем
        lo, hi = lo / 1.2, hi * 1.2
    return float(lo), float(hi)


def band_level_db(f, mag, t_db, lo, hi) -> float:
    """Мощностное среднее (L − T) в полосе [lo, hi], dB. Сетка логарифмическая, поэтому среднее арифметическое равномерно по октавам."""
    m = (f >= lo) & (f <= hi)
    if m.sum() < 3:
        raise ValueError("слишком узкая полоса для оценки уровня")
    d = 20 * np.log10(np.maximum(mag[m], 1e-12)) - t_db[m]
    return float(10 * np.log10(np.mean(10 ** (d / 10.0))))


def compute_gains(chs, level_resps, sources, s, target=None):
    """chs — включённые каналы; level_resps — отклики для оценки уровня (GridResponse); sources — 'mmm'/'fixed' по каналам.

    Возвращает (список словарей по каналам, список предупреждений).
    """
    f = level_resps[0].f
    t_db = target_on_grid(f, target)
    warns = []
    e, band = [], []
    for c, r in zip(chs, level_resps):
        lo, hi = channel_band(c)
        try:
            e.append(band_level_db(f, r.mag, t_db, lo, hi))
        except ValueError:
            raise ValueError(f"Канал «{c.name}»: слишком узкая рабочая полоса для оценки уровня.") from None
        band.append((lo, hi))
    rear = [c.driver == "rear_fill" for c in chs]
    # приведённый уровень: для тыла вычитаем желаемый сдвиг (тыл должен быть на rear_offset_db ниже фронта)
    n = [ei - (s.rear_offset_db if rf else 0.0) for ei, rf in zip(e, rear)]
    ref = min(n)
    quiet = chs[int(np.argmin(n))].name
    step = max(float(s.gain_step_db), 0.0)
    out = []
    for k, c in enumerate(chs):
        g = ref - n[k]
        if step > 0:
            g = round(g / step) * step
        if g < -s.gain_max_cut_db:
            warns.append(f"«{c.name}»: нужное снижение {g:.1f} dB больше допустимых {s.gain_max_cut_db:.0f} dB — проверьте уровни замеров.")
            g = -float(s.gain_max_cut_db)
        out.append({
            "name": c.name, "gain_db": round(float(g), 3), "level_db": round(float(e[k]), 2),
            "band": [band[k][0], band[k][1]], "source": sources[k], "rear": bool(rear[k]),
        })
    if any(x == "fixed" for x in sources):
        names = ", ".join(c.name for c, x in zip(chs, sources) if x == "fixed")
        warns.append("Уровень рассчитан по замеру в одной точке (нет замера MMM): " + names +
                     ". В одной точке мешают интерференционные провалы — для уровней надёжнее MMM.")
    if target is None:
        warns.append("Целевая кривая не задана — уровни выравниваются по плоской АЧХ в рабочих полосах.")
    return out, warns, quiet


# ---------------------------------------------------------------------------
# Второй проход: gain так, чтобы СУММА каналов лежала на целевой кривой
# ---------------------------------------------------------------------------
FIT_LO, FIT_HI = 30.0, 16000.0  # полоса, в которой сумма сравнивается с целью, Hz
FIT_RES_DB = 0.1  # разрешение поиска, dB
FIT_RANGE_DB = 18.0  # на сколько dB можно сдвигать канал относительно первого прохода


def _smooth_power_db(f, s, ppo_span=8):
    """1/6 окт. скользящее мощностное среднее суммы, dB (сетка логарифмическая, ~48 точек на октаву)."""
    p = np.abs(s) ** 2
    k = np.ones(ppo_span) / ppo_span
    ps = np.convolve(np.pad(p, (ppo_span // 2, ppo_span - ppo_span // 2 - 1), mode="edge"), k, mode="valid")
    return 10 * np.log10(np.maximum(ps, 1e-24))


def fit_sum_to_target(f, chs, H, M, target_db, s, raw_level_db, g_prev):
    """Подбирает gain каналов так, чтобы сумма фронтальных каналов каждой стороны следовала целевой кривой.

    f — сетка; chs — включённые каналы; H — комплексные отклики после настройки DSP и после gain первого прохода;
    M — амплитуды MMM (после gain первого прохода) или None по каналам: амплитуда суммы берётся из MMM
    (усреднение по позициям), фаза — из свипа в точке прослушивания; raw_level_db — уровень каналов в полосе относительно
    цели без gain (из первого прохода); g_prev — gain первого прохода, dB.

    Уровень цели задаёт самый тихий фронтальный излучатель: после подбора все gain сдвигаются так, чтобы наибольший был 0 dB
    (усиления нет). Rear fill ставится на rear_offset_db ниже суммы фронта. Возвращает (gain_total, info), где gain_total —
    итоговый gain каждого канала относительно НЕЗАМЕРЕННОГО уровня (то есть g_prev + Δ).
    """
    n = len(chs)
    rear = [c.driver == "rear_fill" for c in chs]
    front = [k for k in range(n) if not rear[k]]
    Hm = []
    for k in range(n):
        if M[k] is not None:
            Hm.append(np.maximum(M[k], 1e-12) * np.exp(1j * np.angle(H[k])))
        else:
            Hm.append(H[k])
    sides = []
    for side in ("L", "R"):
        ks = [k for k in front if chs[k].side in (side, "C")]
        if ks:
            sides.append(ks)
    if not sides:
        raise ValueError("нет фронтальных каналов для подгонки суммы")
    m = (f >= FIT_LO) & (f <= FIT_HI)
    w = np.ones(int(m.sum()))
    T = target_db[m]
    step = max(float(s.gain_step_db), 0.0)

    def cost(delta, detail=False):
        a = 10 ** (np.asarray(delta) / 20.0)
        devs = []
        for ks in sides:
            S = sum(a[k] * Hm[k][m] for k in ks)
            devs.append(_smooth_power_db(f[m], S) - T)
        d = np.concatenate(devs)
        o = float(np.average(d, weights=np.tile(w, len(sides))))
        e = d - o
        c = float(np.mean(e ** 2))
        if detail:
            return c, o, [float(np.sqrt(np.mean((x - o) ** 2))) for x in devs]
        return c

    gp = np.asarray(g_prev, float)
    delta = np.zeros(n)
    c0, o0, rms0 = cost(delta, True)
    # покоординатный спуск: крупный шаг по всему диапазону, затем всё мельче вокруг текущего значения
    for res, span in ((1.0, FIT_RANGE_DB), (0.3, 1.5), (FIT_RES_DB, 0.5)):
        for _ in range(8):
            improved = False
            for k in front:
                best = cost(delta)
                cur = delta[k]
                for d in np.arange(-span, span + 1e-9, res):
                    v = cur + d
                    if abs(v) > FIT_RANGE_DB:
                        continue
                    t = delta.copy()
                    t[k] = v
                    cc = cost(t)
                    if cc < best - 1e-6:
                        best, delta, improved = cc, t, True
            if not improved:
                break
    # якорь: самый тихий фронтальный излучатель задаёт уровень — наибольший gain = 0 dB
    G = gp + delta
    G = G - max(G[k] for k in front)
    # квантование к шагу DSP и доводка на сетке DSP (gain ≤ 0)
    if step > 0:
        G = np.round(G / step) * step
        for _ in range(4):
            moved = False
            for k in front:
                cur = cost(G - gp)
                for d in (-step, step):
                    t = G.copy()
                    t[k] = min(G[k] + d, 0.0)
                    cc = cost(t - gp)
                    if cc < cur - 1e-6:
                        G, cur, moved = t, cc, True
            if not moved:
                break
        top = max(G[k] for k in front)
        G = G - top  # снова якорь (кратно шагу, т.к. все значения кратны шагу)
    dt = G - gp
    # оффсет «итогового уровня цели» относительно сырых замеров (после якоря)
    c2, o2, rms2 = cost(dt, True)
    # rear fill: на rear_offset_db ниже суммы фронта в его полосе
    for k in range(n):
        if rear[k]:
            g = o2 + float(s.rear_offset_db) - float(raw_level_db[k])
            G[k] = min(g, 0.0)
            if step > 0:
                G[k] = round(G[k] / step) * step
    G = np.clip(G, -float(s.gain_max_cut_db), 0.0)
    warns = []
    for k in range(n):
        if rear[k]:
            g = o2 + float(s.rear_offset_db) - float(raw_level_db[k])
            if g > 0.25:
                warns.append(f"«{chs[k].name}»: тыл тише нужного уровня на {g:.1f} dB — gain ограничен 0 dB (усиления нет).")
    info = {"rms_before_db": float(np.sqrt(c0)), "rms_after_db": float(np.sqrt(c2)),
            "rms_by_side_after": rms2, "offset_db": float(o2)}
    return G, info, warns
