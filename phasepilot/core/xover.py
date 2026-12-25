"""Подбор цифровых кроссоверов (HPF/LPF) по желаемому АКУСТИЧЕСКОМУ кроссоверу с учётом естественных спадов излучателя.

Идея. Пользователь задаёт, что должно получиться на выходе излучателя (например, LR 24 dB/oct на 3000 Hz). Излучатель уже
имеет собственные спады (резонанс подвеса у НЧ, верхний срез у СЧ и т. д.). Цифровой фильтр нужно подобрать так, чтобы
АЧХ «излучатель × цифровой фильтр» повторила желаемый акустический срез: естественный спад «вычитается» из задачи.
Перебираются тип (Butterworth / Linkwitz-Riley / Bessel), наклон 6…48 dB/oct и частота (целые Hz) вокруг желаемой;
критерий — среднеквадратичное отклонение (dB) на ±2 октавах от кроссовера, уровень полосы подгоняется свободно.
"""
from __future__ import annotations

import numpy as np

from .dsp import filter_response
from .model import FilterSpec

SLOPE_CHOICES = (6, 12, 18, 24, 30, 36, 42, 48)
WIN_OCT = 1.5  # полуширина окна подгонки вокруг кроссовера, окт.
SWITCH_DB = 0.5  # на сколько dB (rms) кандидат должен быть лучше желаемого фильтра, чтобы заменить его


def smooth_db(f, mag, frac: float = 6.0):
    """Сглаживание АЧХ в 1/frac октавы по мощности (сетка логарифмическая). Возвращает dB."""
    f = np.asarray(f, float)
    ppo = (len(f) - 1) / np.log2(f[-1] / f[0])
    n = max(1, int(round(ppo / frac)))
    p = np.maximum(np.asarray(mag, float), 1e-12) ** 2
    pad = np.pad(p, (n // 2, n - n // 2 - 1), mode="edge")
    ps = np.convolve(pad, np.ones(n) / n, mode="valid")
    return 10 * np.log10(np.maximum(ps, 1e-24))


def _db(h):
    return 20 * np.log10(np.maximum(np.abs(h), 1e-12))


def desired_db(f, spec_hp: FilterSpec, spec_lp: FilterSpec):
    d = np.zeros(len(f))
    for sp, hp in ((spec_hp, True), (spec_lp, False)):
        if sp.active:
            d = d + _db(filter_response(f, sp.kind, sp.slope, sp.freq, hp))
    return d


ZONE_K = 0.6  # вес ошибки спада в зоне ±1 окт. при выборе фильтра


def _candidates(des: FilterSpec, types, slopes=SLOPE_CHOICES):
    for kind in types:
        for sl in slopes:
            if kind == "linkwitz_riley" and sl % 12:
                continue  # LR бывает только чётных порядков (12, 24, 36, 48)
            yield kind, sl


def _fit_one(f, nat_db, target_db, des: FilterSpec, highpass: bool, types, fmin, fmax, other_des_db):
    """Подбор одного фильтра. Возвращает (FilterSpec|None, rms_dB, rms_без_фильтра)."""
    fx = des.freq
    m = (f >= fx * 2 ** -WIN_OCT) & (f <= fx * 2 ** WIN_OCT)
    if m.sum() < 8:
        return FilterSpec(des.kind, des.freq, des.slope), 0.0, 0.0
    ff = f[m]
    x = np.log2(ff / fx) / WIN_OCT
    w = np.cos(0.5 * np.pi * np.clip(x, -1, 1)) ** 2 + 1e-3
    want = target_db[m] + desired_db(ff, des if highpass else FilterSpec(), FilterSpec() if highpass else des) + other_des_db[m]
    cur = nat_db[m]

    sw = np.sqrt(w)[:, None]
    X = np.stack([np.ones_like(x), x], axis=1)

    def rms(dig):
        e = cur + dig - want
        # уровень И общий наклон свободны: форму АЧХ вдали от кроссовера правит EQ, фильтр отвечает только за крутизну/частоту среза
        coef = np.linalg.lstsq(X * sw, e * sw[:, 0], rcond=None)[0]
        e = e - X @ coef
        return float(np.sqrt(np.average(e * e, weights=w)))

    # Точность СПАДА в зоне ±1 октава: уровень полосы пропускания свободен (по её дальней части), наклон — нет.
    # Свободный наклон в rms() выше «съедает» ошибку крутизны; этот член не даёт выбрать фильтр с неверным спадом.
    far_pass = ((x >= 0.4) if highpass else (x <= -0.4)).astype(float) + 1e-6
    w_zone = np.where(np.abs(x) <= 1.0 / WIN_OCT, 1.0, 0.0) + 1e-6

    def zone_rms(dig):
        e = cur + dig - want
        e = e - float(np.average(e, weights=far_pass))
        return float(np.sqrt(np.average(e * e, weights=w_zone)))

    base = rms(np.zeros_like(ff))
    best = (None, 1e9)
    freqs = sorted({float(np.clip(round(fx * 2 ** (k / 12.0)), fmin, fmax)) for k in range(-12, 13)}
                   | {float(np.clip(round(fx * 2 ** (k / 48.0)), fmin, fmax)) for k in range(-12, 13)})
    # Желаемый фильтр «как задан» — точка отсчёта. Другой кандидат выбирается, только если он заметно (> SWITCH_DB) лучше:
    # иначе шум/гребёнка замера у кроссовера подменяла бы осознанный выбор пользователя случайным.
    default = (des.kind, int(des.slope), float(round(fx)))
    r_def = rms(_db(filter_response(ff, des.kind, des.slope, float(round(fx)), highpass))) + ZONE_K * zone_rms(_db(filter_response(ff, des.kind, des.slope, float(round(fx)), highpass)))
    cands = [(None, rms(np.zeros_like(ff)) + ZONE_K * zone_rms(np.zeros_like(ff)) + 0.25)]  # «без цифрового фильтра» — естественный спад уже достаточен
    for kind, sl in _candidates(des, types):
        for fd in freqs:
            dig = _db(filter_response(ff, kind, sl, fd, highpass))
            pen = (0.0 if kind == des.kind else 0.25) + 0.05 * abs(sl - des.slope) / 6.0 + 0.6 * abs(np.log2(fd / fx))
            cands.append(((kind, sl, fd), rms(dig) + ZONE_K * zone_rms(dig) + pen))
    cands.sort(key=lambda c: c[1])
    sel, score = cands[0]
    if score + SWITCH_DB >= r_def:
        sel = default  # выигрыш мал — оставляем желаемый фильтр как есть
    if sel is None:
        return None, base, base
    kind, sl, fd = sel
    dig = _db(filter_response(ff, kind, sl, fd, highpass))
    return FilterSpec(kind, float(fd), int(sl)), rms(dig), base


def design_crossovers(f, nat_db, target_db, ch, settings):
    """Цифровые HPF/LPF канала. nat_db — сглаженная АЧХ излучателя (dB, без фильтров), target_db — целевая форма (dB).

    Возвращает dict: hp, lp (FilterSpec; kind='none' если не нужен), rms_hp, rms_lp (остаточное отклонение, dB),
    base_hp, base_lp (отклонение без цифрового фильтра), notes.
    """
    types = tuple(getattr(settings, "xo_types", ("butterworth", "linkwitz_riley", "bessel")))
    f = np.asarray(f, float)
    out = {"hp": FilterSpec(), "lp": FilterSpec(), "rms_hp": None, "rms_lp": None, "base_hp": None, "base_lp": None, "notes": []}
    zero = np.zeros(len(f))
    # другой срез влияет на «желаемое» только вдали от кроссовера; для окна ±2 окт. учитываем его, чтобы узкая полоса не мешала
    for key, des, hp, other in (("hp", ch.xo_hp, True, ch.xo_lp), ("lp", ch.xo_lp, False, ch.xo_hp)):
        if not des.active:
            continue
        o_db = desired_db(f, FilterSpec(), other) if hp else desired_db(f, other, FilterSpec())
        spec, r, b = _fit_one(f, nat_db, target_db, des, hp, types, settings.peq_f_min, settings.peq_f_max, o_db)
        out[key] = spec if spec is not None else FilterSpec()
        out["rms_" + key], out["base_" + key] = r, b
        if r > 3.0:
            out["notes"].append(
                f"{'HPF' if hp else 'LPF'} {des.freq:.0f} Hz: желаемый акустический срез не достигается (остаток {r:.1f} dB rms) — "
                "естественная АЧХ излучателя в этой области слишком далека от желаемой."
            )
    return out
