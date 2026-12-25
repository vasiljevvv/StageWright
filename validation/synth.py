"""Независимый генератор синтетических замеров с известной истиной (для Монте-Карло проверки ядра).

Принципиально НЕ использует демо-генератор phasepilot.core.demo и подбирался без оглядки на параметры
оптимизатора: драйверы — случайные минимально-фазовые отклики (естественные ВЧ/НЧ срезы, резонансы,
наклон), электрические фильтры — из filter_response, шум зависит от запаса сигнал/шум в каждой точке,
полоса экспорта и «дыры» случайны. Состояние DSP при замере (задержка, полярность, rotation) случайно,
известно программе и вычитается ею.
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field

import numpy as np

if "phasepilot" not in sys.modules:
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from phasepilot.core.dsp import A10D_F0, A10D_Q, A10D_T, filter_response, rotation_phase  # noqa: E402
from phasepilot.core.model import Channel, FilterSpec, Project, Settings  # noqa: E402
from phasepilot.core.rew_io import Measurement, estimate_snr_db, make_grid  # noqa: E402

C = 343.0


def _biquad_hp(f, f0, q):
    s = 1j * f / f0
    return s * s / (s * s + s / q + 1.0)


def _biquad_lp(f, f0, q):
    s = 1j * f / f0
    return 1.0 / (s * s + s / q + 1.0)


def _peak(f, f0, q, gain_db):
    a = 10 ** (gain_db / 40.0)
    s = 1j * f / f0
    return (s * s + s * a / q + 1.0) / (s * s + s / (a * q) + 1.0)


def make_driver(rng, kind):
    """Параметры случайного драйвера; возвращает функцию f -> комплексный минимально-фазовый отклик (без задержки)."""
    fs_rng = {
        "tweeter": (500, 2000), "midrange": (80, 400), "midbass": (40, 150), "woofer": (25, 80),
        "subwoofer": (18, 35), "rear_fill": (60, 200),
    }[kind]
    fu_rng = {
        "tweeter": (20000, 40000), "midrange": (5000, 14000), "midbass": (3000, 8000), "woofer": (800, 3000),
        "subwoofer": (150, 600), "rear_fill": (6000, 16000),
    }[kind]
    fs = np.exp(rng.uniform(*np.log(fs_rng)))
    fu = np.exp(rng.uniform(*np.log(fu_rng)))
    comps = [("hp", fs, rng.uniform(0.5, 1.2)), ("lp", fu, rng.uniform(0.5, 1.1))]
    if rng.random() < 0.5:  # третий порядок: закрытый ящик + ещё полюс
        comps.append(("hp", fs * rng.uniform(0.5, 1.0), 0.7))
    lo, hi = max(fs, 20.0), min(fu, 18000.0)
    for _ in range(rng.integers(0, 4)):
        if hi > lo * 1.5:
            comps.append(("pk", float(np.exp(rng.uniform(np.log(lo), np.log(hi)))), rng.uniform(1.0, 8.0), rng.uniform(-6.0, 6.0)))
    tilt = rng.uniform(-1.5, 1.5)

    def resp(f):
        h = np.ones_like(f, dtype=complex)
        for c in comps:
            if c[0] == "hp":
                h = h * _biquad_hp(f, c[1], c[2])
            elif c[0] == "lp":
                h = h * _biquad_lp(f, c[1], c[2])
            else:
                h = h * _peak(f, c[1], c[2], c[3])
        return h * 10 ** (tilt * np.log2(np.maximum(f, 1.0) / 1000.0) / 20.0 * 0.3)

    return resp


@dataclass
class Spec:
    topology: str = "2way"  # 2way | 3way
    rear: bool = True
    sub: bool = True
    noise_floor_db: tuple = (50.0, 75.0)  # запас шума относительно пика
    band_lo: tuple = (2.0, 20.0, 40.0)
    band_hi: tuple = (10000.0, 16000.0, 20000.0)
    gaps: bool = True
    base_dsp: bool = True
    model_err: float = 0.0  # относительная ошибка параметров rotation (истина vs модель)
    mirror: bool = True  # одинаковые динамики слева и справа (разные только положение, полярность проводки, уровень)
    hidden_phase: bool = False  # класс B: скрытый акустический сдвиг фазы
    ppo: int = 48
    scene: float = 0.7
    one_side: bool = False
    jitter_ms: float = 0.0  # повторяемость опоры времени между замерами
    max_inv: float = 0.25
    filt_kinds: tuple = ("linkwitz_riley", "butterworth")
    coherent: bool = True  # только семейства, у которых равный приход = когерентное сложение (истина известна)


@dataclass
class Scenario:
    project: Project
    meas: list
    truth: dict = field(default_factory=dict)
    seed: int = 0


def _rand_filter(rng, kinds, fc, hp, coherent=True):
    kind = rng.choice(kinds)
    if kind == "bessel":
        slopes = (12, 18, 24)
    elif kind == "butterworth" and not coherent:
        slopes = (12, 18, 24, 30, 36, 48)  # нечётные порядки: на кроссовере квадратура, нужна задержка/rotation
    else:
        slopes = (12, 24, 36, 48)  # ЛР любого порядка и чётный Баттерворт: при равном приходе когерентны (±полярность)
    return FilterSpec(str(kind), float(fc), int(rng.choice(slopes)))


def make_scenario(seed: int, spec: Spec = None, clean: bool = False, variant: int = 0) -> Scenario:
    spec = spec or Spec()
    rng = np.random.default_rng(seed)
    rng_n = np.random.default_rng(seed + 99991 + 7919 * variant)
    rng_b = np.random.default_rng(seed + 55555 + 104729 * variant)  # состояния DSP при замере  # шум, полоса, дыры, повторяемость — отдельный поток
    # ---- система ----
    chans, tau, inv, hidden = [], [], [], []
    xo_hi = float(np.exp(rng.uniform(np.log(2200), np.log(4500))))
    xo_lo = float(np.exp(rng.uniform(np.log(220), np.log(480))))
    sub_xo = float(np.exp(rng.uniform(np.log(60), np.log(90))))
    kind_ts = str(rng.choice(spec.filt_kinds))
    sides = ("L",) if spec.one_side else ("L", "R")
    base_dist = {"tweeter": 0.9, "midrange": 1.0, "midbass": 1.0, "woofer": 1.1, "rear_fill": 1.7, "subwoofer": 2.2}
    side_off = {"L": rng.uniform(0.0, 0.1), "R": rng.uniform(0.15, 0.5)}  # водительское место: левый ближе
    for side in sides:
        if spec.topology == "2way":
            drv = [("tweeter", xo_hi, None), ("midbass", None, xo_hi)]
        else:
            drv = [("tweeter", xo_hi, None), ("midrange", xo_lo, xo_hi), ("woofer", None, xo_lo)]
        # drv: (тип, HP частота, LP частота)  — для 'tweeter' HP=xo_hi; для нижних LP
        cfg = []
        if spec.topology == "2way":
            cfg = [("tweeter", xo_hi, None), ("midbass", 70.0, xo_hi)]
        else:
            cfg = [("tweeter", xo_hi, None), ("midrange", xo_lo, xo_hi), ("woofer", 70.0, xo_lo)]
        for kind, hp, lp in cfg:
            fhp = _rand_filter(rng, spec.filt_kinds, hp, True, spec.coherent) if hp else FilterSpec()
            flp = _rand_filter(rng, spec.filt_kinds, lp, False, spec.coherent) if lp else FilterSpec()
            # согласованные типы на кроссовере: берём одинаковые тип/наклон у соседей
            chans.append(Channel(f"{kind}_{side}", side, kind, hp=fhp, lp=flp))
        if spec.rear:
            chans.append(Channel(f"rear_{side}", side, "rear_fill",
                                 hp=FilterSpec("butterworth", 150.0, 12), lp=FilterSpec("butterworth", 5000.0, 12)))
    if spec.sub:  # один общий сабвуфер (side "C"); системы с двумя сабвуферами не поддерживаются
        chans.append(Channel("sub_C", "C", "subwoofer", lp=_rand_filter(rng, ("linkwitz_riley",), sub_xo, False)))
    # привести пары кроссовера к одной семье фильтров (как в реальной настройке)
    for side in sides:
        mem = [c for c in chans if c.side == side and c.driver != "rear_fill"]
        mem.sort(key=lambda c: -(c.hp.freq if c.hp.active else 0))
        for a, b in zip(mem[:-1], mem[1:]):  # a — выше по частоте (HP), b — ниже (LP)
            if a.hp.active and b.lp.active:
                b.lp = FilterSpec(a.hp.kind, a.hp.freq * float(np.exp(rng.normal(0, 0.01))), a.hp.slope)
    import copy as _cp

    sub_c = [c for c in chans if c.driver == "subwoofer"]
    if sub_c:  # LP сабвуфера согласован с HP нижнего излучателя фронта
        low = [c for c in chans if c.side == "L" and c.driver in ("midbass", "woofer")][0]
        sub_c[0].lp = FilterSpec(low.hp.kind, low.hp.freq, low.hp.slope)
    for c in chans:  # L/R симметричные фильтры (как в реальной настройке)
        if c.side == "R":
            for c2 in chans:
                if c2.side == "L" and c2.driver == c.driver:
                    c.hp, c.lp = _cp.copy(c2.hp), _cp.copy(c2.lp)
    # ---- геометрия, инверсии, состояния DSP ----
    for c in chans:
        d = base_dist[c.driver] + side_off.get(c.side, 0.0) + rng.normal(0, 0.12)
        tau.append(max(0.25, d) / C)
        inv.append(int(rng.random() < spec.max_inv))
        hidden.append(None)
    L0 = rng.uniform(-0.3e-3, 1.5e-3)
    for c in chans:
        if spec.base_dsp and rng_b.random() < 0.6:
            c.base_delay_ms = float(np.round(rng_b.uniform(0, 12.0) / 0.02) * 0.02) if rng_b.random() < 0.8 else 0.0
            c.base_pol = int(rng_b.random() < 0.25)
            c.base_rot = float(6 * rng_b.integers(0, 60)) if rng_b.random() < 0.6 else 0.0
    # ---- замер ----
    flo = float(rng_n.choice(spec.band_lo))
    fhi = float(rng_n.choice(spec.band_hi))
    if clean:
        flo, fhi = 2.0, 20000.0
    f = make_grid(flo, fhi, spec.ppo)
    fh = make_grid(2.0, 24000.0, 96)  # точная ось для «истинных» откликов
    meas, truth_fn = [], []
    drv_cache = {}
    pr = (A10D_F0 * (1 + rng.normal(0, spec.model_err)), A10D_T * (1 + rng.normal(0, spec.model_err)),
          A10D_Q * (1 + rng.normal(0, spec.model_err)))

    for k, c in enumerate(chans):
        if spec.mirror and c.driver in drv_cache:  # одинаковые динамики слева и справа
            drvf, hid_p, lvl0 = drv_cache[c.driver]
            lvl = lvl0 * 10 ** (rng.normal(0, 0.3) / 20)
        else:
            drvf = make_driver(rng, c.driver)
            hid_p = None
            if spec.hidden_phase and rng.random() < 0.7:
                hid_p = (float(np.exp(rng.uniform(np.log(150), np.log(4000)))), rng.uniform(0.5, 1.3))
            lvl = 10 ** (rng.uniform(-6, 6) / 20)
            drv_cache[c.driver] = (drvf, hid_p, lvl)
        hidden[k] = hid_p
        t = tau[k] + L0 + (0.0 if clean else rng_n.normal(0, spec.jitter_ms * 1e-3))

        def tf(ff, c=c, drvf=drvf, hid_p=hid_p, lvl=lvl, t=t, sg=(-1.0 if inv[k] else 1.0)):
            e = np.ones_like(ff, dtype=complex)
            if c.hp.active:
                e = e * filter_response(ff, c.hp.kind, c.hp.slope, c.hp.freq, True)
            if c.lp.active:
                e = e * filter_response(ff, c.lp.kind, c.lp.slope, c.lp.freq, False)
            hid = np.ones_like(ff, dtype=complex)
            if hid_p:
                s_ = 1j * ff / hid_p[0]
                hid = (s_ * s_ - s_ / hid_p[1] + 1.0) / (s_ * s_ + s_ / hid_p[1] + 1.0)
            return drvf(ff) * e * hid * lvl * sg * np.exp(-2j * np.pi * ff * t)

        truth_fn.append(tf)
        h_true = tf(f)
        # состояние DSP при замере (истинная модель rotation может отличаться от модели ядра)
        rot = rotation_phase(f, c.base_rot, c.anchor(), "a10d", pr)
        st = np.exp(1j * (-2 * np.pi * f * c.base_delay_ms * 1e-3 + (np.pi if c.base_pol else 0.0) + rot))
        h_meas = h_true * st
        mag = 20 * np.log10(np.abs(h_meas) + 1e-15)
        ph = np.degrees(np.angle(h_meas))
        # шум: зависит от уровня относительно пика
        nf = rng_n.uniform(*spec.noise_floor_db)
        lev = mag - mag.max() + nf  # запас над полкой шума, дБ
        snr_lin = 10 ** (np.clip(lev, -20, 100) / 20.0)
        sp = np.minimum(60.0, 57.3 * 0.5 / snr_lin * 10 ** (rng_n.uniform(-1, 0.3)))  # σ фазы, ° (при SNR 40 дБ ~0.03–0.5°)
        sm = np.minimum(6.0, 8.7 * 0.5 / snr_lin * 10 ** (rng_n.uniform(-1, 0.3)))
        nm, npp = rng_n.normal(0, 1, len(f)), rng_n.normal(0, 1, len(f))
        if clean:
            nm, npp = nm * 0, npp * 0
        mag_n = mag + nm * sm
        ph_n = np.degrees(np.angle(np.exp(1j * np.radians(ph + npp * sp))))
        keep = np.ones(len(f), bool)
        ngap = int(rng_n.integers(0, 3))
        if spec.gaps and not clean:
            for _ in range(ngap):
                c0 = rng_n.uniform(np.log2(f[0]), np.log2(f[-1]))
                w = rng_n.uniform(0.03, 0.3)
                keep &= ~((np.log2(f) > c0) & (np.log2(f) < c0 + w))
        keep[:3] = True
        keep[-3:] = True
        meas.append(Measurement(f[keep], mag_n[keep], ph_n[keep], c.name,
                                {"snr_db": estimate_snr_db(mag_n[keep])}))
    truth = {
        "tau": np.array(tau) + L0, "inv": np.array(inv), "L0": L0, "flo": flo, "fhi": fhi,
        "hidden": hidden, "spec": spec, "tau_pure": np.array(tau), "fn": truth_fn, "pr": pr,
    }
    st = Settings(scene_priority=spec.scene, grid_ppo=48)
    return Scenario(Project(f"mc{seed}", chans, st), meas, truth, seed)
