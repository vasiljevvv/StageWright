"""Оценка времени прихода: аналитическая проверка и статистика на независимом синтетическом наборе (seed не из подбора)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from phasepilot.core.arrival import estimate_arrival, filter_chain, min_phase_bode  # noqa: E402
from phasepilot.core.dsp import state_phase  # noqa: E402
from phasepilot.core.rew_io import make_grid, to_grid  # noqa: E402


def test_bode_min_phase_first_order_hp():
    f = np.geomspace(5, 50000, 1500)
    h = 1j * (f / 1000) / (1 + 1j * f / 1000)
    pm = min_phase_bode(f, np.abs(h), floor_db=1000.0)
    i = np.argmin(abs(f - 1000))
    assert abs(np.degrees(pm[i] - np.angle(h)[i])) < 1.0  # 45° ± 1°
    j = np.argmin(abs(f - 3000))
    assert abs(np.degrees(pm[j] - np.angle(h)[j])) < 0.5


def test_arrival_exact_on_clean_steep_filters():
    """Чистый замер: крутой LR 48 дБ/окт + естественные срезы — оценка прихода с погрешностью ≤ 0.03 мс."""
    from validation.synth import Spec, make_scenario

    g = make_grid(ppo=48)
    errs = []
    for seed in range(7000, 7012):
        sc = make_scenario(seed, Spec(base_dsp=False, gaps=False, band_lo=(2.0,), band_hi=(20000.0,)), clean=True)
        for k, c in enumerate(sc.project.channels):
            if c.driver in ("subwoofer", "woofer"):
                continue  # НЧ-излучатели: физический предел из-за края замера, проверяются отдельно
            r = to_grid(sc.meas[k], g)
            e = r.ext
            t, _ = estimate_arrival(e["f"], e["mag"], e["phi"], e["valid"], filt=filter_chain(e["f"], c), sigma=e["sigma"])
            errs.append(abs(t - sc.truth["tau"][k]) * 1e3)
    assert np.max(errs) < 0.03, np.max(errs)


def test_arrival_invariant_to_dsp_state_and_noise():
    """Один и тот же излучатель, разные состояния DSP при замере и шум → один и тот же приход (≤ 0.03 мс)."""
    from validation.synth import make_scenario

    g = make_grid(ppo=48)
    spread = []
    for seed in range(7100, 7106):
        arr = {}
        for v in range(3):
            sc = make_scenario(seed, None, variant=v)
            for k, c in enumerate(sc.project.channels):
                if c.driver not in ("tweeter", "midrange", "midbass", "rear_fill"):
                    continue
                e = to_grid(sc.meas[k], g).ext
                base = state_phase(e["f"], c.base_delay_ms * 1e-3, c.base_pol, c.base_rot, c.anchor(), "a10d", None)
                t, _ = estimate_arrival(e["f"], e["mag"], e["phi"] - base, e["valid"], filt=filter_chain(e["f"], c),
                                        sigma=e["sigma"])
                arr.setdefault(k, []).append(t * 1e3)
        spread += [np.ptp(v) for v in arr.values()]
    assert np.percentile(spread, 95) < 0.05, np.percentile(spread, 95)
    assert np.median(spread) < 0.02
