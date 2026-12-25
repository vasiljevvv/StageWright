import numpy as np
import pytest
from scipy.signal import sosfilt  # noqa: F401  (проверка L1 ниже делает свёртку напрямую)

from phasepilot.core.autoeq import (GEQ_Q, ISO31, EqPolicy, boost_gain_cap, boost_limit_curve, chain_l1_db, chain_peak_db, clip_guard,
                                    design, narrow_dips, natural_edges, program_weight, q_boost_ring_limit, q_max_at,
                                    smooth_freq_dependent)
from phasepilot.core.peq import Band, DspLimits, band_response, chain_response
from phasepilot.core.rew_io import make_grid


def _driver(seed=0):
    f = make_grid(ppo=48)
    r = np.random.default_rng(seed)
    cur = -1.5 * np.log2(f / 1000) + 2.5 * np.sin(np.log2(f) * 3 + r.uniform(0, 6))
    for _ in range(5):
        cur = cur + 20 * np.log10(abs(band_response(
            Band("peak", float(np.exp(r.uniform(np.log(80), np.log(12000)))), float(r.uniform(-4, 6)), float(r.uniform(0.8, 3))), f, 48000)))
    return f, smooth_freq_dependent(f, cur), ((f >= 100) & (f <= 15000)).astype(float)


def test_iso31_has_31_integer_bands():
    assert len(ISO31) == 31 and all(float(c).is_integer() for c in ISO31)
    assert abs(GEQ_Q - 4.318) < 0.01


@pytest.mark.parametrize("qt", ["rbj", "classic", "symmetric"])
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_parametric31_tolerance_and_dsp_limits(qt, seed):
    f, cur, w = _driver(seed)
    lim = DspLimits(bands=31, q_type=qt)
    bl = boost_limit_curve(f, 6.0, 80.0, 0.0)
    bands, info = design(f, cur, np.zeros_like(f), w, lim, "parametric", 6.0, bl, 1.5)
    assert len(bands) <= 31
    assert info["within_tol"], info["bad_ranges"]
    resp = 20 * np.log10(abs(chain_response(bands, f, 48000, qt)))
    f1, f2 = info["edges_hz"]
    m = (w > 0.5) & (f >= f1 / 1.06) & (f <= f2 * 1.06)
    r = (-cur - resp)[m]
    assert np.abs(r - r.mean()).max() <= 1.5 + 1e-6  # независимая проверка по выданным параметрам
    assert np.all(resp <= bl + 0.35)
    for b in bands:
        assert -15 <= b.gain_db <= 15 and 0.3 <= b.q <= 15 and 20 <= b.freq <= 20000
        assert float(b.freq).is_integer() and abs(b.gain_db * 10 - round(b.gain_db * 10)) < 1e-6
        assert abs(b.q * 100 - round(b.q * 100)) < 1e-6


def test_boost_limit_is_frequency_dependent():
    f = make_grid(ppo=24)
    bl = boost_limit_curve(f, 6.0, hp_hz=80.0, lp_hz=3000.0)
    at = lambda hz: float(np.interp(hz, f, bl))
    assert at(30) == 0.0 and at(1000) == pytest.approx(6.0)
    assert 0.0 < at(60) <= 3.0  # зона ±1 окт. у среза: небольшой буст для доводки крутизны спада
    bl0 = boost_limit_curve(f, 6.0, hp_hz=80.0, lp_hz=3000.0, zone_boost_db=0.0)
    assert float(np.interp(60, f, bl0)) == 0.0 and float(np.interp(2900, f, bl0)) < 0.5
    assert at(7000) == 0.0 or at(7000) <= 3.0
    assert at(100) < at(160) <= 6.0
    assert float(boost_limit_curve(f, 6.0)[f > 12000].max()) <= 4.0


def test_ring_time_limit_for_boosts():
    # t60 ≈ 2.2·Q_pole/f0 ≤ 0.5 с; на 30 Гц узкий буст с Q=10 недопустим, на 200 Гц допустим
    assert boost_gain_cap(30.0, 10.0, 0.5) == 0.0
    assert boost_gain_cap(200.0, 5.0, 0.5) > 6.0
    q, g = 3.0, boost_gain_cap(40.0, 3.0, 0.5)
    assert q * 10 ** (g / 40) == pytest.approx(q_boost_ring_limit(40.0, 0.5), rel=1e-6)


def test_q_ceiling_varies_with_frequency():
    p = EqPolicy()
    assert q_max_at(100, p) == pytest.approx(10.0) and q_max_at(15000, p) == pytest.approx(3.0)
    assert q_max_at(1000, p) < q_max_at(200, p)


def test_lf_boost_is_costlier_than_hf_boost():
    """Тот же провал 5 дБ: на НЧ (где энергия музыки) эквалайзер поднимет меньше, чем на средних/высоких."""
    f = make_grid(ppo=48)
    w = ((f >= 30) & (f <= 15000)).astype(float)
    lim = DspLimits(bands=31)
    p = EqPolicy(edges=False, ignore_dips=False)

    def boost_at(fc):
        cur = 20 * np.log10(abs(band_response(Band("peak", fc, -5.0, 1.0), f, 48000)))
        _, info = design(f, cur, np.zeros_like(f), w, lim, "parametric", 6.0, None, 1.5, auto_shift=False, policy=p)
        return info["max_boost_db"], info["power_gain_db"]

    (b_lf, pw_lf), (b_mid, pw_mid) = boost_at(45.0), boost_at(1500.0)
    assert b_lf < b_mid
    assert pw_lf <= EqPolicy().power_budget_db + 0.1 and pw_mid <= EqPolicy().power_budget_db + 0.1


def test_natural_rolloff_is_not_boosted():
    f = make_grid(ppo=48)
    w = ((f >= 40) & (f <= 15000)).astype(float)
    cur = 20 * np.log10(abs(band_response(Band("lowshelf", 120.0, -14.0, 0.71), f, 48000)))  # глубокий спад ниже ~120 Гц, выше — ровно
    bands, info = design(f, cur, np.zeros_like(f), w, DspLimits(bands=31), "parametric", 6.0, None, 1.5)
    f1, _ = info["edges_hz"]
    assert f1 > 60  # границы излучателя найдены
    resp = 20 * np.log10(abs(chain_response(bands, f, 48000, "rbj")))
    assert resp[f < f1 / 1.06].max() <= 0.3  # ниже границы EQ не поднимает


def test_narrow_dip_is_ignored():
    f = make_grid(ppo=48)
    cur = 20 * np.log10(abs(band_response(Band("peak", 700.0, -10.0, 8.0), f, 48000)))
    dips = narrow_dips(f, cur, EqPolicy())
    assert len(dips) == 1 and dips[0][0] < 700 < dips[0][1]
    wide = 20 * np.log10(abs(band_response(Band("peak", 700.0, -6.0, 0.7), f, 48000)))
    assert narrow_dips(f, wide, EqPolicy()) == []


def test_smoothing_is_wider_at_hf():
    f = make_grid(ppo=48)
    x = np.zeros_like(f)
    for hz in (150, 5000):
        x[np.argmin(abs(f - hz))] = 6.0
    y = smooth_freq_dependent(f, x)
    assert y[np.argmin(abs(f - 150))] > y[np.argmin(abs(f - 5000))]


def test_clip_guard_never_exceeds_margin():
    rng = np.random.default_rng(0)
    for _ in range(200):
        peaks = rng.uniform(-3, 9, 9)
        gains = -rng.integers(0, 120, 9) * 0.1
        ng, shift, ok = clip_guard(peaks, gains, 0.5, 0.1)
        assert np.max(ng + peaks) <= -0.5 + 1e-9 and shift <= 0
        assert np.allclose(np.diff(ng - gains), 0)
        assert abs(shift * 10 - round(shift * 10)) < 1e-9


def test_l1_norm_guarantees_no_clipping_for_worst_case_input():
    """‖h‖₁ — точная граница: на худшем входе (sign(h[−n])) выход = ‖h‖₁; с gain+L1 ≤ −margin клип невозможен."""
    lim = DspLimits(bands=31)
    bands = [Band("peak", 55, 6.0, 4.0), Band("peak", 1000, 4.0, 1.0), Band("lowshelf", 120, 3.0, 0.71)]
    l1 = chain_l1_db(bands, lim)
    assert l1 >= chain_peak_db(bands, lim) - 0.05  # L1 не меньше пика АЧХ
    n = 1 << 16
    fl = np.linspace(0, 24000, n // 2 + 1)
    h = np.fft.irfft(chain_response(bands, np.maximum(fl, 1e-3), 48000, "rbj"), n)
    assert 20 * np.log10(np.sum(np.abs(h))) == pytest.approx(l1, abs=1e-6)
    ng, shift, ok = clip_guard([l1], [0.0], 0.5, 0.1)
    assert ng[0] + l1 <= -0.5 + 1e-9 and ok


def test_chain_peak_covers_whole_band():
    lim = DspLimits(bands=31)
    assert chain_peak_db([Band("peak", 12000, 4.0, 1.0), Band("peak", 40, 3.0, 2.0)], lim) >= 3.9


def test_program_weight_emphasises_bass():
    f = make_grid(ppo=24)
    p = program_weight(f)
    assert p[np.argmin(abs(f - 100))] > p[np.argmin(abs(f - 10000))]


def test_graphic31_limits_and_reproducible():
    f, cur, w = _driver(5)
    a, ia = design(f, cur, np.zeros_like(f), w, DspLimits(bands=31), "graphic31", 6.0)
    b, _ = design(f, cur, np.zeros_like(f), w, DspLimits(bands=31), "graphic31", 6.0)
    assert [x.to_dict() for x in a] == [x.to_dict() for x in b]
    assert all(x.freq in ISO31 and -15 <= x.gain_db <= 15 for x in a) and ia["rms_after"] < ia["rms_before"]


def test_reproducible_parametric():
    f, cur, w = _driver(7)
    a, _ = design(f, cur, np.zeros_like(f), w, DspLimits(bands=31))
    b, _ = design(f, cur, np.zeros_like(f), w, DspLimits(bands=31))
    assert [x.to_dict() for x in a] == [x.to_dict() for x in b]


# ---------- пары «подъём + срез» и совместная доводка (версия 1.0.1) ----------
def _pk(f, f0, g, q):
    import numpy as np
    from phasepilot.core.peq import Band, band_response
    return 20 * np.log10(abs(band_response(Band("peak", f0, g, q), f, 48000)))


def test_pair_boost_cut_not_worse_and_compact():
    """Провал −6 dB рядом с пиком +6.5 dB: пары/доводка не хуже прежнего по ошибке и экономнее по числу секций; потолок и бюджеты соблюдены."""
    import numpy as np
    from phasepilot.core.autoeq import EqPolicy, boost_limit_curve, design
    from phasepilot.core.peq import DspLimits, chain_response
    from phasepilot.core.rew_io import make_grid

    f = make_grid(ppo=48)
    lim = DspLimits(bands=31, q_type="rbj")
    bl = boost_limit_curve(f, 6.0, 0, 0)
    w = ((f >= 40) & (f <= 8000)).astype(float)
    for f_dip, f_pk in ((60, 90), (180, 260), (1500, 2200)):
        cur = _pk(f, f_dip, -6.0, 2.2) + _pk(f, f_pk, 6.5, 2.2)
        res = {}
        for name, pol in (("base", EqPolicy(pairs=False, polish=False)), ("new", EqPolicy())):
            b, i = design(f, cur, np.zeros_like(f), w, lim, "parametric", 6.0, bl, 1.5, policy=pol)
            resp = 20 * np.log10(abs(chain_response(b, f, 48000, "rbj")))
            m = w > 0.5
            r = (-cur - resp)[m]
            r -= r.mean()
            res[name] = (float(abs(r).max()), len(b))
            assert float((resp - bl).max()) <= 0.31
            assert i["power_gain_db"] <= 1.05 and i["exc_gain_db"] <= 1.55
            assert all(x.gain_db <= 6.0 + 1e-9 for x in b)  # потолок одной секции
            assert [x.gain_db for x in b] == sorted(x.gain_db for x in b)  # срезы первыми
            assert i["stage_peak_db"] <= i["max_boost_db"] + 6.0
        assert res["new"][0] <= 1.5
        assert res["new"][0] <= res["base"][0] + 0.15
        assert res["new"][1] <= res["base"][1] + 1


def test_polish_reproducible():
    import numpy as np
    from phasepilot.core.autoeq import boost_limit_curve, design
    from phasepilot.core.peq import DspLimits
    from phasepilot.core.rew_io import make_grid

    f = make_grid(ppo=48)
    cur = _pk(f, 120, -5.0, 2.0) + _pk(f, 170, 5.5, 2.0) + _pk(f, 3000, 4.0, 1.5)
    w = ((f >= 40) & (f <= 12000)).astype(float)
    a = design(f, cur, np.zeros_like(f), w, DspLimits(bands=31), "parametric", 6.0, boost_limit_curve(f, 6.0, 0, 0), 1.5)[0]
    b = design(f, cur, np.zeros_like(f), w, DspLimits(bands=31), "parametric", 6.0, boost_limit_curve(f, 6.0, 0, 0), 1.5)[0]
    assert [(x.kind, x.freq, x.gain_db, x.q) for x in a] == [(x.kind, x.freq, x.gain_db, x.q) for x in b]
