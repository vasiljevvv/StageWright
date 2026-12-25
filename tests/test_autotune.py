import numpy as np
import pytest
from scipy import signal as sg

from phasepilot.core.autotune import _xo_sos, autotune, chain_l1_time_db
from phasepilot.core.demo import make_demo_v1
from phasepilot.core.model import FilterSpec
from phasepilot.core.peq import Band, DspLimits


def test_l1_time_domain_is_exact_worst_case():
    lim = DspLimits(bands=31)
    hp, lp = FilterSpec("linkwitz_riley", 3000, 24), FilterSpec()
    bands = [Band("peak", 9000, 6.0, 3.0)]
    l1 = chain_l1_time_db(bands, lim, hp, lp, 0.0, n=1 << 15)
    # собираем цепочку отдельно и подаём худший вход sign(h[-n]): максимум выхода должен совпасть с L1
    from phasepilot.core.peq import biquad_coeffs, q_to_rbj
    secs = [_xo_sos(hp, True, lim.fs)]
    q = q_to_rbj(3.0, 6.0, "rbj")
    b0, b1, b2, a1, a2 = biquad_coeffs("peak", 9000, 6.0, q, lim.fs)
    secs.append(np.array([[b0, b1, b2, 1.0, a1, a2]]))
    sos = np.vstack(secs)
    x = np.zeros(1 << 15)
    x[0] = 1
    h = sg.sosfilt(sos, x)
    worst = np.sign(h[::-1])
    y = sg.sosfilt(sos, worst)
    assert 20 * np.log10(np.max(np.abs(y))) == pytest.approx(l1, abs=0.05)
    assert l1 > 6.0  # LR4 HP сам по себе даёт ≈ +6.5 dB в худшем случае


@pytest.fixture(scope="module")
def tuned(tmp_path_factory):
    pr = make_demo_v1(str(tmp_path_factory.mktemp("demo")), "2way_rear_sub1")
    for c in pr.channels:  # быстрый тест: обе стороны (твитер + мидбас) и саб
        c.enabled = c.driver in ("tweeter", "midbass", "subwoofer")
    pr.settings.eq_refine = 0
    return pr, autotune(pr)


def test_autotune_dsp_limits_and_target_match(tuned):
    pr, (result, tune, proj) = tuned
    s = pr.settings
    for c in tune["channels"]:
        assert len(c["bands"]) <= s.peq_bands
        for b in c["bands"]:
            assert -15 <= b["gain_db"] <= 15 and 0.3 <= b["q"] <= 15 and float(b["freq"]).is_integer()
            assert abs(b["gain_db"] * 10 - round(b["gain_db"] * 10)) < 1e-6
        assert c["clip"]["headroom_db"] >= s.clip_margin_db - 1e-6  # клип исключён: запас не меньше заданного
        assert c["eq"]["within_tol"], c["eq"]["bad_ranges"]
    for rc in result.channels:
        assert rc.gain_db <= 0.0 and 0.0 <= rc.delay_ms <= 15.0 and rc.rot_deg % 6 == 0
    assert tune["sum"]["L"]["max_db"] <= 2.0 * s.eq_tol_db  # сумма канала ложится на цель


def test_autotune_reproducible(tuned):
    pr, (r1, t1, _) = tuned
    r2, t2, _ = autotune(pr)
    assert [c["bands"] for c in t1["channels"]] == [c["bands"] for c in t2["channels"]]
    assert [(c.delay_ms, c.pol_deg, c.rot_deg, c.gain_db) for c in r1.channels] == [(c.delay_ms, c.pol_deg, c.rot_deg, c.gain_db) for c in r2.channels]


def test_allpass_refine_fixes_phase_mismatch_and_is_noop_when_aligned():
    from types import SimpleNamespace as NS

    from phasepilot.core.autotune import _allpass_refine
    from phasepilot.core.dsp import filter_response
    from phasepilot.core.peq import chain_response
    from phasepilot.core.rew_io import make_grid

    g = make_grid(ppo=48)
    lp = filter_response(g, "linkwitz_riley", 24, 3000.0, False)
    hp = filter_response(g, "linkwitz_riley", 24, 3000.0, True)
    lim = DspLimits(bands=31)
    chs = [NS(name="W", driver="midbass", side="L", hp=FilterSpec(), lp=FilterSpec("linkwitz_riley", 3000, 24)),
           NS(name="T", driver="tweeter", side="L", hp=FilterSpec("linkwitz_riley", 3000, 24), lp=FilterSpec())]
    s = NS(allpass_max=2)
    t_db = np.zeros_like(g)

    def run(tw_extra):
        res = NS(resp_after={"W": lp, "T": hp * tw_extra})
        return _allpass_refine(chs, res, [None, None], [0.0, 0.0], g, t_db, lim, s, [0, 0])

    ap = chain_response([Band("allpass", 2600.0, 0.0, 1.0)], g, 48000, "rbj")
    found, _, m0, m1 = run(ap)  # твитер получил лишний фазовый поворот — сумма провалилась
    assert m1[1] < 0.6 * m0[1] and sum(len(v) for v in found.values()) >= 1
    found2, _, a0, a1 = run(np.ones_like(g))  # уже согласовано — ничего не добавляем
    assert sum(len(v) for v in found2.values()) == 0 and a1 == a0
