import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from phasepilot.core.demo import make_demo_project  # noqa: E402
from phasepilot.core.dsp import state_phase  # noqa: E402
from phasepilot.core.model import Channel, FilterSpec, Project  # noqa: E402
from phasepilot.core.optimizer import load_responses, optimize  # noqa: E402
from phasepilot.core.rew_io import GridResponse, make_grid, read_rew_mdat, to_grid  # noqa: E402
from phasepilot.core.verify import verify_responses  # noqa: E402

MDAT = "/mnt/user-data/attachments/f3a78308-0b22-579e-91c8-3c2ebcd249af/0f6dfada-0-360.mdat"


def _simulate(project, base, applied, extra=None):
    """Замер «после настройки»: идеальный прогноз + опциональные искажения по каналам."""
    from phasepilot.core.optimizer import Optimizer

    o = Optimizer(project, base)
    out = []
    for k, (d, p, r) in enumerate(applied):
        phi = o.phi0[k] + state_phase(o.f, d * 1e-3, 1 if p else 0, r, o.anchor[k], o.mode, o.rparams)
        mag = o.mag[k].copy()
        pm = base[k].phimin
        if extra and k in extra:
            dl_ms, flip, gain = extra[k]
            phi = phi - 2 * np.pi * o.f * dl_ms * 1e-3 + (np.pi if flip else 0.0)
            mag = mag * gain
        out.append(GridResponse(o.f, mag, phi, 0.0, pm))
    return out


def test_round_trip_demo_is_clean(tmp_path):
    p = make_demo_project(str(tmp_path))
    base = load_responses(p)
    res = optimize(p, base)
    applied = [(c.delay_ms, c.pol_deg, c.rot_deg) for c in res.channels]
    v = verify_responses(p, base, _simulate(p, base, applied), applied)
    assert v["ok"], [r["issues"] for r in v["channels"]]
    assert max(abs(r["resid_delay_ms"]) for r in v["channels"]) < 0.01
    assert max(r["phase_rms_deg"] for r in v["channels"]) < 1.0
    # сцена: факт совпал с прогнозом и с расчётом
    assert abs(v["scene"]["measured"]["itd_ms"] - res.scene["itd_after_ms"]) < 0.005


def test_injected_faults_are_flagged(tmp_path):
    p = make_demo_project(str(tmp_path))
    base = load_responses(p)
    res = optimize(p, base)
    applied = [(c.delay_ms, c.pol_deg, c.rot_deg) for c in res.channels]
    v = verify_responses(p, base, _simulate(p, base, applied, {1: (0.3, False, 1.0), 2: (0.0, True, 1.0), 3: (0.0, False, 0.5)}), applied)
    ch = v["channels"]
    assert 0.25 < ch[1]["resid_rel_ms"] < 0.35 and not ch[1]["ok"]
    assert ch[2]["flip"] and not ch[2]["ok"]
    assert abs(ch[3]["level_offset_db"] + 6.0) < 0.1
    assert sum(1 for r in ch if r["ok"]) == len(ch) - 3 or sum(1 for r in ch if r["ok"]) >= len(ch) - 3


def test_common_shift_treated_as_timing_reference(tmp_path):
    p = make_demo_project(str(tmp_path))
    base = load_responses(p)
    res = optimize(p, base)
    applied = [(c.delay_ms, c.pol_deg, c.rot_deg) for c in res.channels]
    extra = {k: (0.6, False, 1.0) for k in range(len(applied))}
    v = verify_responses(p, base, _simulate(p, base, applied, extra), applied)
    assert abs(v["common_shift_ms"] - 0.6) < 0.01
    assert v["ok"] and any("опора" in n for n in v["notes"])


def _angles(ms):
    return [(36 * i) % 360 for i in range(len(ms))]


@pytest.mark.skipif(not os.path.exists(MDAT), reason="нет .mdat")
def test_real_measurements_prediction_vs_fact():
    """Прогноз по замеру при 0° против реальных замеров при 36…324°: независимая проверка модели и verify."""
    ms = read_rew_mdat(MDAT)
    grid = make_grid(ppo=96)
    resp = [to_grid(m, grid) for m in ms]
    lp = FilterSpec("linkwitz_riley", 500, 24)
    worst_d, worst_p = 0.0, 0.0
    for j, ang in enumerate(_angles(ms)):
        if ang == 0:
            continue
        ch = Channel("mb", "L", "midbass", lp=lp)
        v = verify_responses(Project("v", [ch]), [resp[0]], [resp[j]], [(0.0, 0, float(ang))])
        r = v["channels"][0]
        worst_d = max(worst_d, abs(r["resid_delay_ms"]))
        worst_p = max(worst_p, r["phase_rms_deg"])
        assert not r["flip"], ang
    # допуски выведены из измерений: СКО прихода по 11 rotation было 0.047 мс, модель ≈1–2°
    assert worst_d < 0.12, worst_d
    assert worst_p < 12.0, worst_p


@pytest.mark.skipif(not os.path.exists(MDAT), reason="нет .mdat")
def test_real_measurement_with_artificial_faults():
    ms = read_rew_mdat(MDAT)
    grid = make_grid(ppo=96)
    base, fact = to_grid(ms[0], grid), to_grid(ms[5], grid)  # 0° и 180°
    lp = FilterSpec("linkwitz_riley", 500, 24)
    ch = Channel("mb", "L", "midbass", lp=lp)
    for dl, flip in ((0.0, False), (0.4, False), (-0.25, True)):
        bad = GridResponse(fact.f, fact.mag, fact.phi - 2 * np.pi * fact.f * dl * 1e-3 + (np.pi if flip else 0.0), 0.0, fact.phimin)
        r = verify_responses(Project("v", [ch]), [base], [bad], [(0.0, 0, 180.0)])["channels"][0]
        assert r["flip"] == flip
        base_r = verify_responses(Project("v", [ch]), [base], [fact], [(0.0, 0, 180.0)])["channels"][0]
        assert abs((r["resid_delay_ms"] - base_r["resid_delay_ms"]) - dl) < 0.01 or flip
        if not flip:
            assert abs((r["resid_delay_ms"] - base_r["resid_delay_ms"]) - dl) < 0.01
