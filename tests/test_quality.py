import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from phasepilot.core.demo import make_demo_project  # noqa: E402
from phasepilot.core.dsp import rotation_phase  # noqa: E402
from phasepilot.core.optimizer import Optimizer, load_responses, optimize  # noqa: E402
from phasepilot.core.rew_io import estimate_snr_db  # noqa: E402

MDAT = "/mnt/user-data/attachments/f3a78308-0b22-579e-91c8-3c2ebcd249af/0f6dfada-0-360.mdat"


def test_no_rotation_mode(tmp_path):
    p = make_demo_project(str(tmp_path))
    p.settings.use_rotation = False
    res = optimize(p, load_responses(p))
    assert all(c.rot_deg == 0.0 for c in res.channels)


def test_rot_params_override_changes_phase():
    f = np.geomspace(20, 20000, 200)
    a = rotation_phase(f, 90.0, 100.0, "a10d")
    b = rotation_phase(f, 90.0, 100.0, "a10d", [10000.0, 38.11, 1.015])
    c = rotation_phase(f, 90.0, 100.0, "a10d", [20424.0, 38.11, 1.015])
    assert np.allclose(a, c) and not np.allclose(a, b, atol=1e-3)


def test_snr_estimate():
    m = np.concatenate([np.full(700, 80.0), np.full(300, 20.0)])
    assert 55 < estimate_snr_db(m) < 65


def test_warnings_for_mixed_timing_and_low_snr(tmp_path):
    p = make_demo_project(str(tmp_path))
    rs = load_responses(p)
    rs[0].meta = {"timing_mode": "ACOUSTIC", "timing_ref": "SPEAKER R", "snr_db": 25.0}
    rs[1].meta = {"timing_mode": "LOOPBACK", "timing_ref": "", "snr_db": 70.0}
    o = Optimizer(p, rs)
    txt = " ".join(o.warnings)
    assert "опорой времени" in txt and "сигнал/шум" in txt


def test_mdat_meta_read():
    if not os.path.exists(MDAT):
        import pytest
        pytest.skip("нет .mdat")
    from phasepilot.core.rew_io import read_rew_mdat

    m = read_rew_mdat(MDAT)[0]
    assert m.meta["timing_mode"] == "ACOUSTIC" and m.meta["timing_ref"] == "SPEAKER R"


def test_itd_known_offset():
    from phasepilot.core.rew_io import make_grid
    from phasepilot.core.scene import itd, band_stats

    f = make_grid(20, 20000, 96)
    base = 1.0 / (1 + 1j * f / 3000)
    for tau in (0.0, 0.15e-3, -0.4e-3, 0.9e-3):
        R = base * np.exp(-2j * np.pi * f * tau) * 0.8
        assert abs(itd(f, base, R) - tau) < 8e-6
    ild, coh = band_stats(f, base, base * 0.5, 200, 500)
    assert abs(ild + 6.02) < 0.01 and coh > 0.999


def test_scene_in_result(tmp_path):
    p = make_demo_project(str(tmp_path))
    res = optimize(p, load_responses(p))
    sc = res.scene
    assert abs(sc["itd_after_ms"]) < abs(sc["itd_before_ms"]) + 0.02
    assert abs(sc["itd_after_ms"]) < 0.1
    assert all(b["coh_after"] >= b["coh_before"] - 0.05 for b in sc["bands"][:4])
    assert "ITD" in __import__("phasepilot.core.report", fromlist=["x"]).build_text(res, p)
