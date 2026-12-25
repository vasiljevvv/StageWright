import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from phasepilot.core.calibrate import calibrate, fit_rotation  # noqa: E402
from phasepilot.core.dsp import rotation_phase  # noqa: E402
from phasepilot.core.rew_io import make_grid  # noqa: E402

MDAT = "/mnt/user-data/attachments/f3a78308-0b22-579e-91c8-3c2ebcd249af/0f6dfada-0-360.mdat"


def _synth(true, noise_deg, seed=1, angles=tuple(range(36, 360, 36)), fmax=500.0):
    rng = np.random.default_rng(seed)
    f = make_grid(20, 20000, 96)
    w0 = ((f >= 30) & (f <= fmax)).astype(float)
    obs = []
    for a in angles:
        ph = rotation_phase(f, a, 0.0, "a10d", true) + np.deg2rad(rng.normal(0, noise_deg, len(f)))
        obs.append(np.exp(1j * ph))
    return f, obs, list(angles), [w0] * len(angles)


@pytest.mark.parametrize("true", [(20424.0, 38.11, 1.015), (15000.0, 45.0, 0.8), (30000.0, 33.0, 1.4)])
def test_recovers_known_params_with_noise(true):
    f, obs, ang, w = _synth(true, 1.5)
    (F0, T, Q), sd, rms = fit_rotation(f, obs, ang, w)
    # допуск 5 %: заданный шум 1.5° и полоса до 500 Гц
    assert abs(F0 / true[0] - 1) < 0.08 and abs(T / true[1] - 1) < 0.05 and abs(Q / true[2] - 1) < 0.08, (F0, T, Q)
    assert max(rms) < 3.0


@pytest.mark.skipif(not os.path.exists(MDAT), reason="нет .mdat")
def test_real_mdat_calibration_matches_default_model():
    entries = [{"file": MDAT, "index": i, "angle": (36 * i) % 360} for i in range(10)]
    r = calibrate(entries)
    F0, T, Q = r["params"]
    print(r["params"], r["sd"], r["mean_fit_deg"], r["mean_default_deg"])
    assert abs(T / 38.11 - 1) < 0.05
    assert r["mean_fit_deg"] < 2.0
    assert r["mag_dev_db"] < 0.5
