"""Проверка после настройки: синтетический «замер после ввода настроек» совпадает с прогнозом; ошибки ловятся."""
import tempfile
from pathlib import Path

import numpy as np
import pytest

from phasepilot.core import autotune as AT
from phasepilot.core.dsp import rotation_phase
from phasepilot.core.demo import make_demo_v1, write_rew_txt
from phasepilot.core.optimizer import load_responses
from phasepilot.core.verify_tune import predict_new, verify_tune


@pytest.fixture(scope="module")
def tuned():
    pr = make_demo_v1(tempfile.mkdtemp(), "2way_rear_sub1", seed=7)
    r, t, proj = AT.autotune(pr)
    d = {"channels": [{"name": c.name, "delay_ms": c.delay_ms, "pol_deg": c.pol_deg, "rot_deg": c.rot_deg, "gain_db": c.gain_db} for c in r.channels],
         "tune": t}
    return pr, d


def _write_new(pr, d, out, gain_err=None, delay_err=None, pol_err=False):
    from phasepilot.core.rew_io import make_grid, scale_level
    base = load_responses(pr)
    grid = make_grid(ppo=pr.settings.grid_ppo)
    tune = {c["name"]: c for c in d["tune"]["channels"]}
    res = {c["name"]: c for c in d["channels"]}
    specs = []
    chs = [c for c in pr.channels if c.enabled]
    for k, c in enumerate(chs):
        b = scale_level(base[k], -c.level_offset_db()) if c.level_offset_db() else base[k]
        rc = dict(res[c.name])
        if gain_err and c.name == chs[0].name:
            rc["gain_db"] += gain_err
        if pol_err and c.name == chs[0].name:
            rc["pol_deg"] = 180 - int(rc["pol_deg"])
        if delay_err and c.name == chs[1].name:
            rc["delay_ms"] += delay_err
        h = predict_new(b, tune[c.name], rc, c)
        if rc.get("rot_deg"):  # DSP реально применяет phase rotation (модель A10D)
            h = h * np.exp(1j * rotation_phase(grid, rc["rot_deg"], 1000.0, "a10d", pr.settings.rot_params))
        p = str(Path(out) / f"new_{k}.txt")
        write_rew_txt(p, grid, h * 1.0, c.name)
        specs.append((p, -1))
    return specs


def test_consistent_measurements_pass(tuned):
    pr, d = tuned
    out = tempfile.mkdtemp()
    v = verify_tune(pr, d, _write_new(pr, d, out))
    import json
    json.dumps(v)  # результат уходит из движка по JSON
    assert v["ok"], v
    assert all(abs(r["level_err_db"]) < 0.3 and r["max_db"] < 0.8 for r in v["channels"])


def test_gain_and_delay_errors_detected(tuned):
    pr, d = tuned
    out = tempfile.mkdtemp()
    v = verify_tune(pr, d, _write_new(pr, d, out, gain_err=3.0, delay_err=0.3))
    assert not v["ok"]
    r0, r1 = v["channels"][0], v["channels"][1]
    assert r0["level_err_db"] == pytest.approx(3.0, abs=0.4) and not r0["ok"]
    assert abs(r1["arrival_err_ms"]) > 0.05 and any("время прихода" in a for a in r1["advice"])


def test_polarity_error_detected(tuned):
    pr, d = tuned
    v = verify_tune(pr, d, _write_new(pr, d, tempfile.mkdtemp(), pol_err=True))
    r0 = v["channels"][0]
    assert r0["polarity_flipped"] and not r0["ok"] and any("полярность" in a for a in r0["advice"])
