"""Уровни: целевая кривая, MMM, gain по самому тихому излучателю."""
import os

import numpy as np
import pytest

from phasepilot.core.demo import make_demo_project, write_rew_txt
from phasepilot.core.levels import read_target
from phasepilot.core.model import Channel, FilterSpec, Project
from phasepilot.core.optimizer import load_responses, optimize, prepare_levels
from phasepilot.core.rew_io import RewFormatError, make_grid

F = make_grid(2.0, 20000.0, 48)


def _flat(tmp, name, level_db, tilt_db_oct=0.0, notch=False, delay_ms=1.0):
    mag_db = level_db + tilt_db_oct * np.log2(np.maximum(F, 1.0) / 1000.0)
    if notch:  # глубокий узкий провал, как интерференция в одной точке
        mag_db = mag_db - 25 * np.exp(-0.5 * (np.log2(F / 700.0) / 0.03) ** 2)
    h = 10 ** (mag_db / 20) * np.exp(-2j * np.pi * F * delay_ms * 1e-3)
    p = os.path.join(tmp, name + ".txt")
    write_rew_txt(p, F, h, name)
    return p


def _proj(tmp, spec, **settings):
    chans = []
    for name, side, drv, lvl, kw in spec:
        c = Channel(name, side, drv, file=_flat(tmp, name, lvl, **kw))
        chans.append(c)
    p = Project(name="t", channels=chans)
    p.settings.auto_gain = True
    p.settings.gain_step_db = 0.0
    for k, v in settings.items():
        setattr(p.settings, k, v)
    return p


def test_gains_reference_quietest(tmp_path):
    spec = [("A", "L", "fullrange", -2.0, {}), ("B", "R", "fullrange", 0.0, {}),
            ("C", "L", "fullrange", -5.0, {}), ("Rear", "L", "rear_fill", -9.0, {})]
    p = _proj(str(tmp_path), spec)
    _, g = prepare_levels(p, load_responses(p))
    gs = {x["name"]: x["gain_db"] for x in g["channels"]}
    # тыл должен быть на 6 дБ ниже фронта: приведённый уровень −9 + 6 = −3; самый тихий — C (−5)
    assert gs["C"] == pytest.approx(0.0, abs=0.05)
    assert gs["A"] == pytest.approx(-3.0, abs=0.05)
    assert gs["B"] == pytest.approx(-5.0, abs=0.05)
    assert gs["Rear"] == pytest.approx(-2.0, abs=0.05)
    assert g["quietest"] == "C"
    assert all(x <= 0 for x in gs.values())


def test_scaling_applied_to_responses(tmp_path):
    spec = [("A", "L", "fullrange", -2.0, {}), ("C", "R", "fullrange", -5.0, {})]
    p = _proj(str(tmp_path), spec)
    base = load_responses(p)
    scaled, g = prepare_levels(p, base)
    m = (base[0].f > 100) & (base[0].f < 5000)
    d = 20 * np.log10(scaled[0].mag[m] / base[0].mag[m])
    assert np.allclose(d, -3.0, atol=0.05)
    assert np.allclose(scaled[1].mag, base[1].mag)
    assert np.allclose(scaled[0].phi, base[0].phi)


def test_gain_step_rounding(tmp_path):
    spec = [("A", "L", "fullrange", -2.3, {}), ("C", "R", "fullrange", -5.0, {})]
    p = _proj(str(tmp_path), spec, gain_step_db=0.5)
    _, g = prepare_levels(p, load_responses(p))
    gs = {x["name"]: x["gain_db"] for x in g["channels"]}
    assert gs["A"] == pytest.approx(-2.5)  # −2.7 → шаг 0.5


def test_target_offset_invariant_and_tilt(tmp_path):
    spec = [("A", "L", "fullrange", 0.0, {"tilt_db_oct": -3.0}), ("B", "R", "fullrange", 0.0, {})]
    tf = np.geomspace(20, 20000, 40)
    tpath = os.path.join(str(tmp_path), "t.txt")
    with open(tpath, "w") as fh:
        fh.write("* target\n")
        for f in tf:
            fh.write(f"{f:.2f} {-3.0 * np.log2(f / 1000.0) * 1.0 + 10.0:.3f}\n")  # тот же наклон −3 дБ/окт, сдвиг +10
    p = _proj(str(tmp_path), spec)
    p.settings.target_file = tpath
    _, g = prepare_levels(p, load_responses(p))
    gs = {x["name"]: x for x in g["channels"]}
    # A точно повторяет цель (уровень относительно цели постоянен), B — плоская: на краях сильно выше цели
    f = F
    m = (f >= 30.0) & (f <= 16000.0)  # рабочая полоса канала без фильтров
    t = 10.0 - 3.0 * np.log2(f / 1000.0)
    eB = 10 * np.log10(np.mean(10 ** ((0.0 - t[m]) / 10)))
    eA = -10.0
    assert gs["A"]["level_db"] == pytest.approx(eA, abs=0.1)
    assert gs["B"]["level_db"] == pytest.approx(eB, abs=0.2)
    quiet = "A" if eA < eB else "B"
    assert g["quietest"] == quiet
    assert gs[quiet]["gain_db"] == pytest.approx(0.0, abs=0.01)
    # сдвиг цели на постоянную не меняет gain
    with open(tpath, "w") as fh:
        for f_ in tf:
            fh.write(f"{f_:.2f} {-3.0 * np.log2(f_ / 1000.0) + 40.0:.3f}\n")
    _, g2 = prepare_levels(p, load_responses(p))
    assert [x["gain_db"] for x in g2["channels"]] == pytest.approx([x["gain_db"] for x in g["channels"]], abs=0.01)


def test_mmm_used_instead_of_point_with_notch(tmp_path):
    d = str(tmp_path)
    spec = [("A", "L", "fullrange", 0.0, {"notch": True}), ("B", "R", "fullrange", 0.0, {})]
    p = _proj(d, spec)
    _, g1 = prepare_levels(p, load_responses(p))
    assert all(x["source"] == "fixed" for x in g1["channels"])
    assert any("одной точке" in w for w in g1["warnings"])
    # MMM-замер A (без провала) — уровни совпадают, gain 0
    p.channels[0].mmm_file = _flat(d, "A_mmm", 0.0)
    p.channels[1].mmm_file = _flat(d, "B_mmm", 0.0)
    _, g2 = prepare_levels(p, load_responses(p))
    assert all(x["source"] == "mmm" for x in g2["channels"])
    assert all(abs(x["gain_db"]) < 0.05 for x in g2["channels"])
    assert not any("одной точке" in w for w in g2["warnings"])


def test_mmm_txt_without_phase(tmp_path):
    d = str(tmp_path)
    spec = [("A", "L", "fullrange", -1.0, {}), ("B", "R", "fullrange", -4.0, {})]
    p = _proj(d, spec)
    for c, lv in zip(p.channels, (-1.0, -4.0)):  # двухколоночный файл: частота, дБ
        path = os.path.join(d, c.name + "_mmm2.txt")
        with open(path, "w") as fh:
            for f in F[::4]:
                fh.write(f"{f:.3f}\t{lv:.2f}\n")
        c.mmm_file = path
    _, g = prepare_levels(p, load_responses(p))
    gs = {x["name"]: x["gain_db"] for x in g["channels"]}
    assert gs["A"] == pytest.approx(-3.0, abs=0.05) and gs["B"] == pytest.approx(0.0, abs=0.05)


def test_bad_target_file(tmp_path):
    bad = os.path.join(str(tmp_path), "bad.txt")
    open(bad, "w").write("hello\nworld\n")
    with pytest.raises(RewFormatError):
        read_target(bad)


def test_full_pipeline_demo_with_gain(tmp_path):
    p = make_demo_project(str(tmp_path))
    p.settings.auto_gain = True
    resp = load_responses(p)
    resp, g = prepare_levels(p, resp)
    res = optimize(p, resp, gains=g)
    assert all(c.gain_db <= 0 for c in res.channels)
    assert min(c.gain_db for c in res.channels if c.driver != "rear_fill") <= 0.0
    assert res.summary["coh_after"] > 0.97 and res.summary["lr_after"] < 0.06
    from phasepilot.core.report import build_text
    txt = build_text(res, p)
    assert "УРОВНИ (GAIN)" in txt and g["quietest"] in txt


def test_verify_accounts_for_gain(tmp_path):
    from tests.test_verify import _simulate  # noqa: PLC0415
    from phasepilot.core.verify import verify_responses

    p = make_demo_project(str(tmp_path))
    p.settings.auto_gain = True
    base = load_responses(p)
    resp, g = prepare_levels(p, base)
    res = optimize(p, resp, gains=g)
    applied = [(c.delay_ms, c.pol_deg, c.rot_deg, c.gain_db) for c in res.channels]
    sim = _simulate(p, base, [a[:3] for a in applied])
    for s_, a in zip(sim, applied):
        s_.mag = s_.mag * 10 ** (a[3] / 20)
    v = verify_responses(p, base, sim, applied)
    assert v["ok"], [r["issues"] for r in v["channels"]]
    assert max(abs(r["level_offset_db"]) for r in v["channels"]) < 0.1
