import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from phasepilot.core.demo import make_demo_project, synth_channel, write_rew_txt  # noqa: E402
from phasepilot.core.model import Channel, FilterSpec, Project, Settings  # noqa: E402
from phasepilot.core.optimizer import load_responses, optimize  # noqa: E402
from phasepilot.core.rew_io import RewFormatError, make_grid, read_rew_txt, to_grid  # noqa: E402


def test_parser_decimal_comma_and_header(tmp_path):
    p = tmp_path / "m.txt"
    lines = ["* REW test", "Freq(Hz)\tSPL(dB)\tPhase(degrees)"]
    for f in np.geomspace(20, 20000, 100):
        lines.append(f"{f:.3f}\t80,5\t-45,0".replace(".", ",", 1))
    p.write_text("\n".join(lines), encoding="utf-8")
    m = read_rew_txt(str(p))
    assert len(m.freq) == 100 and abs(m.mag_db[0] - 80.5) < 1e-6


def test_parser_requires_phase(tmp_path):
    p = tmp_path / "m.txt"
    p.write_text("\n".join(f"{f:.2f} 80.0" for f in np.geomspace(20, 20000, 50)))
    with pytest.raises(RewFormatError):
        read_rew_txt(str(p))


def test_phase_unwrap_with_large_delay(tmp_path):
    f = make_grid(20, 20000, 48)
    tau = 7.3e-3
    h = 0.5 * np.exp(-2j * np.pi * f * tau)
    p = tmp_path / "d.txt"
    write_rew_txt(str(p), f, h)
    g = to_grid(read_rew_txt(str(p)), make_grid(ppo=96))
    gd = -np.gradient(g.phi, 2 * np.pi * g.f)
    assert abs(np.median(gd) - tau) < 2e-5
    assert abs(g.mag[100] - 0.5) < 1e-3


def _two_way(tmp_path, tweeter_extra_ms=0.0, invert_tweeter=False, base=None):
    f = make_grid(20, 20000, 48)
    tw = Channel("Tw", "L", "tweeter", hp=FilterSpec("linkwitz_riley", 3000, 24))
    mb = Channel("Mb", "L", "midbass", lp=FilterSpec("linkwitz_riley", 3000, 24), hp=FilterSpec("linkwitz_riley", 80, 24))
    for ch, d, fs, inv, extra in ((tw, 1.0, 1500, invert_tweeter, tweeter_extra_ms), (mb, 1.0, 60, False, 0.0)):
        h = synth_channel(ch, f, d, 0.0, fs, inv, extra)
        path = tmp_path / f"{ch.name}.txt"
        write_rew_txt(str(path), f, h)
        ch.file = str(path)
    if base:
        tw.base_delay_ms, tw.base_pol = base
    return Project("t", [tw, mb], Settings(scene_priority=0.0))


def test_crossover_coherence_improves(tmp_path):
    p = _two_way(tmp_path, tweeter_extra_ms=0.4)
    r = optimize(p, load_responses(p))
    assert r.pairs[0].mean_after > 0.99
    assert r.pairs[0].mean_after > r.pairs[0].mean_before


def test_inverted_driver_is_detected(tmp_path):
    p = _two_way(tmp_path, invert_tweeter=True)
    r = optimize(p, load_responses(p))
    assert r.pairs[0].mean_before < 0.5
    assert r.pairs[0].mean_after > 0.99
    # инверсия устраняется либо полярностью, либо rotation — главное, что сумма синфазна


def test_independent_of_dsp_state_at_measurement(tmp_path):
    a = _two_way(tmp_path / ".." / "a" if False else tmp_path)
    ra = optimize(a, load_responses(a))
    # тот же замер, но снятый при задержке твитера 1 мс и инверсии в DSP
    sub = tmp_path / "b"
    sub.mkdir()
    b = _two_way(sub, tweeter_extra_ms=1.0, invert_tweeter=True, base=(1.0, 1))
    rb = optimize(b, load_responses(b))
    da = {c.name: c for c in ra.channels}
    db = {c.name: c for c in rb.channels}
    for n in ("Tw", "Mb"):
        assert abs(da[n].delay_ms - db[n].delay_ms) < 0.05
        assert da[n].pol_deg == db[n].pol_deg
    assert rb.pairs[0].mean_after > 0.99


def test_demo_9_channels(tmp_path):
    p = make_demo_project(str(tmp_path))
    assert len(p.channels) == 9
    r = optimize(p, load_responses(p))
    assert r.summary["coh_after"] > 0.97
    assert r.summary["lr_after"] < 0.05  # мс: L/R приход совпадает
    lo, hi = p.settings.rear_lag_min_ms, p.settings.rear_lag_max_ms
    for _, _, lag in r.rear:
        assert lo - 0.15 <= lag <= hi + 0.15
    for c in r.channels:
        assert 0 <= c.delay_ms <= p.settings.delay_max_ms + 1e-9
        assert c.pol_deg in (0, 180)
        assert c.rot_deg % 6 == 0 and 0 <= c.rot_deg <= 354
    assert min(c.delay_ms for c in r.channels) == 0.0
    # переносимость проекта
    path = tmp_path / "p.ppilot"
    p.save(str(path))
    q = Project.load(str(path))
    assert len(q.channels) == 9 and q.channels[0].hp.kind == p.channels[0].hp.kind


# --- phase rotation Awave A10D: контрольные значения из реальных замеров мидбаса (REW .mdat) ---
# {угол: {частота Гц: Δφ относительно 0°, градусы}}
A10D_MEASURED = {
    144: {100: -6.9, 200: -13.7, 300: -21.7, 500: -38.0},
    180: {100: -14.3, 200: -29.7, 300: -47.8, 500: -94.6},
    216: {100: -29.3, 200: -66.6, 300: -119.1, 500: 130.9},
    252: {100: -63.2, 200: -169.5, 300: 108.0, 500: 53.9},
    288: {100: -161.5, 200: 75.2, 300: 45.1, 500: 25.3},
    324: {100: 79.4, 200: 34.0, 300: 21.8, 500: 12.2},
}


def test_a10d_rotation_matches_measurements():
    from phasepilot.core.dsp import rotation_phase

    for ang, pts in A10D_MEASURED.items():
        for fr, meas in pts.items():
            model = np.degrees(rotation_phase(np.array([float(fr)]), ang, 1000.0, "a10d")[0])
            err = abs(np.degrees(np.angle(np.exp(1j * np.radians(model - meas)))))
            assert err < 5.0, (ang, fr, model, meas)


def test_a10d_rotation_periodic_and_allpass():
    from phasepilot.core.dsp import rotation_phase

    f = np.geomspace(20, 20000, 50)
    assert np.allclose(rotation_phase(f, 360.0, 1000.0, "a10d"), 0.0)
    ph = rotation_phase(f, 180.0, 1000.0, "a10d")
    assert np.all(np.diff(ph) <= 1e-9) and -2 * np.pi - 1e-6 <= ph.min()  # монотонно, до −360°


def test_negative_delay_reference(tmp_path):
    f = make_grid(20, 20000, 48)
    h = np.exp(-2j * np.pi * f * (-0.3e-3))  # опора «позже» сигнала
    p = tmp_path / "neg.txt"
    write_rew_txt(str(p), f, h)
    g = to_grid(read_rew_txt(str(p)), make_grid(ppo=96))
    gd = -np.gradient(g.phi, 2 * np.pi * g.f)
    assert abs(np.median(gd) + 0.3e-3) < 2e-5


def test_aliasing_check_ignores_noise_floor():
    from phasepilot.core.rew_io import Measurement, check_aliasing

    rng = np.random.default_rng(1)
    f = 0.366 * (np.arange(54000) + 1)
    mag = np.where(f < 1000, 100.0, 20.0)  # тихая часть выше 1 кГц
    ph = np.where(f < 1000, -360 * f * 0.002, rng.uniform(-180, 180, f.size))
    ph = (ph + 180) % 360 - 180
    assert check_aliasing(Measurement(f, mag, ph)) is False


def test_arrival_estimate_matches_geometry(tmp_path):
    """Время прихода (по избыточной фазе) совпадает с расстоянием/c + loopback для всех типов излучателей."""
    from phasepilot.core.demo import _GEOM, C_SOUND, LOOPBACK_MS
    from phasepilot.core.optimizer import Optimizer

    p = make_demo_project(str(tmp_path))
    o = Optimizer(p, load_responses(p))
    for k, c in enumerate(o.chs):
        truth = _GEOM[c.name][0] / C_SOUND * 1e3 + LOOPBACK_MS
        assert abs(o.arr0[k] * 1e3 - truth) < 0.1, (c.name, o.arr0[k] * 1e3, truth)


@pytest.mark.parametrize("flip", [False, True])
def test_lr_pair_recovers_known_offset(tmp_path, flip):
    """Две одинаковые полосы L/R на разном расстоянии: задержки и полярность восстанавливаются."""
    f = make_grid(2, 20000, 48)
    base = dict(hp=FilterSpec("linkwitz_riley", 80, 24), lp=FilterSpec("linkwitz_riley", 3000, 24))
    L = Channel("L", "L", "midbass", **base)
    R = Channel("R", "R", "midbass", **base)
    write_rew_txt(str(tmp_path / "l.txt"), f, synth_channel(L, f, 1.00, 0.0, 60, False))
    write_rew_txt(str(tmp_path / "r.txt"), f, synth_channel(R, f, 1.25, 0.0, 60, flip))
    L.file, R.file = str(tmp_path / "l.txt"), str(tmp_path / "r.txt")
    r = optimize(Project("t", [L, R], Settings(scene_priority=1.0)), load_responses(Project("t", [L, R])))
    cl, cr = r.channels
    assert abs((cr.delay_ms - cl.delay_ms) - (-0.25 / 343 * 1e3)) < 0.06  # дальний канал задерживается меньше
    assert (cl.pol_deg != cr.pol_deg) == flip
    assert abs(r.lr[0][4]) < 0.05
