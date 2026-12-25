from phasepilot.core.model import Channel


def test_level_offset():
    c = Channel(name="Sub", side="C", driver="sub")
    assert c.level_offset_db() == 0.0
    c.use_ch = 2
    assert abs(c.level_offset_db() - 6.0206) < 1e-3
    c.meas_ch, c.use_ch = 2, 1
    assert abs(c.level_offset_db() + 6.0206) < 1e-3


def test_scale_level_keeps_phase():
    import numpy as np
    from phasepilot.core.rew_io import GridResponse, scale_level
    f = np.geomspace(20, 200, 10)
    r = GridResponse(f, np.ones(10), np.zeros(10), ext={"f": f, "mag": np.ones(10), "phi": np.zeros(10)})
    o = scale_level(r, 6.0206)
    assert np.allclose(o.mag, 2.0, atol=1e-3) and np.allclose(o.ext["mag"], 2.0, atol=1e-3) and np.all(o.phi == 0)
