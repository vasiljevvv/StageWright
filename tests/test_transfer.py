import json

import pytest

from phasepilot.core.transfer import (TransferProfile, band_steps, builtin_profiles, channel_steps, fmt_value, powershell_script,
                                      profile_from_json, profile_to_json, rew_filter_text, sendkeys_escape)

BANDS = [{"kind": "peak", "freq": 1954, "gain_db": 2.4, "q": 3.45}, {"kind": "peak", "freq": 685, "gain_db": -3.1, "q": 2.61},
         {"kind": "highshelf", "freq": 8000, "gain_db": -0.0, "q": 0.71}]


def test_value_formats_match_dsp_grid():
    assert fmt_value("freq", 1954.4) == "1954" and fmt_value("gain", 2.4) == "2.4" and fmt_value("q", 3.45) == "3.45"
    assert fmt_value("gain", -0.0) == "0.0" and fmt_value("q", 3.45, ",") == "3,45"


def test_sendkeys_escaping():
    assert sendkeys_escape("+1.5") == "{+}1.5" and sendkeys_escape("a(b)") == "a{(}b{)}"


def test_awave_template_sequence():
    p = builtin_profiles()["awave"]
    st = band_steps(p, BANDS[0])
    texts = [s[1] for s in st if s[0] == "text"]
    assert texts == ["1954", "2.4", "3.45"] and [s[1] for s in st if s[0] == "keys"].count("{TAB}") == 3
    assert not p.calibrated  # шаблон помечен непроверенным


def test_negative_gain_has_no_plus_and_keeps_minus():
    st = band_steps(builtin_profiles()["awave"], BANDS[1])
    assert "-3.1" in [s[1] for s in st if s[0] == "text"]


def test_rew_text_format():
    t = rew_filter_text("Твитер лев", BANDS)
    assert "Filter  1: ON  PK" in t and "Fc    1954 Hz" in t and "Filter  3: ON  HS" in t and "Filter 31: None" in t


def test_profile_roundtrip_and_validation():
    p = builtin_profiles()["awave"]
    assert profile_from_json(profile_to_json(p)).per_band == p.per_band
    with pytest.raises(ValueError):
        profile_from_json(json.dumps({"per_band": [{"bogus": 1}]}))


def test_powershell_script_contents():
    ps = powershell_script(builtin_profiles()["generic"], [{"name": "О'Нил", "bands": BANDS}])
    assert "SendWait" in ps and "GetAsyncKeyState(0x1B)" in ps and "ConvertFrom-Json" in ps
    assert "О''Нил" in ps  # одинарная кавычка экранирована
    assert len(channel_steps(builtin_profiles()["generic"], BANDS)) > 20
