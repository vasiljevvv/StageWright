"""Форматы текстового экспорта REW: разделители, десятичная запятая, кодировки, переводы строк."""
import numpy as np
import pytest

from phasepilot.core.rew_io import RewFormatError, load_measurement

F = np.geomspace(20, 20000, 200)
MAG = 90 - 2 * np.log10(F / 1000) ** 2
PH = ((-F * 0.001 * 360 + 180) % 360) - 180
HDR = ["* Measurement data measured by REW V5.31", "* Source: ASIO, Loopback", "* Freq(Hz), SPL(dB), Phase(degrees)"]


def _rows(fmt):
    return [fmt.format(a=a, b=b, c=c) for a, b, c in zip(F, MAG, PH)]


CASES = {
    "comma_space": (lambda: _rows("{a:.4f}, {b:.3f}, {c:.2f}"), "utf-8", "\n"),
    "comma_nospace": (lambda: _rows("{a:.4f},{b:.3f},{c:.2f}"), "utf-8", "\n"),
    "comma_space_crlf": (lambda: _rows("{a:.4f}, {b:.3f}, {c:.2f}"), "utf-8", "\r\n"),
    "tab": (lambda: _rows("{a:.4f}\t{b:.3f}\t{c:.2f}"), "utf-8", "\n"),
    "space": (lambda: _rows("{a:.4f} {b:.3f} {c:.2f}"), "utf-8-sig", "\n"),
    "ru_decimal_space": (lambda: [r.replace(".", ",") for r in _rows("{a:.4f} {b:.3f} {c:.2f}")], "utf-8", "\n"),
    "ru_decimal_tab": (lambda: [r.replace(".", ",") for r in _rows("{a:.4f}\t{b:.3f}\t{c:.2f}")], "utf-8", "\n"),
    "ru_semicolon": (lambda: [r.replace(".", ",") for r in _rows("{a:.4f};{b:.3f};{c:.2f}")], "utf-8", "\n"),
    "cp1251_comment": (lambda: ["* Примечание: замер салона"] + _rows("{a:.4f}, {b:.3f}, {c:.2f}"), "cp1251", "\n"),
    "utf16": (lambda: _rows("{a:.4f}\t{b:.3f}\t{c:.2f}"), "utf-16", "\r\n"),
}


@pytest.mark.parametrize("name", list(CASES))
def test_formats(tmp_path, name):
    rows, enc, nl = CASES[name]
    p = tmp_path / f"{name}.txt"
    p.write_bytes(nl.join(HDR + rows()).encode(enc))
    m = load_measurement(str(p), 0)
    assert len(m.freq) == 200
    assert np.allclose(m.mag_db, MAG, atol=0.01) and np.allclose(m.phase_deg, PH, atol=0.01)


def test_no_phase_message(tmp_path):
    p = tmp_path / "nophase.txt"
    p.write_text("\n".join(HDR[:2] + _rows("{a:.4f}, {b:.3f}")) if False else "\n".join(f"{a:.3f}, {b:.2f}" for a, b in zip(F, MAG)))
    with pytest.raises(RewFormatError, match="фаз"):
        load_measurement(str(p), 0)
