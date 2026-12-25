"""Реальный проект REW с лог-сеткой (PORECNEV_A.mdat). Тест пропускается, если файла нет (он не входит в репозиторий)."""
import glob
import os

import numpy as np
import pytest

PATHS = glob.glob("/mnt/user-data/attachments/*/*PORECNEV_A.mdat") + [os.environ.get("PORECNEV_MDAT", "")]
PATH = next((p for p in PATHS if p and os.path.isfile(p)), None)
pytestmark = pytest.mark.skipif(PATH is None, reason="нет реального файла PORECNEV_A.mdat")


def test_log_spaced_project_reads_and_delays_agree():
    from phasepilot.core.rew_io import check_aliasing, estimate_bulk_delay, read_rew_mdat

    ms = read_rew_mdat(PATH)
    assert [m.title for m in ms] == ["RM", "LM", "LT", "RT", "LR", "RR", "LM", "SW", "LT6", "RT6"]
    assert all(m.meta["log_spaced"] and not check_aliasing(m) for m in ms)
    d = {i: estimate_bulk_delay(m.freq, m.mag_db, m.phase_deg) * 1e3 for i, m in enumerate(ms)}
    # широкополосные каналы: фазовый наклон совпадает с задержкой REW (по IR/loopback) в пределах 0,03 мс
    for i in (0, 2, 3, 4, 8, 9):
        assert abs(d[i] - ms[i].meta["rew_delay_ms"]) < 0.03, (ms[i].title, d[i], ms[i].meta["rew_delay_ms"])
    # одно и то же излучатели, DSP delay уменьшен на 14 мс: разность должна быть 14,00 мс
    assert abs((d[2] - d[8]) - 14.0) < 0.01 and abs((d[3] - d[9]) - 14.0) < 0.01
