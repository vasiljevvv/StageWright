"""Перекрёстная проверка модели phase rotation на реальных замерах (REW .mdat, 11 углов).

Параметры модели (F0, T, Q) подбираются по части углов и проверяются на НЕ участвовавших углах (leave-out).
Показывает, что форма модели обобщается на новые углы, а не подогнана под набор.  python validation/real_rotation_cv.py <mdat>
"""
import itertools
import sys

sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), ".."))
import numpy as np  # noqa: E402

from phasepilot.core.calibrate import fit_rotation  # noqa: E402
from phasepilot.core.dsp import rotation_phase  # noqa: E402
from phasepilot.core.rew_io import load_measurement, make_grid, read_rew_mdat, to_grid  # noqa: E402

path = sys.argv[1]
ms = read_rew_mdat(path)
ang = [360.0 if m.title.strip().upper() == "L" else float(m.title) for m in ms]
g = make_grid(20.0, 20000.0, 96)
resp = [to_grid(load_measurement(path, i), g) for i in range(len(ms))]
ref = resp[0]
H0 = ref.mag * np.exp(1j * ref.phi)
data = []
for r, a in zip(resp[1:], ang[1:]):
    a = a % 360.0
    if a == 0.0:
        continue
    ok = (r.mag >= r.mag.max() * 0.1) & (ref.mag >= ref.mag.max() * 0.1) & (g >= 30.0)
    ratio = np.where(ok, r.mag * np.exp(1j * r.phi) / H0, 1.0)
    w = np.where(ok, np.sqrt(r.mag * ref.mag) / np.sqrt(r.mag.max() * ref.mag.max()), 0.0)
    data.append((a, ratio, w))


def rms_for(params, items):
    out = []
    for a, o, w in items:
        e = np.angle(o * np.exp(-1j * rotation_phase(g, a, 0.0, "a10d", params)))
        out.append(np.degrees(np.sqrt(np.sum(w * e * e) / np.sum(w))))
    return np.array(out)


rng = np.random.default_rng(0)
idx = np.arange(len(data))
rows = []
for trial in range(12):  # 12 случайных разбиений 5/5: подбор по одной половине, проверка по другой
    perm = rng.permutation(idx)
    tr, te = perm[: len(idx) // 2], perm[len(idx) // 2 :]
    (F0, T, Q), sd, _ = fit_rotation(g, [data[i][1] for i in tr], [data[i][0] for i in tr], [data[i][2] for i in tr])
    d = rms_for(None, [data[i] for i in te])
    f_ = rms_for((F0, T, Q), [data[i] for i in te])
    rows.append((d.mean(), f_.mean(), F0, T, Q))
rows = np.array(rows)
print("Фаза rotation vs замер (СКО по полосе, °) на НЕ использованных в подборе углах (12 разбиений):")
print("  модель по умолчанию      : %.2f° (min %.2f, max %.2f)" % (rows[:, 0].mean(), rows[:, 0].min(), rows[:, 0].max()))
print("  подобрана по другой части: %.2f° (min %.2f, max %.2f)" % (rows[:, 1].mean(), rows[:, 1].min(), rows[:, 1].max()))
print("  F0 разброс: %.0f…%.0f Гц, T: %.1f…%.1f, Q: %.2f…%.2f" % (rows[:, 2].min(), rows[:, 2].max(), rows[:, 3].min(), rows[:, 3].max(), rows[:, 4].min(), rows[:, 4].max()))
