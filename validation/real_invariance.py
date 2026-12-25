"""Реальные REW-замеры: инвариантность оценки прихода к phase rotation.

Один и тот же мидбас снят при 11 углах rotation (0…324° и «L»≈360°). Состояние DSP при замере известно (угол).
После вычитания модели rotation время прихода должно совпасть у всех 11 замеров. Разброс = суммарная ошибка
оценки прихода + модели rotation при реальных данных (шум, фильтры DSP, реальные динамики).
Запуск: python validation/real_invariance.py <root> <file.mdat>
"""
import sys

root, path = sys.argv[1], sys.argv[2]
sys.path.insert(0, root)
import numpy as np  # noqa: E402

from phasepilot.core.model import Channel, Project, Settings  # noqa: E402
from phasepilot.core.optimizer import Optimizer  # noqa: E402
from phasepilot.core.rew_io import load_measurement, make_grid, read_rew_mdat, to_grid  # noqa: E402

ms = read_rew_mdat(path)
angles = []
for m in ms:
    angles.append(360.0 if m.title.strip().upper() == "L" else float(m.title))
g = make_grid(ppo=96)
res = []
for i, (m, a) in enumerate(zip(ms, angles)):
    ch = Channel("mb", "L", "midbass", base_rot=float(a % 360))
    p = Project("x", [ch], Settings())
    r = to_grid(load_measurement(path, i), g)
    o = Optimizer(p, [r])
    res.append(o.arr0[0] * 1e3)
res = np.array(res)
print("углы:", angles)
print("приход, мс:", np.round(res, 4))
print("разброс max-min: %.4f мс, СКО: %.4f мс, медиана: %.4f мс" % (res.max() - res.min(), res.std(), np.median(res)))
print("отклонение от медианы: макс %.4f мс" % np.abs(res - np.median(res)).max())
