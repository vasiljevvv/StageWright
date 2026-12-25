"""Независимая проверка Stagewright на ваших замерах REW (.mdat).

Запуск:   python tools/validate_mdat.py путь\\к\\файлу.mdat  [номер_измерения_для_0°]

Сценарий: один и тот же динамик измерен при разных значениях phase rotation (A10D).
  1) Время прихода после вычитания известного rotation должно быть одинаковым → печатаем разброс.
  2) Измерение с rotation 0° берётся как «левый» канал, остальные — как «правый» с добавленной
     известной задержкой и инверсией. Программа должна вернуть задержку/полярность так, чтобы
     отклики совпали; проверка — по кросс-корреляции и когерентности, а не по оценкам самой программы.
В имени/описании измерений должен быть угол rotation (как «0», «36», «72»…), иначе угол берётся по порядку 0,36,72…
"""
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from phasepilot.core.dsp import rotation_phase  # noqa: E402
from phasepilot.core.model import Channel, FilterSpec, Project  # noqa: E402
from phasepilot.core.optimizer import Optimizer, optimize  # noqa: E402
from phasepilot.core.rew_io import Measurement, make_grid, read_rew_mdat, to_grid  # noqa: E402


def angle_of(m, i):
    mt = re.fullmatch(r"\s*(\d+(?:[.,]\d+)?)\s*°?\s*", m.title or "")
    return float(mt.group(1).replace(",", ".")) % 360 if mt else float((6 * 6 * i) % 360)


def main(path):
    ms = read_rew_mdat(path)
    angs = [angle_of(m, i) for i, m in enumerate(ms)]
    print(f"Измерений в файле: {len(ms)}; углы rotation: {angs}")
    grid = make_grid(ppo=96)
    f = ms[0].freq
    lp = FilterSpec("linkwitz_riley", 500, 24)

    chans = [Channel(f"m{i}", "L", "midbass", base_rot=a, lp=lp) for i, a in enumerate(angs)]
    resp = [to_grid(m, grid) for m in ms]
    o = Optimizer(Project("v", chans), resp)
    a = np.array(o.arr0) * 1e3
    print(f"\n[1] Время прихода одного динамика при разных rotation: среднее {a.mean():.3f} мс, "
          f"СКО {a.std():.3f} мс, размах {a.max() - a.min():.3f} мс")

    band = (f >= 40) & (f <= 600)
    wgt = band * (10 ** (ms[0].mag_db / 20)) ** 2
    cplx = lambda m: 10 ** (m.mag_db / 20) * np.exp(1j * np.deg2rad(m.phase_deg))  # noqa: E731
    rot = lambda d: np.exp(1j * rotation_phase(f, d, 1000.0, "a10d"))  # noqa: E731

    def xlag(x, y):
        w = np.zeros_like(f)
        t = np.log2(f[band] / 40.0) / np.log2(15.0)
        w[band] = np.sin(np.pi * t) ** 2
        spec = np.conj(x) * y * w
        df = f[1] - f[0]
        n = int(round(24000 / df))
        s = np.zeros(n + 1, complex)
        s[: min(len(spec), n + 1)] = spec[: n + 1]
        ir = np.fft.irfft(s)
        i = int(np.argmax(np.abs(ir)))
        y0, y1, y2 = abs(ir[i - 1]), abs(ir[i]), abs(ir[(i + 1) % len(ir)])
        fr = 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2) if (y0 - 2 * y1 + y2) else 0.0
        idx = i + fr
        idx = idx - len(ir) if idx > len(ir) / 2 else idx
        return idx / (df * len(ir))

    coh = lambda x, y: float(np.sum(wgt * abs(x + y) ** 2) / np.sum(wgt * (abs(x) + abs(y)) ** 2))  # noqa: E731

    ref = next((i for i, a_ in enumerate(angs) if a_ == 0.0), 0)
    print(f"\n[2] «Левый» = измерение {ref + 1} (rotation {angs[ref]:.0f}°). «Правый» = остальные + известная задержка/инверсия.")
    print("    θ_R   доп.зад  инв | сдвиг R−L до → после, мс | когерентность до → после")
    la_all, ca_all = [], []
    for k, ak in enumerate(angs):
        if k == ref:
            continue
        for d in (0.3, 1.0, 2.5):
            for flip in (False, True):
                ph = (ms[k].phase_deg - 360.0 * f * d * 1e-3 + (180.0 if flip else 0.0) + 180) % 360 - 180
                mR = Measurement(f, ms[k].mag_db, ph, "R")
                prj = Project("v", [Channel("L", "L", "midbass", base_rot=angs[ref], lp=lp),
                                    Channel("R", "R", "midbass", base_rot=ak, lp=lp)])
                r = optimize(prj, [resp[ref], to_grid(mR, grid)])
                cl, cr = r.channels
                fin = lambda h, b, c: (h / rot(b) * rot(c.rot_deg) * np.exp(-2j * np.pi * f * c.delay_ms * 1e-3)  # noqa: E731
                                        * (-1.0 if c.pol_deg else 1.0))
                L0, R0 = cplx(ms[ref]) / rot(angs[ref]), cplx(mR) / rot(ak)
                L1, R1 = fin(cplx(ms[ref]), angs[ref], cl), fin(cplx(mR), ak, cr)
                lb, la, cb, ca = xlag(L0, R0) * 1e3, xlag(L1, R1) * 1e3, coh(L0, R0), coh(L1, R1)
                la_all.append(abs(la))
                ca_all.append(ca)
                print(f"    {ak:3.0f}°  {d:4.1f} мс  {'да ' if flip else 'нет'} | {lb:+7.3f} → {la:+7.3f}        | {cb:5.2f} → {ca:5.2f}")
    print(f"\nИТОГ: |сдвиг после| среднее {np.mean(la_all):.3f} мс, макс {np.max(la_all):.3f} мс; "
          f"когерентность после: мин {np.min(ca_all):.3f}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1])
