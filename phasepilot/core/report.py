"""Текстовый отчёт и CSV с рекомендуемыми настройками DSP."""
from __future__ import annotations

import csv

import numpy as np

from .model import DRIVERS, ROT_MODES, SIDES, Project
from .optimizer import Result


def settings_rows(result: Result):
    has_gain = bool(getattr(result, "gains", None))
    return [
        (c.name, SIDES.get(c.side, c.side), DRIVERS.get(c.driver, c.driver),
         f"{c.delay_ms:.2f}", f"{c.pol_deg}°", f"{c.rot_deg:.0f}°",
         f"{c.gain_db:+.1f}" if has_gain else "—")
        for c in result.channels
    ]


def write_csv(result: Result, path: str) -> None:
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh, delimiter=";")
        w.writerow(["Channel", "Side", "Driver", "Delay, ms", "Polarity", "Phase rotation", "Gain, dB"])
        w.writerows(settings_rows(result))


def build_text(result: Result, project: Project) -> str:
    s = project.settings
    L = []
    L.append(f"Stagewright — {project.name}")
    L.append("=" * 60)
    L.append("")
    L.append("РЕКОМЕНДУЕМЫЕ НАСТРОЙКИ DSP (абсолютные значения)")
    has_gain = bool(getattr(result, "gains", None))
    L.append(f"{'Channel':<18}{'Delay, ms':>13}{'Polarity':>12}{'Rotation':>10}" + (f"{'Gain, dB':>10}" if has_gain else ""))
    for c in result.channels:
        L.append(f"{c.name:<18}{c.delay_ms:>13.2f}{str(c.pol_deg) + '°':>12}{f'{c.rot_deg:.0f}°':>10}"
                 + (f"{c.gain_db:>+10.1f}" if has_gain else ""))
    if has_gain:
        g = result.gains
        L.append("")
        L.append(f"УРОВНИ (GAIN): уровень цели задаёт самый тихий излучатель «{g['quietest']}» (его gain 0 dB); остальные только уменьшены.")
        fit = g.get("fit")
        if fit:
            L.append(f"  Gain подобраны так, чтобы сумма каналов лежала на целевой кривой: отклонение суммы от цели "
                     f"{fit['rms_before_db']:.2f} → {fit['rms_after_db']:.2f} dB (rms, 30 Hz–16 kHz).")
            L.append("  Амплитуда суммы — по MMM (где есть), фаза — по свипу в точке прослушивания. Неровности внутри полосы gain не исправляет (нужен PEQ).")
        L.append(f"  {'Канал':<18}{'Полоса, Hz':>16}{'Уровень отн. цели':>20}{'Источник':>10}")
        for x in g["channels"]:
            src = "MMM" if x["source"] == "mmm" else "1 точка"
            L.append(f"  {x['name']:<18}{x['band'][0]:>7.0f}–{x['band'][1]:<8.0f}{x['level_db']:>+17.1f} dB{src:>10}")
        L.append(f"  Цель: {'заданная кривая' if g.get('target_db') else 'плоская'}; rear fill держится на {s.rear_offset_db:+.1f} dB относительно фронта.")
    L.append("")
    L.append("КРОССОВЕРЫ (когерентность суммы 0…1, 1 = полностью синфазно; провал — потеря суммы относительно идеального сложения, 0 dB = идеально)")
    if result.pairs:
        for p in result.pairs:
            dip = lambda c: 10.0 * float(np.log10(max(float(np.min(c)), 1e-6)))  # noqa: E731
            L.append(f"  {p.a_name} + {p.b_name} @ {p.fc:.0f} Hz: {p.mean_before:.2f} → {p.mean_after:.2f}"
                     f"  (худший провал суммы {dip(p.coh_before):.1f} → {dip(p.coh_after):.1f} dB)")
    else:
        L.append("  пары не найдены — проверьте частоты и типы фильтров")
    L.append("")
    L.append("СЦЕНА: разница прихода правый − левый, ms (0 = симметрично)")
    for drv, nl, nr, b, a in result.lr:
        L.append(f"  {DRIVERS.get(drv, drv)} ({nl} / {nr}): {b:+.2f} → {a:+.2f}")
    sc = result.scene
    if sc:
        L.append("")
        L.append("СЦЕНА: суммарные левая и правая стороны (без rear fill), до → после")
        L.append(f"  ITD (R позже L), 200–1600 Hz: {sc['itd_before_ms']:+.3f} → {sc['itd_after_ms']:+.3f} ms")
        for b in sc["bands"]:
            L.append(f"  {b['lo']:>4}–{b['hi']:<5} Hz: ILD {b['ild_before']:+.1f} → {b['ild_after']:+.1f} dB, "
                     f"когерентность L/R {b['coh_before']:.2f} → {b['coh_after']:.2f}")
        la = {(x['left'], x['right']): x for x in sc.get("levels_after", [])}
        if la:
            L.append("  Уровни пар (правый − левый, в рабочей полосе). Рекомендация — подстроить gain в DSP:")
            for x in la.values():
                if abs(x["diff_db"]) >= 1.0:
                    L.append(f"    {x['left']} / {x['right']} ({x['lo']:.0f}–{x['hi']:.0f} Hz): {x['diff_db']:+.1f} dB"
                             f" → убавить правый на {x['diff_db']:.1f} dB" if x["diff_db"] > 0 else
                             f"    {x['left']} / {x['right']} ({x['lo']:.0f}–{x['hi']:.0f} Hz): {x['diff_db']:+.1f} dB"
                             f" → убавить левый на {-x['diff_db']:.1f} dB")
                else:
                    L.append(f"    {x['left']} / {x['right']}: {x['diff_db']:+.1f} dB — в норме")
    if result.rear:
        L.append("")
        L.append(f"REAR FILL: запаздывание относительно фронта (цель {s.rear_lag_min_ms:.1f}–{s.rear_lag_max_ms:.1f} ms)")
        for name, b, a in result.rear:
            L.append(f"  {name}: {b:+.2f} → {a:+.2f} ms")
    if result.warnings:
        L.append("")
        L.append("ВНИМАНИЕ")
        L += [f"  • {w}" for w in result.warnings]
    L.append("")
    L.append("ПРИМЕЧАНИЯ")
    L.append(f"  • Модель phase rotation: {ROT_MODES.get(s.rot_mode, s.rot_mode)}. "
             "Убедитесь, что она соответствует вашему DSP; при расхождении смотрите результат повторного замера.")
    L.append("  • Полярность определена относительно соседних полос. Абсолютную полярность "
             "системы проверьте отдельно (импульс в REW должен быть положительным).")
    L.append("  • Расчёт по замеру в одной точке (место водителя). После применения настроек снимите замеры заново.")
    return "\n".join(L)
