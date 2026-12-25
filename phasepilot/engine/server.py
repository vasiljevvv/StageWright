"""Вычислительный модуль Stagewright — отдельный процесс, не зависящий от интерфейса.

Протокол: одна JSON-строка (ASCII) на сообщение, stdin → engine, engine → stdout.

  запрос : {"id": 7, "cmd": "calculate", "args": {...}}
  ответы : {"type": "ready", "version": "..."}                     — один раз, когда модуль прогрет
           {"type": "progress", "id": 7, "msg": "...", "frac": 0.4}
           {"type": "result",   "id": 7, "data": {...}}
           {"type": "error",    "id": 7, "msg": "...", "user": true|false}

Команды: ping, inspect, demo, calculate, shutdown. Модуль завершается при закрытии stdin.
Всё, что не протокол, уходит в stderr (интерфейс пишет его в лог).
"""
from __future__ import annotations

import json
import sys
import traceback


class UserError(Exception):
    """Ошибка, понятная пользователю (плохой файл, неверные параметры) — без трассировки."""


def _round_list(a, nd=3):
    return [round(float(x), nd) for x in a]


def result_to_dict(result, project) -> dict:
    """Сериализует Result в JSON-совместимый словарь (всё, что нужно интерфейсу для показа и экспорта)."""
    import csv
    import io

    import numpy as np

    from ..core.model import DRIVERS
    from ..core.report import build_text, settings_rows

    db = lambda h: 20 * np.log10(np.maximum(np.abs(h), 1e-9))  # noqa: E731
    sums = {}
    for side, (before, after) in result.sums.items():
        item = {"before": _round_list(db(before), 2), "after": _round_list(db(after), 2), "after_rear": None}
        if side in result.sums_all:
            a_all = result.sums_all[side][1]
            if not np.allclose(a_all, after):
                item["after_rear"] = _round_list(db(a_all), 2)
        sums[side] = item

    target_curve = None
    if result.gains and result.gains.get("target_db") and sums:
        side = next(iter(sums))
        fa = np.asarray(result.f)
        m = (fa >= 200) & (fa <= 2000)
        t = np.asarray(result.gains["target_db"])
        off = result.gains.get("target_offset_db")
        if off is None:
            off = float(np.mean(np.asarray(sums[side]["after"])[m]) - np.mean(t[m]))
        target_curve = _round_list(t + off, 2)

    rows = settings_rows(result)
    buf = io.StringIO()
    w = csv.writer(buf, delimiter=";", lineterminator="\r\n")
    w.writerow(["Канал", "Сторона", "Излучатель", "Задержка, ms", "Полярность", "Phase rotation", "Gain, dB"])
    w.writerows(rows)

    sm = result.summary
    return {
        "rows": [list(r) for r in rows],
        "csv_text": buf.getvalue(),
        "report_text": build_text(result, project),
        "summary": {k: (None if v is None else float(v)) for k, v in sm.items()},
        "warnings": list(result.warnings),
        "scene": result.scene,
        "target_curve": target_curve,
        "gains": None if not result.gains else {
            "channels": result.gains["channels"], "quietest": result.gains["quietest"],
            "fit": result.gains.get("fit")},
        "f": _round_list(result.f, 3),
        "sums": sums,
        "pairs": [
            {
                "a": p.a_name, "b": p.b_name, "fc": float(p.fc),
                "f": _round_list(p.f, 3),
                "before": _round_list(p.coh_before, 4), "after": _round_list(p.coh_after, 4),
                "mean_before": round(float(p.mean_before), 4), "mean_after": round(float(p.mean_after), 4),
                "dip_before_db": round(10 * float(np.log10(max(float(np.min(p.coh_before)), 1e-6))), 2),
                "dip_after_db": round(10 * float(np.log10(max(float(np.min(p.coh_after)), 1e-6))), 2),
            }
            for p in result.pairs
        ],
        "lr": [
            {"driver": DRIVERS.get(d, d), "left": nl, "right": nr, "before": round(float(b), 4), "after": round(float(a), 4)}
            for d, nl, nr, b, a in result.lr
        ],
        "rear": [{"name": n, "before": round(float(b), 4), "after": round(float(a), 4)} for n, b, a in result.rear],
        "channels": [
            {
                "name": c.name, "side": c.side, "driver": c.driver, "delay_ms": c.delay_ms,
                "pol_deg": c.pol_deg, "rot_deg": c.rot_deg, "gain_db": c.gain_db,
                "arrival_before_ms": round(float(c.arrival_before_ms), 4),
                "arrival_after_ms": round(float(c.arrival_after_ms), 4),
            }
            for c in result.channels
        ],
    }


# ---------------------------------------------------------------------------
# Обработчики команд
# ---------------------------------------------------------------------------
def h_ping(args, progress):
    return {"pong": True}


def h_inspect(args, progress):
    """Проверка файла замера: формат, число точек, список измерений внутри .mdat."""
    from ..core.rew_io import RewFormatError, check_aliasing, read_rew_mdat, read_rew_txt

    path = args.get("path", "")
    try:
        if path.lower().endswith(".mdat"):
            ms = read_rew_mdat(path)
            want = int(args.get("index", -1))
            idx = min(max(want, 0), len(ms) - 1)
            m, kind, titles = ms[idx], "mdat", [mm.title for mm in ms]
        else:
            m, kind, titles, idx = read_rew_txt(path), "txt", [], 0
    except (OSError, RewFormatError) as e:
        raise UserError(str(e)) from e
    return {
        "kind": kind, "titles": titles, "index": idx, "n": int(len(m.freq)),
        "f_lo": float(m.freq[0]), "f_hi": float(m.freq[-1]), "aliasing": bool(check_aliasing(m)),
        "meta": m.meta or {},
    }


def h_inspect_target(args, progress):
    """Проверка файла целевой кривой; возвращает прореженную кривую для предпросмотра."""
    import numpy as np

    from ..core.levels import read_target
    from ..core.rew_io import RewFormatError

    try:
        f, db = read_target(args.get("path", ""))
    except (OSError, RewFormatError) as e:
        raise UserError(str(e)) from e
    g = np.geomspace(max(float(f[0]), 1.0), float(f[-1]), 120)
    return {"n": int(len(f)), "f_lo": float(f[0]), "f_hi": float(f[-1]),
            "f": _round_list(g, 2), "db": _round_list(np.interp(np.log(g), np.log(f), db), 2)}


def h_preview(args, progress):
    """Прореженная АЧХ замера для предпросмотра (120 точек, лог-сетка 20 Hz – 20 kHz)."""
    import numpy as np

    from ..core.rew_io import RewFormatError, load_measurement

    try:
        m = load_measurement(args["path"], int(args.get("index", -1)), need_phase=False)
    except (OSError, RewFormatError) as e:
        raise UserError(str(e)) from e
    g = np.geomspace(20.0, 20000.0, 120)
    ok = (g >= float(m.freq[0])) & (g <= float(m.freq[-1]))
    db = np.interp(np.log(g), np.log(m.freq), m.mag_db)
    return {"f": _round_list(g[ok], 2), "db": _round_list(db[ok], 2), "snr_db": float(m.meta.get("snr_db", 0.0))}


def h_demo(args, progress):
    from ..core.demo import make_demo_project

    project = make_demo_project(args["dir"], args.get("preset", "3way_rear_sub1"))
    return {"project": project.to_dict()}


def h_demo_v1(args, progress):
    from ..core.demo import make_demo_v1

    project = make_demo_v1(args["dir"], args.get("preset", "3way_rear_sub1"))
    return {"project": project.to_dict()}


def h_calculate(args, progress):
    from ..core.model import Project
    from ..core.optimizer import finalize_levels, load_responses, optimize, prepare_levels

    project = Project.from_dict(args["project"])
    try:
        responses = load_responses(project, progress)
        responses, gains = prepare_levels(project, responses, progress)
        result = optimize(project, responses, progress, gains)
        if gains:  # второй проход: сумма каналов → целевая кривая
            fin = finalize_levels(project, responses, gains, result)
            if fin is not None:
                result = optimize(project, fin[0], progress, fin[1])
            else:
                result.gains = gains
    except (ValueError, OSError) as e:
        raise UserError(str(e)) from e
    return result_to_dict(result, project)


def h_autotune(args, progress):
    """Автонастройка 1.0: кроссоверы + EQ + согласование + gain + защита от клипа. Возвращает результат расчёта и раздел `tune`."""
    from ..core.autotune import autotune
    from ..core.model import Project

    project = Project.from_dict(args["project"])
    try:
        result, tune, proj = autotune(project, progress)
    except (ValueError, OSError) as e:
        raise UserError(str(e)) from e
    d = result_to_dict(result, proj)
    d["tune"] = tune
    _LAST["result"], _LAST["name"] = d, project.name
    return d


_LAST: dict = {}  # последний результат автонастройки (для PDF-отчёта без повторной пересылки данных)


def h_pdf_report(args, progress):
    from .. import __version__
    from ..core.pdf_report import build_pdf

    if "result" not in _LAST:
        raise UserError("Сначала выполните автонастройку: отчёт строится по её результату.")
    try:
        return {"path": build_pdf(_LAST["result"], args.get("name") or _LAST["name"], args["path"], __version__)}
    except OSError as e:
        raise UserError(f"Не удалось записать отчёт: {e}") from e


def h_verify(args, progress):
    """Сравнение новых замеров (после ввода настроек в DSP) с прогнозом."""
    from ..core.model import Project
    from ..core.verify import verify

    project = Project.from_dict(args["project"])
    applied = [tuple([float(a[0]), int(a[1]), float(a[2])] + ([float(a[3])] if len(a) > 3 else [])) for a in args["applied"]]
    new = [(x.get("file", ""), int(x.get("index", -1))) for x in args["new"]]
    try:
        return verify(project, applied, new, progress)
    except (ValueError, OSError) as e:
        raise UserError(str(e)) from e


def h_verify_tune(args, progress):
    """Проверка после настройки 1.0: новые замеры излучателей против прогноза."""
    from ..core.model import Project
    from ..core.verify_tune import verify_tune

    project = Project.from_dict(args["project"])
    new = [(x.get("file", ""), int(x.get("index", -1))) for x in args["new"]]
    try:
        return verify_tune(project, args["result"], new, progress)
    except (ValueError, OSError) as e:
        raise UserError(str(e)) from e


def h_calibrate_rotation(args, progress):
    from ..core.calibrate import calibrate
    from ..core.rew_io import RewFormatError

    try:
        r = calibrate(args["entries"], progress=progress)
        r["sd"] = [None if x != x else x for x in r["sd"]]  # NaN недопустим в JSON
        return r
    except (ValueError, OSError, RewFormatError) as e:
        raise UserError(str(e)) from e


def h_compare(args, progress):
    from ..core.compare import compare
    from ..core.model import Project
    from ..core.optimizer import load_responses, prepare_levels

    project = Project.from_dict(args["project"])
    try:
        responses, _ = prepare_levels(project, load_responses(project, progress), progress)
        return compare(project, responses, args.get("variants"), progress)
    except (ValueError, OSError) as e:
        raise UserError(str(e)) from e


HANDLERS = {
    "ping": h_ping, "inspect": h_inspect, "inspect_target": h_inspect_target, "demo": h_demo, "calculate": h_calculate, "autotune": h_autotune, "demo_v1": h_demo_v1, "preview": h_preview,
    "verify": h_verify, "verify_tune": h_verify_tune, "pdf_report": h_pdf_report, "calibrate_rotation": h_calibrate_rotation, "compare": h_compare,
}


# ---------------------------------------------------------------------------
def main() -> None:
    out = sys.stdout.buffer
    inp = sys.stdin.buffer
    sys.stdout = sys.stderr  # случайные print() не должны портить протокол

    def send(obj) -> None:
        try:
            out.write((json.dumps(obj, ensure_ascii=True, separators=(",", ":")) + "\n").encode("ascii"))
            out.flush()
        except (BrokenPipeError, OSError):
            raise SystemExit(0)  # интерфейс закрыт — завершаемся молча

    from .. import __version__

    # Прогрев: тяжёлые импорты выполняются сразу, пока пользователь ещё заполняет каналы в интерфейсе.
    import numpy  # noqa: F401

    from ..core import demo, optimizer, report, rew_io  # noqa: F401

    send({"type": "ready", "version": __version__})

    for raw in iter(inp.readline, b""):
        raw = raw.strip()
        if not raw:
            continue
        try:
            req = json.loads(raw.decode("utf-8"))
            rid, cmd, args = req.get("id"), req.get("cmd"), req.get("args") or {}
        except (ValueError, AttributeError):
            send({"type": "error", "id": None, "msg": "Некорректный запрос", "user": False})
            continue
        if cmd == "shutdown":
            send({"type": "result", "id": rid, "data": {}})
            break
        handler = HANDLERS.get(cmd)
        if handler is None:
            send({"type": "error", "id": rid, "msg": f"Неизвестная команда: {cmd}", "user": False})
            continue
        try:
            data = handler(args, lambda msg, frac=0.0, _rid=rid: send(
                {"type": "progress", "id": _rid, "msg": msg, "frac": round(float(frac), 3)}))
            send({"type": "result", "id": rid, "data": data})
        except UserError as e:
            send({"type": "error", "id": rid, "msg": str(e), "user": True})
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            send({"type": "error", "id": rid, "msg": f"{type(e).__name__}: {e}", "user": False})


if __name__ == "__main__":
    main()
