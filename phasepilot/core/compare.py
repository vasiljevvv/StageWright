"""Сравнение вариантов настройки на одних и тех же замерах (разный приоритет сцены, без rotation)."""
from __future__ import annotations

import copy

import numpy as np

from .model import Project
from .optimizer import Optimizer

DEFAULT_VARIANTS = (
    {"label": "Сцена 0.0 (только кроссоверы)", "scene_priority": 0.0},
    {"label": "Сцена 0.5", "scene_priority": 0.5},
    {"label": "Сцена 0.7 (по умолчанию)", "scene_priority": 0.7},
    {"label": "Сцена 1.0", "scene_priority": 1.0},
    {"label": "Без phase rotation", "use_rotation": False},
)


def compare(project: Project, responses: list, variants=None, progress=None) -> dict:
    variants = list(variants or DEFAULT_VARIANTS)
    out = []
    for i, v in enumerate(variants):
        p = Project.from_dict(copy.deepcopy(project.to_dict()))
        for k, val in v.items():
            if k != "label":
                setattr(p.settings, k, val)
        if progress:
            progress(f"Вариант {i + 1} из {len(variants)}: {v.get('label', '')}", i / len(variants))
        r = Optimizer(p, responses).run()
        sc = r.scene or {}
        out.append({
            "label": v.get("label", f"Вариант {i + 1}"),
            "coh_after": r.summary.get("coh_after"),
            "lr_after_ms": r.summary.get("lr_after"),
            "itd_after_ms": sc.get("itd_after_ms"),
            "rear_lag_ms": [float(a) for _, _, a in r.rear],
            "n_rot": int(sum(1 for c in r.channels if c.rot_deg)),
            "n_pol": int(sum(1 for c in r.channels if c.pol_deg)),
            "warnings": len(r.warnings),
            "channels": [[c.name, c.delay_ms, c.pol_deg, c.rot_deg] for c in r.channels],
        })
    best = None
    ok = [(i, x) for i, x in enumerate(out) if x["coh_after"] is not None and x["lr_after_ms"] is not None]
    if ok:
        # рекомендация: цена = (1 − когерентность) + |L/R|/0.2 ms + 0.005·число rotation; меньше — лучше
        best = min(ok, key=lambda t: (1 - t[1]["coh_after"]) + t[1]["lr_after_ms"] / 0.2 + 0.005 * t[1]["n_rot"])[0]
    return {"variants": out, "best": best}
