"""Вкладки «Проверка», «Калибровка rotation» и окно сравнения вариантов (только PySide6, без numpy)."""
from __future__ import annotations

import os

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView, QDialog, QFileDialog, QHBoxLayout, QHeaderView, QLabel, QMessageBox,
    QPlainTextEdit, QProgressBar, QPushButton, QSpinBox, QDoubleSpinBox, QTableWidget,
    QTableWidgetItem, QVBoxLayout, QWidget,
)

from .. import APP_NAME

FILTER = "Замеры REW (*.mdat *.txt *.csv);;Все файлы (*)"


def _is_mdat(p: str) -> bool:
    return p.lower().endswith(".mdat")


def _title_angle(title: str):
    t = title.strip().replace("°", "").replace(",", ".")
    try:
        return float(t)
    except ValueError:
        return 360.0 if t.upper() == "L" else None  # «L» в вашем проекте — замер при ≈360°


# ---------------------------------------------------------------------------
class VerifyTab(QWidget):
    """Сравнение новых замеров (после ввода настроек в DSP) с прогнозом программы."""

    def __init__(self, win):
        super().__init__()
        self.win = win
        lay = QVBoxLayout(self)
        info = QLabel(
            "Введите рассчитанные значения в DSP, снимите замеры заново (та же опора времени и положение микрофона) "
            "и выберите новые файлы. Программа сравнит снятое с прогнозом: найдёт канал с неверной задержкой, "
            "инверсией или неточной моделью rotation."
        )
        info.setWordWrap(True)
        lay.addWidget(info)
        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["Канал", "Введено в DSP", "Новый замер", "№ в .mdat", ""])
        self.table.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        lay.addWidget(self.table, 2)
        row = QHBoxLayout()
        self.b_one = QPushButton("Один .mdat на все каналы (по порядку)…")
        self.b_one.clicked.connect(self.pick_one)
        self.b_run = QPushButton("Сверить с прогнозом")
        self.b_run.setStyleSheet("font-weight:600")
        self.b_run.clicked.connect(self.run)
        self.b_adopt = QPushButton("Принять новые замеры как базовые")
        self.b_adopt.setEnabled(False)
        self.b_adopt.clicked.connect(self.adopt)
        for b in (self.b_one, self.b_run, self.b_adopt):
            row.addWidget(b)
        row.addStretch(1)
        lay.addLayout(row)
        self.bar = QProgressBar()
        self.bar.setVisible(False)
        lay.addWidget(self.bar)
        self.out = QPlainTextEdit()
        self.out.setReadOnly(True)
        self.out.setStyleSheet("font-family:Consolas,monospace")
        lay.addWidget(self.out, 3)
        self.applied: list = []
        self.new: list = []  # [(path, index)]
        self.names: list = []

    # ---- заполнение по результату расчёта ----
    def refresh(self):
        res = self.win.result
        chs = [c for c in self.win.project.channels if c.enabled]
        self.table.setRowCount(0)
        self.b_adopt.setEnabled(False)
        if not res or len(res["channels"]) != len(chs):
            self.applied, self.new, self.names = [], [], []
            self.out.setPlainText("Сначала выполните расчёт (вкладка «Каналы» → «Рассчитать»).")
            return
        self.names = [c.name for c in chs]
        self.applied = [(r["delay_ms"], r["pol_deg"], r["rot_deg"], r.get("gain_db", 0.0)) for r in res["channels"]]
        old = self.new if len(self.new) == len(chs) else [("", -1)] * len(chs)
        self.new = list(old)
        self.table.setRowCount(len(chs))
        for i, r in enumerate(res["channels"]):
            self.table.setItem(i, 0, QTableWidgetItem(r["name"]))
            self.table.setItem(i, 1, QTableWidgetItem(
                f"{r['delay_ms']:.2f} ms, {r['pol_deg']}°, rot {r['rot_deg']:.0f}°"
                + (f", {r['gain_db']:+.1f} dB" if res.get("gains") else "")))
            self.table.setItem(i, 2, QTableWidgetItem(self.new[i][0]))
            sp = QSpinBox()
            sp.setRange(1, 999)
            sp.setValue(max(self.new[i][1], 0) + 1)
            sp.valueChanged.connect(lambda v, k=i: self._set_index(k, v))
            self.table.setCellWidget(i, 3, sp)
            b = QPushButton("Обзор…")
            b.clicked.connect(lambda _=False, k=i: self.browse(k))
            self.table.setCellWidget(i, 4, b)
        self.out.setPlainText("Выберите новые замеры для всех каналов и нажмите «Сверить с прогнозом».")

    def _set_index(self, k, v):
        p = self.new[k][0]
        self.new[k] = (p, v - 1)

    def _set_file(self, k, path, idx):
        self.new[k] = (path, idx)
        self.table.item(k, 2).setText(path)
        self.table.cellWidget(k, 3).setValue(max(idx, 0) + 1)

    def browse(self, k):
        path, _ = QFileDialog.getOpenFileName(self, "Новый замер", "", FILTER)
        if path:
            self._set_file(k, path, self.table.cellWidget(k, 3).value() - 1 if _is_mdat(path) else -1)

    def pick_one(self):
        if not self.names:
            self.refresh()
        if not self.names:
            return
        path, _ = QFileDialog.getOpenFileName(self, "Файл .mdat с новыми замерами", "", "REW project (*.mdat)")
        if not path:
            return
        for k in range(len(self.names)):
            self._set_file(k, path, k)
        QMessageBox.information(
            self, APP_NAME,
            "Каждому каналу назначено измерение по порядку (1, 2, 3…). Проверьте номера: они должны "
            "соответствовать порядку каналов в списке.")

    # ---- запуск ----
    def run(self):
        if not self.applied:
            self.refresh()
            return
        if any(not p or not os.path.isfile(p) for p, _ in self.new):
            QMessageBox.warning(self, APP_NAME, "Выберите новый замер для каждого канала.")
            return
        self.win._settings_from_ui()
        args = {
            "project": self.win.project.to_dict(),
            "applied": [list(a) for a in self.applied],
            "new": [{"file": p, "index": (i if _is_mdat(p) else -1)} for p, i in self.new],
        }
        self.b_run.setEnabled(False)
        self.bar.setVisible(True)
        self.bar.setValue(0)
        self.win.engine.request(
            "verify", args,
            on_result=self._done,
            on_progress=lambda m, f: (self.bar.setValue(int(f * 100)), self.win.statusBar().showMessage(m)),
            on_error=self._failed,
        )

    def _failed(self, msg, user=False):
        self.b_run.setEnabled(True)
        self.bar.setVisible(False)
        QMessageBox.critical(self, APP_NAME, f"Ошибка проверки:\n{msg}")

    def _done(self, d):
        self.b_run.setEnabled(True)
        self.bar.setVisible(False)
        self.b_adopt.setEnabled(True)
        self.win._verified = True
        self.win._update_nav()
        L = ["ПРОВЕРКА: ПРОГНОЗ ПРОТИВ ФАКТА", "=" * 34, ""]
        L.append("Итог: " + ("всё совпало с прогнозом" if d["ok"] else "есть расхождения (см. ниже)"))
        L += [""] + list(d.get("notes", []))
        L += ["", "По каналам (остаточная задержка, фаза, АЧХ):"]
        for r in d["channels"]:
            mark = "OK " if r["ok"] else "!! "
            L.append(f"{mark}{r['name']}: Δзадержка {r['resid_rel_ms']:+.3f} ms, фаза СКО {r['phase_rms_deg']:.1f}°, "
                     f"АЧХ СКО {r['mag_rms_db']:.1f} dB, уровень {r['level_offset_db']:+.1f} dB")
            for it in r["issues"]:
                L.append(f"      → {it}")
        if d.get("lr"):
            L += ["", "Разница прихода R − L (ms): прогноз → факт"]
            for x in d["lr"]:
                L.append(f"  {x['left']} / {x['right']}: {x['predicted_ms']:+.3f} → {x['measured_ms']:+.3f}")
        if d.get("pairs"):
            L += ["", "Когерентность кроссоверов: прогноз → факт"]
            for p in d["pairs"]:
                L.append(f"  {p['a']} + {p['b']} ({p['fc']:.0f} Hz): {p['predicted']:.3f} → {p['measured']:.3f}")
        sc = d.get("scene") or {}
        if sc:
            L += ["", f"ITD (R − L, 200–1600 Hz): прогноз {sc['predicted']['itd_ms']:+.3f} ms → факт {sc['measured']['itd_ms']:+.3f} ms"]
        self.out.setPlainText("\n".join(L))

    def adopt(self):
        """Новые замеры становятся базой следующего расчёта (с ними связаны введённые настройки DSP)."""
        chs = [c for c in self.win.project.channels if c.enabled]
        if len(chs) != len(self.new) or not self.applied:
            return
        if QMessageBox.question(
                self, APP_NAME,
                "Заменить замеры каналов новыми и считать введённые настройки DSP базовыми?\n"
                "Дальнейший расчёт будет уточнять текущее состояние.") != QMessageBox.Yes:
            return
        for c, (p, i), (d, pol, rot, *_g) in zip(chs, self.new, self.applied):
            c.file, c.meas_index = p, (i if _is_mdat(p) else -1)
            c.base_delay_ms, c.base_pol, c.base_rot = d, pol, rot
            c.base_gain_db = _g[0] if _g else 0.0
            c.mmm_file, c.mmm_index = "", -1  # прежний MMM снят до применения настроек — для новых уровней нужен новый
        self.win.after_adopt()
        self.win.statusBar().showMessage("Новые замеры приняты как базовые. Нажмите «Рассчитать».", 8000)


# ---------------------------------------------------------------------------
class CalibTab(QWidget):
    """Подбор параметров модели phase rotation по замерам одного канала при разных углах."""

    def __init__(self, win):
        super().__init__()
        self.win = win
        self.last = None
        lay = QVBoxLayout(self)
        info = QLabel(
            "Снимите один и тот же канал при углах rotation 0°, 36°, 72°… (всё остальное не меняйте) и добавьте замеры. "
            "Программа подберёт параметры модели для вашего DSP. Нужен замер при 0° и минимум два других."
        )
        info.setWordWrap(True)
        lay.addWidget(info)
        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["Файл", "№ в .mdat", "Угол, °"])
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        lay.addWidget(self.table, 2)
        row = QHBoxLayout()
        for text, slot in (("Добавить из файла…", self.add_file), ("Удалить строку", self.del_row),
                           ("Очистить", lambda: self.table.setRowCount(0))):
            b = QPushButton(text)
            b.clicked.connect(slot)
            row.addWidget(b)
        self.b_fit = QPushButton("Подобрать параметры")
        self.b_fit.setStyleSheet("font-weight:600")
        self.b_fit.clicked.connect(self.fit)
        self.b_apply = QPushButton("Применить к проекту")
        self.b_apply.setEnabled(False)
        self.b_apply.clicked.connect(self.apply)
        self.b_reset = QPushButton("Вернуть модель по умолчанию")
        self.b_reset.clicked.connect(self.reset)
        for b in (self.b_fit, self.b_apply, self.b_reset):
            row.addWidget(b)
        row.addStretch(1)
        lay.addLayout(row)
        self.bar = QProgressBar()
        self.bar.setVisible(False)
        lay.addWidget(self.bar)
        self.out = QPlainTextEdit()
        self.out.setReadOnly(True)
        self.out.setStyleSheet("font-family:Consolas,monospace")
        lay.addWidget(self.out, 2)
        self.show_state()

    def show_state(self):
        p = self.win.project.settings.rot_params
        self.out.setPlainText(
            "Модель rotation: " + ("откалибрована — F0 %.0f Hz, T %.1f°/окт, Q %.2f" % tuple(p) if p else "по умолчанию (Awave A10D)"))

    def _add_row(self, path, idx, angle):
        r = self.table.rowCount()
        self.table.insertRow(r)
        it = QTableWidgetItem(path)
        it.setFlags(it.flags() & ~Qt.ItemIsEditable)
        self.table.setItem(r, 0, it)
        sp = QSpinBox()
        sp.setRange(0, 999)
        sp.setValue(idx + 1 if idx >= 0 else 0)
        self.table.setCellWidget(r, 1, sp)
        ds = QDoubleSpinBox()
        ds.setRange(0, 360)
        ds.setDecimals(1)
        ds.setValue(angle if angle is not None else 0.0)
        ds.setSuffix("°")
        self.table.setCellWidget(r, 2, ds)

    def add_file(self):
        path, _ = QFileDialog.getOpenFileName(self, "Замер для калибровки", "", FILTER)
        if not path:
            return
        if not _is_mdat(path):
            self._add_row(path, -1, 0.0)
            return
        self.win.engine.request(
            "inspect", {"path": path, "index": 0},
            on_result=lambda d, p=path: self._add_mdat(p, d),
            on_error=lambda m, u: QMessageBox.critical(self, APP_NAME, m),
        )

    def _add_mdat(self, path, d):
        miss = 0
        for i, t in enumerate(d["titles"]):
            a = _title_angle(t)
            miss += a is None
            self._add_row(path, i, a)
        note = ("Углы взяты из названий измерений (название «L» принято за 360°). " if d["titles"] else "")
        if miss:
            note += f"У {miss} измерений название не число — введите угол вручную или удалите строку."
        self.win.statusBar().showMessage(note.strip(), 12000)

    def del_row(self):
        r = self.table.currentRow()
        if r >= 0:
            self.table.removeRow(r)

    def fit(self):
        ent = []
        for r in range(self.table.rowCount()):
            p = self.table.item(r, 0).text()
            n = self.table.cellWidget(r, 1).value()
            ent.append({"file": p, "index": (n - 1 if _is_mdat(p) and n > 0 else -1),
                        "angle": self.table.cellWidget(r, 2).value()})
        if len(ent) < 3:
            QMessageBox.warning(self, APP_NAME, "Добавьте замеры: 0° и минимум два других угла.")
            return
        self.b_fit.setEnabled(False)
        self.bar.setVisible(True)
        self.win.engine.request(
            "calibrate_rotation", {"entries": ent},
            on_result=self._done,
            on_progress=lambda m, f: (self.bar.setValue(int(f * 100)), self.win.statusBar().showMessage(m)),
            on_error=self._failed,
        )

    def _failed(self, msg, user=False):
        self.b_fit.setEnabled(True)
        self.bar.setVisible(False)
        QMessageBox.critical(self, APP_NAME, f"Ошибка калибровки:\n{msg}")

    def _done(self, d):
        self.b_fit.setEnabled(True)
        self.bar.setVisible(False)
        self.last = d
        F0, T, Q = d["params"]
        D0, DT, DQ = d["default_params"]
        L = ["КАЛИБРОВКА PHASE ROTATION", "=" * 26, "",
             f"Подобрано: F0 {F0:.0f} Hz, T {T:.1f}°/окт, Q {Q:.2f}",
             f"По умолчанию: F0 {D0:.0f} Hz, T {DT:.1f}°/окт, Q {DQ:.2f}",
             f"Полоса анализа: {d['band'][0]:.0f}–{d['band'][1]:.0f} Hz",
             f"Ошибка фазы (СКО): подобранная {d['mean_fit_deg']:.1f}°, по умолчанию {d['mean_default_deg']:.1f}°", "",
             "Угол : СКО подобранной / по умолчанию"]
        for a, x, y in zip(d["angles"], d["rms_fit_deg"], d["rms_default_deg"]):
            L.append(f"  {a:5.0f}° : {x:5.1f}° / {y:5.1f}°")
        for w in d["warnings"]:
            L += ["", "ВНИМАНИЕ: " + w]
        L += ["", "Рекомендация: " + ("применить подобранные параметры." if d["apply"]
                                       else "оставить модель по умолчанию (выигрыш мал или данные ненадёжны).")]
        self.out.setPlainText("\n".join(L))
        self.b_apply.setEnabled(True)

    def apply(self):
        if self.last:
            self.win.project.settings.rot_params = [float(x) for x in self.last["params"]]
            self.win.statusBar().showMessage("Параметры rotation применены к проекту (сохраняются в .ppilot).", 8000)
            self.show_state()

    def reset(self):
        self.win.project.settings.rot_params = None
        self.show_state()


# ---------------------------------------------------------------------------
class CompareDialog(QDialog):
    def __init__(self, parent, data):
        super().__init__(parent)
        self.setWindowTitle("Сравнение вариантов настройки")
        self.resize(900, 420)
        lay = QVBoxLayout(self)
        cols = ["Вариант", "Когерентность кроссоверов", "L/R, ms", "ITD, ms", "Rear fill (сдвиг), ms", "Rotation", "Инверсий", "Предупр."]
        t = QTableWidget(len(data["variants"]), len(cols))
        t.setHorizontalHeaderLabels(cols)
        t.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        t.setEditTriggers(QAbstractItemView.NoEditTriggers)
        fm = lambda v, p: "—" if v is None else f"{v:.{p}f}"  # noqa: E731
        for i, v in enumerate(data["variants"]):
            rear = ", ".join(f"{x:.1f}" for x in v["rear_lag_ms"]) or "—"
            vals = [v["label"] + ("  ★" if i == data["best"] else ""), fm(v["coh_after"], 3), fm(v["lr_after_ms"], 3),
                    fm(v["itd_after_ms"], 3), rear, str(v["n_rot"]), str(v["n_pol"]), str(v["warnings"])]
            for j, s in enumerate(vals):
                t.setItem(i, j, QTableWidgetItem(s))
        lay.addWidget(t)
        lay.addWidget(QLabel("★ — лучший по сумме: (1 − когерентность) + L/R/0.2 ms + 0.005·число rotation. "
                             "Чтобы взять вариант, задайте его параметры на вкладке «Параметры расчёта» и рассчитайте."))
        b = QPushButton("Закрыть")
        b.clicked.connect(self.accept)
        lay.addWidget(b)
