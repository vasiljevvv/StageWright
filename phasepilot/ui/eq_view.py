"""Экран «Эквалайзер»: результат автоэквализации — до/после/цель по каждому каналу, фильтры PEQ, сумма каналов против цели.
Только PySide6 (без numpy). Данные — раздел `tune` ответа движка."""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QFont, QGuiApplication
from PySide6.QtWidgets import (
    QAbstractItemView, QFrame, QScrollArea, QComboBox, QFileDialog, QHBoxLayout, QMessageBox, QHeaderView, QListWidget, QListWidgetItem, QPushButton, QSplitter, QTableWidget,
    QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget,
)

from ..core import transfer as tr
from ..core.model import DRIVERS
from .charts import LineChart
from .icons import driver_icon
from .widgets import Kpi, banner, label, repolish, rule

C_RAW, C_FINAL, C_WANT, C_TOL, C_EQ, C_XO = "#9aa0a6", "#1a73e8", "#34a853", "#34a853", "#e8710a", "#a142f4"
KIND = {"peak": "Peak", "lowshelf": "LS", "highshelf": "HS", "allpass": "All-pass"}
Q_NAMES = {"rbj": "RBJ Q", "classic": "Classic Q", "symmetric": "Symmetric Q"}


def _spec(sp):
    return "—" if not sp else f"{ {'butterworth': 'Butterworth', 'linkwitz_riley': 'LR', 'bessel': 'Bessel'}.get(sp['kind'], sp['kind']) } {sp['freq']:.0f} Hz, {sp['slope']} dB/oct"


class EqView(QWidget):
    def __init__(self, win=None):
        super().__init__()
        self.win = win
        self.data: dict = {}
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 8, 0, 0)
        root.setSpacing(10)
        self.verdict = banner("ok", "")
        self.verdict.setVisible(False)
        root.addWidget(self.verdict)
        krow = QHBoxLayout()
        krow.setSpacing(24)
        self.k_sum = Kpi("Сумма каналов vs цель")
        self.k_ch = Kpi("Каналы в допуске")
        self.k_bands = Kpi("Секции PEQ")
        self.k_clip = Kpi("Запас до клипа")
        for i, k in enumerate((self.k_sum, self.k_ch, self.k_bands, self.k_clip)):
            if i:
                krow.addWidget(rule(vertical=True))
            krow.addWidget(k, 1)
        root.addLayout(krow)

        self.tabs = QTabWidget()
        # --- вкладка «Канал» ---
        page = QWidget()
        pl = QHBoxLayout(page)
        pl.setContentsMargins(0, 8, 0, 0)
        sp = QSplitter()
        self.lst = QListWidget()
        self.lst.setMinimumWidth(190)
        self.lst.setMaximumWidth(260)
        self.lst.currentRowChanged.connect(self._show_channel)
        sp.addWidget(self.lst)
        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(8, 0, 0, 0)
        self.ch_head = label("", "lead", wrap=True)
        self.ch_info = label("", "hint", wrap=True)
        rl.addWidget(self.ch_head)
        rl.addWidget(self.ch_info)
        self.c_main = LineChart()
        self.c_main.setMinimumHeight(250)
        self.c_eq = LineChart()
        self.c_eq.setMinimumHeight(170)
        self.c_res = LineChart()
        self.c_res.setMinimumHeight(150)
        rl.addWidget(self.c_main, 3)
        rl.addWidget(self.c_eq, 2)
        rl.addWidget(self.c_res, 2)
        self.t_bands = QTableWidget(0, 5)
        self.t_bands.setHorizontalHeaderLabels(["№", "Тип", "Freq, Hz", "Gain, dB", "Q"])
        self.t_bands.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.t_bands.verticalHeader().setVisible(False)
        self.t_bands.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.t_bands.setAlternatingRowColors(True)
        self.t_bands.setMaximumHeight(190)
        rl.addWidget(self.t_bands)
        sc = QScrollArea()
        sc.setWidgetResizable(True)
        sc.setFrameShape(QFrame.NoFrame)
        sc.setWidget(right)
        sp.addWidget(sc)
        sp.setStretchFactor(1, 1)
        pl.addWidget(sp)
        self.tabs.addTab(page, "Канал: до и после")

        # --- вкладка «Сумма и цель» ---
        sw = QWidget()
        sl = QVBoxLayout(sw)
        self.c_sum = {"L": LineChart(), "R": LineChart()}
        self.c_dev = {"L": LineChart(), "R": LineChart()}
        for side in ("L", "R"):
            sl.addWidget(self.c_sum[side], 3)
            sl.addWidget(self.c_dev[side], 2)
        self.tabs.addTab(sw, "Сумма и цель")

        # --- вкладка «Все секции PEQ» (для ввода в DSP) ---
        aw = QWidget()
        al = QVBoxLayout(aw)
        self.t_all = QTableWidget(0, 8)
        self.t_all.setHorizontalHeaderLabels(["Канал", "HPF", "LPF", "№", "Тип", "Freq, Hz", "Gain, dB", "Q"])
        self.t_all.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.t_all.verticalHeader().setVisible(False)
        self.t_all.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.t_all.setAlternatingRowColors(True)
        al.addWidget(self.t_all, 1)
        bar = QHBoxLayout()
        self.b_copy = QPushButton("Скопировать все секции")
        self.b_copy.clicked.connect(self._copy_all)
        bar.addWidget(self.b_copy)
        self.q_hint = label("", "hint", wrap=True)
        bar.addWidget(self.q_hint, 1)
        al.addLayout(bar)
        al.addWidget(rule())
        al.addWidget(label("Перенос в программу DSP", "lead"))
        al.addWidget(label("Программа сама «набирает» значения за вас, как REW-EQ-CopyPaste-Assistant: для каждого канала попросит выбрать его в DSP-программе и поставить курсор "
                           "в поле первой секции, затем введёт частоту, gain и Q клавишами. Esc — прервать. Только Windows.", "hint", wrap=True))
        trow = QHBoxLayout()
        self.cmb_profile = QComboBox()
        for key, pr in tr.builtin_profiles().items():
            self.cmb_profile.addItem(pr.name, key)
        self.cmb_profile.setCurrentIndex(self.cmb_profile.findData("awave"))
        self.cmb_profile.currentIndexChanged.connect(self._profile_changed)
        trow.addWidget(self.cmb_profile, 2)
        self.b_dry = QPushButton("Пробный прогон в Блокноте")
        self.b_dry.setToolTip("Напечатает секции первого канала текстом в Блокнот — проверить порядок и скорость ввода")
        self.b_dry.clicked.connect(lambda: self._run_transfer(dry=True))
        self.b_run = QPushButton("Перенести в DSP")
        self.b_run.setProperty("kind", "primary")
        self.b_run.clicked.connect(lambda: self._run_transfer(dry=False))
        trow.addWidget(self.b_dry)
        trow.addWidget(self.b_run)
        al.addLayout(trow)
        self.p_note = label("", "hint", wrap=True)
        al.addWidget(self.p_note)
        brow = QHBoxLayout()
        for text, slot in (("Сохранить скрипт (.ps1)…", self._save_script), ("Копировать как текст REW", self._copy_rew),
                           ("Сохранить профиль (JSON)…", self._save_profile), ("Загрузить профиль…", self._load_profile)):
            b = QPushButton(text)
            b.setProperty("kind", "flat")
            b.clicked.connect(slot)
            brow.addWidget(b)
        brow.addStretch(1)
        al.addLayout(brow)
        self._profiles = dict(tr.builtin_profiles())
        self._profile_changed()
        self.tabs.addTab(aw, "Все секции PEQ")
        root.addWidget(self.tabs, 1)

    # ---------------------------------------------------------------- данные
    def show_tune(self, d: dict):
        t = d["tune"]
        self.data = t
        chs = t["channels"]
        fd = t["fd"]
        tol = t["settings"]["tol_db"]
        # KPI
        sums = t["sum"]
        if sums:
            mx = max(v["max_db"] for v in sums.values())
            rms = max(v["rms_db"] for v in sums.values())
            q = max(0.0, 1.0 - mx / (2 * tol))
            self.k_sum.set_data(f"±{mx:.1f} dB", f"rms {rms:.2f} dB, допуск ±{tol:g}", q, q, "Максимальное отклонение суммы фронтальных каналов от целевой кривой, 30 Гц – 16 кГц; уровень свободен.",
                                status="ok" if mx <= tol else ("warn" if mx <= 2 * tol else "err"))
        else:
            self.k_sum.clear()
        ok_n = sum(1 for c in chs if c.get("eq", {}).get("within_tol", True))
        self.k_ch.set_data(f"{ok_n} из {len(chs)}", f"допуск ±{tol:g} dB в рабочей полосе", ok_n / max(1, len(chs)), ok_n / max(1, len(chs)),
                           "Сколько каналов после EQ укладываются в допуск относительно желаемой формы.", status="ok" if ok_n == len(chs) else "warn")
        nb = sum(len(c["bands"]) for c in chs)
        cap = len(chs) * t["settings"]["bands"]
        self.k_bands.set_data(str(nb), f"из {cap} доступных", 1 - nb / max(cap, 1), 1 - nb / max(cap, 1), "Всего секций PEQ по всем каналам.", status="ok")
        head = min(c["clip"]["headroom_db"] for c in chs)
        self.k_clip.set_data(f"{head:+.1f} dB", "режим " + ("строгий (L1)" if t["clip"]["mode"] == "strict" else "по пику АЧХ") + f", общий сдвиг {t['clip']['shift_db']:+.1f} dB",
                             min(head / 6, 1), min(head / 6, 1), "Минимальный запас до 0 dBFS среди каналов. Положительный — клип исключён.",
                             status="ok" if head >= 0 else "err")
        ap = t.get("allpass")
        if ap:
            self.k_bands.set_data(str(nb), f"из {cap}; all-pass: {ap['n']} шт.", 1 - nb / max(cap, 1), 1 - nb / max(cap, 1), f"All-pass улучшили rms суммы с {ap['rms_before']:.2f} до {ap['rms_after']:.2f} dB.", status="ok")
        bad = [c for c in chs if not c.get("eq", {}).get("within_tol", True)]
        if sums and max(v["max_db"] for v in sums.values()) <= tol and not bad:
            kind, text = "ok", "● Эквализация уложилась в допуск: сумма каналов повторяет целевую кривую."
        elif sums and max(v["max_db"] for v in sums.values()) <= 2 * tol:
            kind, text = "warn", f"● Сумма в пределах ±{2 * tol:g} dB от цели; каналов вне допуска: {len(bad)}. Подробности — в предупреждениях."
        else:
            kind, text = "err", "● Совпадение с целью недостаточное — см. предупреждения и проблемные диапазоны каналов."
        self.verdict.setProperty("kind", kind)
        repolish(self.verdict)
        self.verdict.label.setText(text)
        self.verdict.label.setStyleSheet("font-weight: 600; font-size: 11pt;")
        self.verdict.setVisible(not getattr(self, "hide_verdict", False))

        # список каналов
        self.lst.blockSignals(True)
        self.lst.clear()
        for c in chs:
            e = c.get("eq")
            good = (e or {}).get("within_tol", True)
            it = QListWidgetItem(driver_icon(c["driver"], 22), f"{c['name']}\n{len(c['bands'])} секц. · " + (f"±{e['max_dev_db']:.1f} dB" if e else "без EQ"))
            it.setForeground(QColor("#34a853" if good else "#e8710a"))
            self.lst.addItem(it)
        self.lst.blockSignals(False)

        # суммы
        names = {"L": "Левая сторона", "R": "Правая сторона"}
        for side in ("L", "R"):
            sc = t["sum_curves"].get(side)
            vis = sc is not None
            self.c_sum[side].setVisible(vis)
            self.c_dev[side].setVisible(vis)
            if not vis:
                continue
            r = sums[side]
            top = max(sc["sum"])
            self.c_sum[side].set_data(
                f"Сумма фронта — {names[side]} (амплитуда MMM, фаза свипа)",
                [{"x": fd, "y": sc["target"], "color": C_WANT, "width": 1.8, "dash": True, "label": "целевая кривая"},
                 {"x": fd, "y": sc["sum"], "color": C_FINAL, "width": 2.0, "label": "сумма после EQ (прогноз)"}],
                ylim=(top - 30, top + 4), ylabel="dB")
            self.c_dev[side].set_data(
                f"Отклонение от цели — макс. {r['max_db']:.2f} dB, rms {r['rms_db']:.2f} dB",
                [{"x": fd, "y": [tol] * len(fd), "color": C_TOL, "width": 1.0, "dash": True, "label": f"±{tol:g} dB"},
                 {"x": fd, "y": [-tol] * len(fd), "color": C_TOL, "width": 1.0, "dash": True},
                 {"x": fd, "y": sc["dev"], "color": C_FINAL, "width": 1.8, "label": "отклонение"}],
                ylim=(-4, 4), ylabel="dB")

        # общая таблица секций
        rows = []
        for c in chs:
            if not c["bands"]:
                rows.append((c["name"], c["hp"], c["lp"], "", "", "", "", ""))
            for i, b in enumerate(c["bands"], 1):
                rows.append((c["name"], c["hp"], c["lp"], str(i), KIND.get(b["kind"], b["kind"]), f"{b['freq']:.0f}", f"{b['gain_db']:+.1f}", f"{b['q']:.2f}"))
        self.t_all.setRowCount(len(rows))
        for i, r in enumerate(rows):
            for j, v in enumerate(r):
                txt = _spec(v) if j in (1, 2) and isinstance(v, dict) else ("—" if v is None else v)
                it = QTableWidgetItem(txt)
                if j >= 3:
                    it.setTextAlignment(Qt.AlignCenter)
                self.t_all.setItem(i, j, it)
        self._rows = rows
        self.q_hint.setText(f"Q указан в выбранном типе: {Q_NAMES.get(t['settings']['q_type'], t['settings']['q_type'])}. "
                            "Shelf-фильтры (LS/HS) — Q по RBJ. Значения вводите в DSP как есть.")
        if chs:
            self.lst.setCurrentRow(0)

    def _show_channel(self, row: int):
        if row < 0 or not self.data:
            return
        t = self.data
        c = t["channels"][row]
        fd, cv, tol = t["fd"], c["curves"], t["settings"]["tol_db"]
        e = c.get("eq")
        self.ch_head.setText(f"{c['name']} — {DRIVERS.get(c['driver'], c['driver'])}")
        info = [f"Цифровой HPF: {_spec(c['hp'])}", f"LPF: {_spec(c['lp'])}"]
        if c["xo_hp"] or c["xo_lp"]:
            info.append(f"желаемый акустический срез: HPF {_spec(c['xo_hp'])}; LPF {_spec(c['xo_lp'])}")
        if e:
            info.append(f"рабочая полоса EQ: {e['edges_hz'][0]:.0f}–{e['edges_hz'][1]:.0f} Hz; макс. подъём {e['max_boost_db']:+.1f} dB; "
                        f"прирост мощности {e['power_gain_db']:+.2f} dB; сдвиг уровня канала {-e['shift_db']:+.1f} dB")
            if e["ignored_dips"]:
                info.append("узкие провалы не поднимались (интерференция): " + ", ".join(f"{a:.0f}–{b:.0f} Hz" for a, b in e["ignored_dips"][:4]))
        if not c["has_mmm"]:
            info.append("⚠ нет MMM: эквализация по одной точке")
        self.ch_info.setText(" · ".join(info))
        lo = min(min(cv["want"]), min(cv["final"])) - 3
        hi = max(max(cv["want"]), max(cv["final"])) + 3
        off = cv["final"][0] - (cv["nat"][0] + cv["dig"][0] + cv["eq"][0])
        before = [n + d + off for n, d in zip(cv["nat"], cv["dig"])]
        self.c_main.set_data(
            "АЧХ канала: до EQ, после EQ и желаемая форма (цель × акустический срез)",
            [{"x": fd, "y": before, "color": C_RAW, "width": 1.4, "label": "до EQ (с цифровым кроссовером)"},
             {"x": fd, "y": cv["want"], "color": C_WANT, "width": 1.8, "dash": True, "label": "цель"},
             {"x": fd, "y": cv["final"], "color": C_FINAL, "width": 2.0, "label": "после EQ"}],
            ylim=(max(lo, hi - 60), hi), ylabel="dB")
        self.c_eq.set_data(
            f"Фильтры: суммарный отклик PEQ ({len(c['bands'])} секц.) и цифровой кроссовер",
            [{"x": fd, "y": cv["dig"], "color": C_XO, "width": 1.4, "dash": True, "label": "кроссовер"},
             {"x": fd, "y": cv["eq"], "color": C_EQ, "width": 2.0, "label": "PEQ"}],
            ylim=(-20, 12), ylabel="dB")
        w = cv["w"]
        mean = sum(r for r, wi in zip(cv["resid"], w) if wi > 0.5) / max(1, sum(1 for wi in w if wi > 0.5))
        res = [r - mean if wi > 0.5 else 0.0 for r, wi in zip(cv["resid"], w)]
        self.c_res.set_data(
            "Ошибка после EQ в рабочей полосе" + (f": макс. {e['max_dev_db']:.2f} dB, rms {e['rms_dev_db']:.2f} dB" if e else ""),
            [{"x": fd, "y": [tol] * len(fd), "color": C_TOL, "width": 1.0, "dash": True, "label": f"±{tol:g} dB"},
             {"x": fd, "y": [-tol] * len(fd), "color": C_TOL, "width": 1.0, "dash": True},
             {"x": fd, "y": res, "color": C_FINAL, "width": 1.8, "label": "ошибка"}],
            ylim=(-4, 4), ylabel="dB")
        self.t_bands.setRowCount(len(c["bands"]))
        for i, b in enumerate(c["bands"]):
            for j, v in enumerate((str(i + 1), KIND.get(b["kind"], b["kind"]), f"{b['freq']:.0f}", f"{b['gain_db']:+.1f}", f"{b['q']:.2f}")):
                it = QTableWidgetItem(v)
                it.setTextAlignment(Qt.AlignCenter)
                if j == 3:
                    it.setForeground(QColor("#e8710a" if b["gain_db"] > 0 else "#1a73e8"))
                self.t_bands.setItem(i, j, it)

    def _copy_all(self):
        head = "\t".join(self.t_all.horizontalHeaderItem(j).text() for j in range(self.t_all.columnCount()))
        lines = [head] + ["\t".join(self.t_all.item(i, j).text() for j in range(self.t_all.columnCount())) for i in range(self.t_all.rowCount())]
        QGuiApplication.clipboard().setText("\n".join(lines))
        if self.win:
            self.win.notify("Секции PEQ скопированы.")

    # ---------------------------------------------------------------- перенос в программу DSP
    def _profile(self):
        return self._profiles[self.cmb_profile.currentData()]

    def _profile_changed(self, *_):
        p = self._profile()
        self.p_note.setText(("✔ профиль проверен. " if p.calibrated else "⚠ ШАБЛОН, не проверен на вашей версии программы. ") + p.note)

    def _channels(self, only_first=False):
        out = [{"name": c["name"], "bands": c["bands"]} for c in self.data.get("channels", []) if c["bands"]]
        return out[:1] if only_first else out

    def _script_text(self, dry=False):
        p = self._profiles["generic"] if dry else self._profile()
        chs = self._channels(only_first=dry)
        return tr.powershell_script(p, chs) if chs else ""

    def _write_script(self, text, path=None):
        if path is None:
            fd, path = tempfile.mkstemp(suffix=".ps1", prefix="phasepilot_transfer_")
            os.close(fd)
        with open(path, "w", encoding="utf-8-sig") as fh:  # BOM: PowerShell 5 читает кириллицу
            fh.write(text)
        return path

    def _run_transfer(self, dry: bool):
        text = self._script_text(dry)
        if not text:
            QMessageBox.information(self, "Stagewright", "Нет секций PEQ для переноса.")
            return
        if os.name != "nt":
            QMessageBox.information(self, "Stagewright", "Автоматический ввод работает только в Windows. Скрипт можно сохранить и запустить на компьютере с Windows.")
            return
        if not dry and not self._profile().calibrated:
            ok = QMessageBox.question(self, "Stagewright", "Профиль — непроверенный шаблон. Сначала выполните «Пробный прогон в Блокноте», а затем проверьте один канал. Продолжить?")
            if ok != QMessageBox.Yes:
                return
        path = self._write_script(text)
        subprocess.Popen(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", path], creationflags=0x08000000 if sys.platform == "win32" else 0)

    def _save_script(self):
        text = self._script_text()
        if not text:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Сохранить скрипт переноса", "Stagewright-transfer.ps1", "PowerShell (*.ps1)")
        if path:
            self._write_script(text, path)
            if self.win:
                self.win.notify("Скрипт сохранён. Запуск: правый клик → «Выполнить с помощью PowerShell».")

    def _copy_rew(self):
        txt = "\r\n".join(tr.rew_filter_text(c["name"], c["bands"]) for c in self._channels())
        QGuiApplication.clipboard().setText(txt)
        if self.win:
            self.win.notify("Секции скопированы в формате REW Filter Settings.")

    def _save_profile(self):
        path, _ = QFileDialog.getSaveFileName(self, "Сохранить профиль переноса", "profile.json", "JSON (*.json)")
        if path:
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(tr.profile_to_json(self._profile()))

    def _load_profile(self):
        path, _ = QFileDialog.getOpenFileName(self, "Загрузить профиль переноса", "", "JSON (*.json)")
        if not path:
            return
        try:
            with open(path, "r", encoding="utf-8") as fh:
                pr = tr.profile_from_json(fh.read())
        except (OSError, ValueError) as e:
            QMessageBox.warning(self, "Stagewright", f"Профиль не загружен: {e}")
            return
        key = "user:" + os.path.basename(path)
        self._profiles[key] = pr
        self.cmb_profile.addItem(pr.name, key)
        self.cmb_profile.setCurrentIndex(self.cmb_profile.count() - 1)
