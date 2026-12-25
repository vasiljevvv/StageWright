"""Клиент вычислительного модуля: запускает StagewrightEngine отдельным процессом и общается с ним JSON-строками.

Интерфейс не импортирует numpy/scipy и ничего из вычислительного ядра — всё тяжёлое живёт в процессе движка.
Запросы асинхронные: ответы приходят сигналами/колбэками, окно не блокируется.
"""
from __future__ import annotations

import itertools
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from PySide6.QtCore import QObject, QThread, Signal

CREATE_NO_WINDOW = 0x08000000  # Windows: не показывать консольное окно движка


def engine_command():
    """(argv, cwd) для запуска движка: рядом с exe в собранной версии или `python -m phasepilot.engine` в разработке."""
    if getattr(sys, "frozen", False):
        base = Path(sys.executable).resolve().parent / "engine"
        exe = base / ("StagewrightEngine.exe" if os.name == "nt" else "StagewrightEngine")
        return [str(exe)], str(base)
    root = Path(__file__).resolve().parents[2]
    return [sys.executable, "-m", "phasepilot.engine"], str(root)


def log_path() -> Path:
    return Path(tempfile.gettempdir()) / "phasepilot_engine.log"


class _Reader(QThread):
    """Читает строки из stdout движка и отдаёт их в основной поток сигналом."""

    message = Signal(dict)
    eof = Signal()

    def __init__(self, stream, parent=None):
        super().__init__(parent)
        self._stream = stream

    def run(self):
        try:
            for raw in iter(self._stream.readline, b""):
                try:
                    self.message.emit(json.loads(raw.decode("utf-8")))
                except ValueError:
                    continue
        except (OSError, ValueError):
            pass
        self.eof.emit()


class EngineClient(QObject):
    ready = Signal(str)  # движок прогрет (версия)
    failed = Signal(str)  # движок недоступен/упал

    def __init__(self, parent=None):
        super().__init__(parent)
        self._proc: subprocess.Popen | None = None
        self._reader: _Reader | None = None
        self._pending: dict = {}
        self._ids = itertools.count(1)
        self.is_ready = False

    # ---------- жизненный цикл ----------
    @property
    def running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def start(self) -> None:
        if self.running:
            return
        argv, cwd = engine_command()
        env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
        kwargs = {"creationflags": CREATE_NO_WINDOW} if os.name == "nt" else {}
        self.is_ready = False
        try:
            log = open(log_path(), "ab")
            self._proc = subprocess.Popen(
                argv, cwd=cwd, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=log, bufsize=0, **kwargs,
            )
        except OSError as e:
            self._proc = None
            self.failed.emit(f"Не удалось запустить вычислительный модуль: {e}")
            return
        self._reader = _Reader(self._proc.stdout, self)
        self._reader.message.connect(self._on_message)
        self._reader.eof.connect(self._on_eof)
        self._reader.start()

    def stop(self) -> None:
        proc, reader = self._proc, self._reader
        self._proc, self._reader = None, None
        self._pending.clear()
        if proc is not None:
            try:
                proc.stdin.close()  # движок завершается при закрытии stdin
                proc.wait(timeout=1.5)
            except (OSError, ValueError, subprocess.TimeoutExpired):
                proc.kill()
            try:
                proc.stdout.close()
            except OSError:
                pass
        if reader is not None:
            reader.wait(2000)

    # ---------- запросы ----------
    def request(self, cmd, args=None, on_result=None, on_progress=None, on_error=None) -> int:
        """Отправляет команду. on_result(data) / on_progress(msg, frac) / on_error(msg, user_error)."""
        if not self.running:
            self.start()
        rid = next(self._ids)
        self._pending[rid] = (on_result, on_progress, on_error)
        line = json.dumps({"id": rid, "cmd": cmd, "args": args or {}}, ensure_ascii=True) + "\n"
        try:
            self._proc.stdin.write(line.encode("ascii"))
            self._proc.stdin.flush()
        except (OSError, ValueError, AttributeError):
            self._fail_all("Вычислительный модуль недоступен.")
        return rid

    def cancel(self, rid: int) -> None:
        """Забывает ответ на запрос (результат, если придёт, будет проигнорирован)."""
        self._pending.pop(rid, None)

    # ---------- приём ----------
    def _on_message(self, msg: dict) -> None:
        kind = msg.get("type")
        if kind == "ready":
            self.is_ready = True
            self.ready.emit(str(msg.get("version", "")))
            return
        cb = self._pending.get(msg.get("id"))
        if cb is None:
            return
        on_result, on_progress, on_error = cb
        if kind == "progress":
            if on_progress:
                on_progress(msg.get("msg", ""), float(msg.get("frac", 0.0)))
        elif kind == "result":
            self._pending.pop(msg["id"], None)
            if on_result:
                on_result(msg.get("data"))
        elif kind == "error":
            self._pending.pop(msg["id"], None)
            if on_error:
                on_error(msg.get("msg", "Ошибка"), bool(msg.get("user")))

    def _on_eof(self) -> None:
        if self._proc is None:  # штатная остановка
            return
        self._proc = None
        self.is_ready = False
        self._fail_all(f"Вычислительный модуль неожиданно завершился (журнал: {log_path()}).")

    def _fail_all(self, text: str) -> None:
        pending, self._pending = self._pending, {}
        for _on_result, _on_progress, on_error in pending.values():
            if on_error:
                on_error(text, False)
        if not pending:
            self.failed.emit(text)
