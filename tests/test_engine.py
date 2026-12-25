"""Протокол вычислительного модуля: запуск процессом, JSON-строки через stdin/stdout."""
import json
import os
import subprocess
import sys

import pytest

ROOT = os.path.join(os.path.dirname(__file__), "..")


class Engine:
    def __init__(self):
        exe = os.environ.get("PHASEPILOT_ENGINE_EXE")  # проверка собранного PhasePilotEngine(.exe) тем же набором тестов
        cmd = [exe] if exe else [sys.executable, "-m", "phasepilot.engine"]
        self.p = subprocess.Popen(cmd, cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self.lines = []
        self.ready = self._read()
        self._n = 0

    def _read(self):
        raw = self.p.stdout.readline()
        assert raw, self.p.stderr.read().decode(errors="replace")
        raw.decode("ascii")  # протокол — чистый ASCII
        msg = json.loads(raw)
        self.lines.append(msg)
        return msg

    def ask(self, cmd, args=None):
        self._n += 1
        self.p.stdin.write((json.dumps({"id": self._n, "cmd": cmd, "args": args or {}}) + "\n").encode("ascii"))
        self.p.stdin.flush()
        got = []
        while True:
            m = self._read()
            assert m.get("id") == self._n
            got.append(m)
            if m["type"] in ("result", "error"):
                return got

    def close(self):
        self.p.stdin.close()
        return self.p.wait(timeout=10)


@pytest.fixture()
def engine():
    e = Engine()
    yield e
    if e.p.poll() is None:
        e.p.kill()


def test_ready_and_ping(engine):
    assert engine.ready["type"] == "ready" and engine.ready["version"]
    assert engine.ask("ping")[-1]["data"] == {"pong": True}


def test_full_cycle_demo_calculate(engine, tmp_path):
    proj = engine.ask("demo", {"dir": str(tmp_path)})[-1]["data"]["project"]
    assert len(proj["channels"]) == 9
    msgs = engine.ask("calculate", {"project": proj})
    assert any(m["type"] == "progress" for m in msgs)
    res = msgs[-1]["data"]
    assert len(res["rows"]) == 9 and res["summary"]["coh_after"] > 0.97
    for key in ("f", "sums", "pairs", "lr", "rear", "channels", "report_text", "csv_text"):
        assert key in res
    assert all(set(m) <= {"type", "id", "msg", "frac", "data", "user", "version"} for m in engine.lines)
    assert engine.close() == 0  # завершается при закрытии stdin


def test_inspect_and_user_errors(engine, tmp_path):
    proj = engine.ask("demo", {"dir": str(tmp_path)})[-1]["data"]["project"]
    ok = engine.ask("inspect", {"path": proj["channels"][0]["file"]})[-1]["data"]
    assert ok["kind"] == "txt" and ok["n"] > 100 and not ok["aliasing"]
    bad = engine.ask("inspect", {"path": str(tmp_path / "нет.txt")})[-1]
    assert bad["type"] == "error" and bad["user"] is True
    (tmp_path / "no_phase.txt").write_text("\n".join(f"{f} 80.0" for f in range(20, 400)))
    bad = engine.ask("inspect", {"path": str(tmp_path / "no_phase.txt")})[-1]
    assert bad["type"] == "error" and "фаз" in bad["msg"].lower()
    unknown = engine.ask("nope")[-1]
    assert unknown["type"] == "error" and unknown["user"] is False
    assert engine.ask("ping")[-1]["type"] == "result"  # после ошибок модуль жив


def test_calculate_missing_file_is_user_error(engine):
    from phasepilot.core.model import Channel, Project

    prj = Project("x", [Channel("A", "L", "midbass", file="/нет/файла.txt")])
    res = engine.ask("calculate", {"project": prj.to_dict()})[-1]
    assert res["type"] == "error" and res["user"] is True


def test_stdout_stays_clean_with_stray_prints(tmp_path):
    """print() внутри вычислений не должен портить протокол: stdout перенаправлен в stderr."""
    code = (
        "import sys, json\n"
        "sys.path.insert(0, %r)\n"
        "from phasepilot.engine import server\n"
        "server.HANDLERS['noisy'] = lambda a, p: (print('мусор в stdout'), {'ok': 1})[1]\n"
        "server.main()\n" % ROOT
    )
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    p = subprocess.Popen([sys.executable, "-I", "-c", code], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=ROOT, env=env)
    assert json.loads(p.stdout.readline())["type"] == "ready"
    p.stdin.write(b'{"id":1,"cmd":"noisy","args":{}}\n')
    p.stdin.flush()
    assert json.loads(p.stdout.readline()) == {"type": "result", "id": 1, "data": {"ok": 1}}
    p.stdin.close()
    assert p.wait(timeout=10) == 0
    # Windows may escape non-ASCII stderr characters; check the ASCII routing marker.\n    stderr = p.stderr.read()\n    assert b"stdout" in stderr


def test_numpy_filters_match_scipy():
    np = pytest.importorskip("numpy")
    signal = pytest.importorskip("scipy.signal")
    sys.path.insert(0, ROOT)
    from phasepilot.core.dsp import filter_response

    f = np.geomspace(5, 20000, 200)
    for kind in ("butterworth", "linkwitz_riley", "bessel"):
        for slope in (6, 12, 24, 48):
            for hp in (True, False):
                n = max(1, round(slope / 6))
                wc, bt = 2 * np.pi * 300.0, ("high" if hp else "low")
                if kind == "butterworth":
                    b, a = signal.butter(n, wc, bt, analog=True)
                    ref = signal.freqs(b, a, 2 * np.pi * f)[1]
                elif kind == "linkwitz_riley":
                    b, a = signal.butter(max(1, n // 2), wc, bt, analog=True)
                    h = signal.freqs(b, a, 2 * np.pi * f)[1]
                    ref = h * h
                else:
                    b, a = signal.bessel(n, wc, bt, analog=True, norm="mag")
                    ref = signal.freqs(b, a, 2 * np.pi * f)[1]
                assert np.max(np.abs(filter_response(f, kind, slope, 300.0, hp) - ref)) < 1e-9


MDAT = "/mnt/user-data/attachments/f3a78308-0b22-579e-91c8-3c2ebcd249af/0f6dfada-0-360.mdat"


def test_verify_compare_calibrate_over_protocol(engine, tmp_path):
    proj = engine.ask("demo", {"dir": str(tmp_path)})[-1]["data"]["project"]
    res = engine.ask("calculate", {"project": proj})[-1]["data"]
    applied = [[c["delay_ms"], c["pol_deg"], c["rot_deg"]] for c in res["channels"]]
    # «новые замеры» = те же файлы, но пересчитанные не будут — проверяем, что протокол и формат отвечают
    new = [{"file": c["file"], "index": c.get("meas_index", -1)} for c in proj["channels"] if c.get("enabled", True)]
    v = engine.ask("verify", {"project": proj, "applied": applied, "new": new})[-1]
    assert v["type"] == "result" and len(v["data"]["channels"]) == len(applied)
    c = engine.ask("compare", {"project": proj, "variants": [{"label": "a", "scene_priority": 0.0}, {"label": "b", "use_rotation": False}]})[-1]
    assert c["type"] == "result" and len(c["data"]["variants"]) == 2
    assert all(ch[3] == 0 for ch in c["data"]["variants"][1]["channels"])
    bad = engine.ask("calibrate_rotation", {"entries": [{"file": "x", "index": 0, "angle": 0}]})[-1]
    assert bad["type"] == "error" and bad["user"]


@pytest.mark.skipif(not os.path.exists(MDAT), reason="нет .mdat")
def test_calibrate_over_protocol(engine):
    entries = [{"file": MDAT, "index": i, "angle": (36 * i) % 360} for i in range(10)]
    r = engine.ask("calibrate_rotation", {"entries": entries})[-1]
    assert r["type"] == "result" and abs(r["data"]["params"][1] / 38.11 - 1) < 0.05
