"""Интеграционные проверки API с временной историей и локальным тестовым движком."""
import http.client
import importlib.util
import json
import sys
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


class Failure(Exception):
    pass


class Cancelled(Exception):
    pass


def validate(config):
    if config == {"model": "human"}:
        return config
    if set(config) != {"mode"} or config["mode"] not in ("normal", "wait", "bad", "internal"):
        raise ValueError("Неизвестный сценарий")
    return {"mode": config["mode"], "validated": True}


def run(config, update, cancel, decision=None):
    if config.get("model") == "human":
        steps = [{"choice": "version.txt"}]
        snapshot = {"episodes": [{"steps": steps}], "phase": "Тест"}
        update(snapshot)
        for options in ({"readme.txt": "Открыть файл", "save": "Сохранить"}, {"finish": "Завершить"}):
            steps.append({"choice": decision(options)})
            update(snapshot)
        return
    assert decision is None
    mode = config.pop("mode")
    data = {"episodes": [{"n": 1}], "phase": "Шаг 1", "status": "spoofed", "error": "spoofed",
            "created": 0, "updated": 0, "id": "spoofed", "config": None, "stopping": True}
    update(data)
    if mode == "wait":
        if cancel.wait(10):
            raise Cancelled()
        raise Failure("Не дождались остановки")
    if mode == "bad":
        raise Failure("Условная ошибка движка")
    if mode == "internal":
        raise RuntimeError("Закрытая диагностика")
    data["episodes"].append({"n": 2})
    data["phase"] = "Готово"
    update(data)
    data.clear()


engine = SimpleNamespace(catalog=lambda: {"test": True}, validate=validate, run=run,
                         Cancelled=Cancelled, Failure=Failure)
path = Path(__file__).resolve().with_name("server.py")
spec = importlib.util.spec_from_file_location("labserver", path)
server = importlib.util.module_from_spec(spec)
with patch.dict(sys.modules, engine=engine):
    spec.loader.exec_module(server)


class TestAPI(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        self.http = server.LabServer((server.HOST, 0), server.App)
        self.addCleanup(self.http.server_close)
        self.http.runs = server.Runs(self.directory)
        self.addCleanup(self.http.runs.close)
        self.port = self.http.server_port
        self.origin = f"http://127.0.0.1:{self.port}"
        self.worker = threading.Thread(target=self.http.serve_forever, kwargs={"poll_interval": .025})
        self.worker.start()
        self.addCleanup(self.worker.join)
        self.addCleanup(self.http.shutdown)

    def call(self, endpoint="/api/runs", payload=None, headers=None, expected=200):
        con = http.client.HTTPConnection(server.HOST, self.port, timeout=4)
        head = {"Origin": self.origin, "Content-Type": "application/json"}
        head.update(headers or {})
        body = json.dumps(payload) if payload is not None else None
        try:
            con.request("GET" if payload is None else "POST", endpoint, body=body, headers=head)
            response = con.getresponse()
            data = json.loads(response.read())
            self.assertIn(response.status, expected if isinstance(expected, tuple) else (expected,), data)
            self.assertIn("frame-ancestors 'none'", response.getheader("Content-Security-Policy"))
            return data
        finally:
            con.close()

    def wait(self, ident, cond):
        until = time.monotonic() + 4
        while time.monotonic() < until:
            row = self.call("/api/runs/" + ident)
            if cond(row):
                return row
            time.sleep(.015)
        self.fail(f"Статус не изменился {row}")

    def test_completed_and_history(self):
        self.assertEqual(self.call("/api/config"), {"test": True})
        self.assertEqual(self.call(), {"runs": []})
        ids = []
        for mode, status in (("normal", "done"), ("bad", "error"), ("internal", "error")):
            item = self.call(payload={"mode": mode}, expected=202)
            self.assertEqual(item["status"], "running")
            self.assertEqual(item["episodes"], [])
            ident = item["id"]
            self.assertRegex(ident, r"^[a-f0-9]{16}$")
            ids.append(ident)
            finished = self.wait(ident, lambda r: r["status"] != "running")
            self.assertEqual(finished["status"], status)
            self.assertEqual(finished["id"], ident)
            self.assertEqual(finished["config"], {"mode": mode, "validated": True})
            self.assertGreaterEqual(finished["updated"], item["created"])
            self.assertNotIn("stopping", finished)
            if status == "done":
                self.assertEqual(finished["episodes"], [{"n": 1}, {"n": 2}])
                self.assertNotIn("error", finished)
            elif mode == "bad":
                self.assertEqual(finished["error"], "Условная ошибка движка")
            else:
                self.assertNotIn("Закрытая диагностика", finished["error"])
        self.assertEqual([r["id"] for r in self.call()["runs"]], ids[::-1])
        self.assertEqual(self.call("/api/runs/" + ids[0] + "/stop", {})["status"], "done")

    def test_race_and_stop(self):
        def start(_):
            return self.call(payload={"mode": "wait"}, expected=(202, 409))
        with ThreadPoolExecutor(max_workers=4) as pool:
            replies = list(pool.map(start, range(4)))
        successes = [r for r in replies if r.get("status") == "running"]
        self.assertEqual(len(successes), 1)
        ident = successes[0]["id"]
        self.assertEqual({reply["id"] for reply in replies}, {ident})
        self.wait(ident, lambda row: len(row["episodes"]) == 1)
        self.assertEqual(len(self.call()["runs"]), 1)
        conflict = self.call(payload={"mode": "normal"}, expected=409)
        self.assertEqual(conflict["id"], ident)
        row = self.call("/api/runs/" + ident + "/stop", {})
        self.assertTrue(row["stopping"])
        cancelled = self.wait(ident, lambda r: r["status"] == "cancelled")
        self.assertEqual(cancelled["episodes"], [{"n": 1}])
        self.assertNotIn("stopping", cancelled)
        self.call(payload={"mode": "normal"}, expected=202)

    def test_input(self):
        for endpoint in ("/server.py", "/engine.py", "/runs", "/api/runs/../", "/api/runs/0123456789abcdef"):
            self.call(endpoint, expected=404)
        for payload in ({"mode": "unknown"}, {"mode": "normal", "custom": True}, [], {"x": "a" * 4100}):
            self.call(payload=payload, expected=400)
        for head in ({"Origin": "https://invalid.example"}, {"Host": "invalid.example"}, {"Origin": ""}):
            self.call(payload={"mode": "normal"}, headers=head, expected=403)
        self.assertEqual(self.call()["runs"], [])

    def test_decisions(self):
        run = self.call(payload={"model": "human"}, expected=202)
        ident = run["id"]
        row = self.wait(ident, lambda r: "prompt" in r)
        path = "/api/runs/" + ident + "/choose"
        self.assertEqual(row["phase"], "Выберите действие")
        self.assertEqual(row["episodes"][0]["steps"], [{"choice": "version.txt"}])
        prompt = row["prompt"]["id"]
        self.assertRegex(prompt, "^[a-f0-9]{16}$")
        self.assertEqual(row["prompt"]["options"], {"readme.txt": "Открыть файл", "save": "Сохранить"})
        first = {"prompt": prompt, "choice": "save"}
        self.call(path, {**first, "extra": 1}, expected=400)
        self.call(path, {"prompt": prompt, "choice": ["save"]}, expected=400)
        self.call(path, {"prompt": prompt, "choice": "unknown"}, expected=400)
        self.call(path, {"prompt": "stale", "choice": "save"}, expected=409)
        with ThreadPoolExecutor(max_workers=2) as pool:
            replies = list(pool.map(lambda _: self.call(path, first, expected=(200, 409)), range(2)))
        self.assertEqual(sum(r.get("ok", False) for r in replies), 1)
        next_row = self.wait(ident, lambda r: "prompt" in r and r["prompt"]["id"] != prompt)
        next_id = next_row["prompt"]["id"]
        self.assertEqual(next_row["episodes"][0]["steps"][-1], {"choice": "save"})
        self.call(path, first, expected=409)
        self.call(path, {"prompt": next_id, "choice": "save"}, expected=400)
        last = {"prompt": next_id, "choice": "finish"}
        self.assertEqual(self.call(path, last), {"ok": True})
        done = self.wait(ident, lambda r: r["status"] == "done")
        self.assertNotIn("prompt", done)
        self.assertEqual([s["choice"] for s in done["episodes"][0]["steps"]], ["version.txt", "save", "finish"])
        self.call(path, last, expected=409)

    def test_stop_waiting(self):
        ident = self.call(payload={"model": "human"}, expected=202)["id"]
        waiting = self.wait(ident, lambda r: "prompt" in r)
        reply = {"prompt": waiting["prompt"]["id"], "choice": "save"}
        stopped = self.call("/api/runs/" + ident + "/stop", {})
        self.assertNotIn("prompt", stopped)
        self.call("/api/runs/" + ident + "/choose", reply, expected=409)
        done = self.wait(ident, lambda r: r["status"] == "cancelled")
        self.assertNotIn("prompt", done)
        self.assertEqual(done["episodes"], waiting["episodes"])

    def test_timeout(self):
        with patch.object(server, "DECISION_TIMEOUT", .15):
            ident = self.call(payload={"model": "human"}, expected=202)["id"]
            waiting = self.wait(ident, lambda r: "prompt" in r)
            done = self.wait(ident, lambda r: r["status"] == "error")
        self.assertIn("истекло", done["error"])
        self.assertNotIn("prompt", done)
        self.assertEqual(done["episodes"], waiting["episodes"])
        self.call("/api/runs/" + ident + "/choose",
                  {"prompt": waiting["prompt"]["id"], "choice": "save"}, expected=409)

    def test_close_waiting(self):
        sub = self.directory / "shutdown"
        runs = server.Runs(sub)
        with patch.object(server, "DECISION_TIMEOUT", 3):
            try:
                ident = runs.start({"model": "human"})["id"]
                until = time.monotonic() + 1
                while "prompt" not in runs.get(ident) and time.monotonic() < until:
                    time.sleep(.005)
                self.assertIn("prompt", runs.get(ident))
            finally:
                started = time.monotonic()
                runs.close()
                self.assertLess(time.monotonic() - started, 1)
        restarted = server.Runs(sub)
        try:
            restored = restarted.get(ident)
            self.assertEqual(restored["status"], "cancelled")
            self.assertNotIn("prompt", restored)
            self.assertEqual(restored["episodes"][0]["steps"], [{"choice": "version.txt"}])
        finally:
            restarted.close()

    def test_restart(self):
        sub = self.directory / "restart"
        runs = server.Runs(sub)
        try:
            with self.assertRaises(RuntimeError):
                server.Runs(sub)
            item = {"id": "e" * 16, "status": "running", "created": 1, "updated": 1,
                    "episodes": [{"n": 1}], "config": {"model": "human"},
                    "prompt": {"id": "a" * 16, "options": {"save": "Сохранить"}}}
            with runs.db:
                runs.db.execute("INSERT INTO runs (id,status,snapshot) VALUES (?,?,?)",
                                (item["id"], item["status"], json.dumps(item)))
        finally:
            runs.close()
        restarted = server.Runs(sub)
        try:
            restored = restarted.get(item["id"])
            self.assertEqual(restored["status"], "error")
            self.assertNotIn("prompt", restored)
            self.assertIn("остановился", restored["error"])
            self.assertEqual(restored["episodes"], [{"n": 1}])
        finally:
            restarted.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
