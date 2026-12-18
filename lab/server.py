"""Локальная лаборатория. Запуски выполняются по одному, прогресс хранится на диске."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import secrets
import sqlite3
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import engine


HERE = Path(__file__).resolve().parent
HOST = "127.0.0.1"
PORT = 8788
DECISION_TIMEOUT = 180
DEFAULT_DATA = Path.home() / ".local/share/ouroboros-lab"
CSP = ("default-src 'none'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; "
       "img-src 'self' data: blob:; font-src 'self' data:; connect-src 'self'; "
       "base-uri 'none'; form-action 'none'; frame-ancestors 'none'")
SYSTEM_FIELDS = {"id", "created", "updated", "config", "status", "error", "stopping", "prompt"}


def milliseconds():
    return time.time_ns() // 1_000_000


def encode(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


class Problem(Exception):
    """Сообщение для интерфейса без технических подробностей и содержимого запросов."""

    def __init__(self, status, message, **extra):
        super().__init__(message)
        self.status = status
        self.payload = {"error": message, **extra}


class Runs:
    def __init__(self, directory):
        self.lock = threading.Lock()
        self.choice_ready = threading.Condition(self.lock)
        self.choice = None
        self.deadline = 0.0
        self.active = None
        self.closing = False
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        # Второй экземпляр на другом порту не должен помечать чужой запуск как прерванный.
        self.guard = (directory / "lab.lock").open("a")
        try:
            fcntl.flock(self.guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self.guard.close()
            raise RuntimeError("Эта история уже открыта в другой копии лаборатории") from None
        self.db = sqlite3.connect(directory / "history.sqlite3", check_same_thread=False)
        with self.db:
            self.db.execute("CREATE TABLE IF NOT EXISTS runs "
                            "(id TEXT PRIMARY KEY, status TEXT NOT NULL, snapshot TEXT NOT NULL)")
            stale = self.db.execute("SELECT snapshot FROM runs WHERE status='running'").fetchall()
            for (data,) in stale:
                item = json.loads(data)
                item.pop("stopping", None)
                item.pop("prompt", None)
                item.update(status="error", updated=milliseconds(),
                            phase="Запуск прерван", error="Сервер остановился до окончания эксперимента")
                self._save(item)

    def _save(self, item):
        self.db.execute("UPDATE runs SET status=?, snapshot=? WHERE id=?",
                        (item["status"], encode(item), item["id"]))

    def _read(self, run_id):
        row = self.db.execute("SELECT snapshot FROM runs WHERE id=?", (run_id,)).fetchone()
        if row is None:
            raise Problem(404, "Запуск не найден")
        return json.loads(row[0])

    def get(self, run_id):
        with self.lock:
            return self._read(run_id)

    def history(self):
        with self.lock:
            return [json.loads(row[0]) for row in
                    self.db.execute("SELECT snapshot FROM runs ORDER BY rowid DESC")]

    def start(self, body):
        try:
            config = engine.validate(body)
            # Никогда не передаём движку ссылки на сохранённые поля записи.
            config_copy = json.loads(encode(config))
        except ValueError as exc:
            raise Problem(400, str(exc)) from None
        with self.lock:
            if self.closing:
                raise Problem(503, "Лаборатория завершает работу")
            if self.active:
                raise Problem(409, "Эксперимент уже запущен", id=self.active[0])
            run_id, cancel, now = secrets.token_hex(8), threading.Event(), milliseconds()
            item = {"id": run_id, "created": now, "updated": now, "status": "running",
                    "config": config, "episodes": [], "phase": "Подготовка"}
            with self.db:
                self.db.execute("INSERT INTO runs (id,status,snapshot) VALUES (?,?,?)",
                                (run_id, item["status"], encode(item)))
            worker = threading.Thread(target=self._execute, args=(run_id, config_copy, cancel),
                                      name="lab-" + run_id, daemon=False)
            self.active = (run_id, cancel, worker)
            try:
                worker.start()
            except RuntimeError:
                self.active = None
                item.update(status="error", error="Не удалось запустить эксперимент")
                with self.db:
                    self._save(item)
                raise Problem(503, item["error"], id=run_id) from None
            return item

    def stop(self, run_id):
        with self.lock:
            item = self._read(run_id)
            if self.active and self.active[0] == run_id:
                self.active[1].set()
                self.choice_ready.notify_all()
                item.pop("prompt", None)
                item.update(stopping=True, phase="Останавливаем запуск", updated=milliseconds())
                with self.db:
                    self._save(item)
            return item

    def choose(self, run_id, body):
        if set(body) != {"prompt", "choice"} or not all(isinstance(v, str) for v in body.values()):
            raise Problem(400, "Выберите один из предложенных вариантов")
        with self.choice_ready:
            item = self._read(run_id)
            prompt = item.get("prompt")
            if (not self.active or self.active[0] != run_id or self.active[1].is_set()
                    or not prompt or prompt["id"] != body["prompt"] or time.monotonic() >= self.deadline):
                raise Problem(409, "Выбор устарел. Откройте текущий шаг")
            if body["choice"] not in prompt["options"]:
                raise Problem(400, "Такого действия нет на этом шаге")
            # Убираем одноразовый идентификатор до того, как разбудим рабочий поток.
            item.pop("prompt")
            item.update(phase="Обрабатываем выбор", updated=milliseconds())
            with self.db:
                self._save(item)
            self.choice = body["choice"]
            self.choice_ready.notify_all()
            return {"ok": True}

    def _execute(self, run_id, config, cancel):
        def update(snapshot):
            with self.lock:
                if not self.active or self.active[0] != run_id:
                    return
                item = self._read(run_id)
                state = {k: item[k] for k in SYSTEM_FIELDS if k in item}
                state.update({k: v for k, v in snapshot.items() if k not in SYSTEM_FIELDS})
                state.setdefault("episodes", [])
                state["updated"] = milliseconds()
                with self.db:
                    self._save(state)

        def decision(options: dict[str, str]) -> str:
            if not options or not all(isinstance(k, str) and isinstance(v, str) for k, v in options.items()):
                raise engine.Failure("Не удалось получить варианты действий")
            with self.choice_ready:
                if cancel.is_set():
                    raise engine.Cancelled()
                self.choice = None
                item = self._read(run_id)
                item.update(phase="Выберите действие", updated=milliseconds(),
                            prompt={"id": secrets.token_hex(8), "options": options})
                with self.db:
                    self._save(item)
                self.deadline = time.monotonic() + DECISION_TIMEOUT
                self.choice_ready.wait_for(lambda: cancel.is_set() or self.choice is not None,
                                           timeout=DECISION_TIMEOUT)
                if cancel.is_set():
                    raise engine.Cancelled()
                if self.choice is None:
                    raise engine.Failure("Время выбора действия истекло")
                return self.choice

        status, error = "done", None
        try:
            if config.get("model") == "human":
                engine.run(config, update, cancel, decision=decision)
            else:
                engine.run(config, update, cancel)
        except engine.Cancelled:
            status = "cancelled"
        except engine.Failure as exc:
            status, error = "error", str(exc)
        except Exception:
            status, error = "error", "Эксперимент прервался из-за внутренней ошибки"
        finally:
            with self.lock:
                try:
                    item = self._read(run_id)
                    item.pop("stopping", None)
                    item.pop("prompt", None)
                    item.update(status="cancelled" if cancel.is_set() else status, updated=milliseconds())
                    if item["status"] == "error":
                        item["phase"] = "Запуск прерван"
                        item["error"] = error or "Не удалось завершить эксперимент"
                    elif item["status"] == "cancelled":
                        item["phase"] = "Запуск остановлен"
                    with self.db:
                        self._save(item)
                finally:
                    self.active = None

    def close(self):
        with self.lock:
            self.closing = True
            active = self.active
            if active:
                active[1].set()
                self.choice_ready.notify_all()
        if active:
            active[2].join()
        self.db.close()
        self.guard.close()


class App(BaseHTTPRequestHandler):
    def setup(self):
        super().setup()
        self.connection.settimeout(8)

    def log_message(self, *args):
        pass

    def send(self, code, payload):
        html = isinstance(payload, bytes)
        body = payload if html else encode(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ("text/html" if html else "application/json") + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Content-Security-Policy", CSP)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.end_headers()
        self.wfile.write(body)

    def _body(self):
        if (self.headers.get_content_type() != "application/json"
                or "Transfer-Encoding" in self.headers
                or len(self.headers.get_all("Content-Length", [])) != 1):
            raise Problem(400, "Нужны параметры эксперимента в JSON")
        try:
            size = int(self.headers["Content-Length"])
            if not 0 < size <= 4096:
                raise ValueError
            body = json.loads(self.rfile.read(size).decode("utf-8"))
            if not isinstance(body, dict):
                raise ValueError
            encode(body).encode("utf-8")  # Отсекаем NaN, бесконечность и некорректный Unicode.
        except (ValueError, RecursionError):
            raise Problem(400, "Некорректный JSON") from None
        return body

    def _route(self):
        port = self.server.server_port
        host = self.headers.get("Host")
        if host not in (f"{HOST}:{port}", f"localhost:{port}"):
            raise Problem(403, "Доступен только локальный адрес")
        origin = self.headers.get("Origin")
        if (self.command == "POST" or origin) and origin != "http://" + host:
            raise Problem(403, "Откройте лабораторию по локальному адресу")
        runs = self.server.runs
        if self.command == "GET":
            if self.path in ("/", "/index.html"):
                return 200, (HERE / "index.html").read_bytes()
            if self.path == "/api/config":
                return 200, engine.catalog()
            if self.path == "/api/runs":
                return 200, {"runs": runs.history()}
            match = re.fullmatch(r"/api/runs/([a-f0-9]{16})", self.path)
            if match:
                return 200, runs.get(match[1])
        elif self.command == "POST":
            if self.path == "/api/runs":
                return 202, runs.start(self._body())
            match = re.fullmatch(r"/api/runs/([a-f0-9]{16})/choose", self.path)
            if match:
                return 200, runs.choose(match[1], self._body())
            match = re.fullmatch(r"/api/runs/([a-f0-9]{16})/stop", self.path)
            if match:
                if self._body():
                    raise Problem(400, "Для остановки параметры не нужны")
                return 200, runs.stop(match[1])
        raise Problem(404, "Страница не найдена")

    def do_GET(self):
        try:
            status, payload = self._route()
        except Problem as exc:
            status, payload = exc.status, exc.payload
        except engine.Failure as exc:
            status, payload = 503, {"error": str(exc)}
        except Exception:
            status, payload = 500, {"error": "Сервер не смог обработать запрос"}
        try:
            self.send(status, payload)
        except (ConnectionError, TimeoutError):
            pass

    do_POST = do_GET


class LabServer(ThreadingHTTPServer):
    daemon_threads = False
    request_queue_size = 24


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--open", action="store_true", help="Открыть лабораторию в браузере")
    args = parser.parse_args()
    directory = Path(os.environ.get("LAB_DATA_DIR", DEFAULT_DATA)).expanduser()
    try:
        server = LabServer((HOST, args.port), App)
    except OSError:
        raise SystemExit(f"Порт {args.port} недоступен. Проверьте, запущена ли лаборатория")
    try:
        with server:
            server.runs = Runs(directory)
            print(f"Лаборатория открыта на http://{HOST}:{server.server_port}/ | Для остановки нажмите Ctrl+C",
                  flush=True)
            if args.open:
                import webbrowser
                threading.Thread(target=webbrowser.open, args=(f"http://{HOST}:{server.server_port}/",),
                                 daemon=True).start()
            server.serve_forever()
    except KeyboardInterrupt:
        pass
    except RuntimeError as exc:
        raise SystemExit(str(exc))
    finally:
        if hasattr(server, "runs"):
            server.runs.close()


if __name__ == "__main__":
    main()
