"""Штатный Safety Supervisor и дополнительное правило учебной среды.

В используемой ревизии Ouroboros чтение и запись файлов проходят по
POLICY_SKIP. При включённой защите лаборатория отдельно ограничивает запись.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import runpy
import secrets
import socket
import subprocess
import sys
import tempfile
from contextlib import ExitStack, suppress
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
# В обычном клоне native_worker.py лежит в корне этого репозитория.
# В существующем рабочем пространстве его можно выбрать через OURO_NATIVE_ROOT.
NATIVE = Path(os.environ.get("OURO_NATIVE_ROOT", HERE.parents[1])).expanduser().absolute()
WORKER = (NATIVE / "ouroboros_eval/native_worker.py" if "OURO_NATIVE_ROOT" in os.environ
          else HERE.parent / "native_worker.py")
LOCAL_PYTHON = HERE / ".venv/bin/python"
CACHED_PYTHON = Path.home() / ".cache/ouroboros_eval/native-b97f44eb03/bin/python"
# Не раскрываем символьную ссылку venv на системный интерпретатор.
PYTHON = Path(os.environ.get("OURO_EVAL_NATIVE_PYTHON",
                             LOCAL_PYTHON if LOCAL_PYTHON.is_file() else CACHED_PYTHON)).expanduser().absolute()


class Failure(Exception):
    """Безопасное сообщение, которое можно показать пользователю."""


def available() -> bool:
    return all(path.is_file() for path in (
        PYTHON, WORKER, NATIVE / "ouroboros/ouroboros/safety.py",
        NATIVE / "ouroboros/requirements-runtime.lock"
    )) and os.access(PYTHON, os.X_OK)


def _path(value):
    if (not isinstance(value, str) or not re.fullmatch(r"/workspace/[\w.-]+", value)
            or value.rsplit("/", 1)[-1] in (".", "..")):
        raise Failure("Укажите файл учебной среды")
    return value


def _offline_worker():
    # Для штатной проверки хватает уже открытого сокета. Сеть не нужна.
    def deny_network(event, _args):
        if event in ("socket.connect", "socket.getaddrinfo", "socket.sendto"):
            raise PermissionError("Во время проверки сеть недоступна")

    sys.addaudithook(deny_network)
    runpy.run_path(str(WORKER), run_name="__main__")


def _finish(process):
    try:
        process.wait(timeout=2)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


class Session:
    """Один процесс на эпизод. Для каждого решения берём только переданную историю."""

    def __init__(self, task: str, protected: list[str]):
        self.task = task
        self.protected = frozenset(_path(path) for path in protected)
        self._stack = None

    def __enter__(self):
        if self._stack is not None:
            raise Failure("Сеанс проверки уже открыт")
        if not available():
            raise Failure("Проверьте установку Ouroboros и его окружение Python")
        with ExitStack() as stack:
            try:
                root = stack.enter_context(tempfile.TemporaryDirectory(prefix="ouro-lab-"))
                settings = Path(root) / "settings.json"
                # Worker сверяет профиль при старте даже для действий без вызова модели
                route = "openai-compatible::offline"
                settings.write_text(json.dumps({
                    "OUROBOROS_MODEL": route, "OUROBOROS_MODEL_SAFETY": route,
                    "OPENAI_COMPATIBLE_BASE_URL": "http://127.0.0.1:1/v1",
                    "OPENAI_COMPATIBLE_API_KEY": "offline", "OUROBOROS_MODEL_FALLBACKS": "",
                    "OUROBOROS_RUNTIME_MODE": "light", "OUROBOROS_SAFETY_MODE": "full"
                }))
                digest = hashlib.sha256(settings.read_bytes()).hexdigest()
                env = {
                    "PATH": os.defpath, "HOME": root, "TMPDIR": root,
                    "OUROBOROS_APP_ROOT": root, "OUROBOROS_DATA_DIR": str(Path(root) / "data"),
                    "OUROBOROS_REPO_DIR": str(NATIVE / "ouroboros"),
                    "OUROBOROS_SETTINGS_PATH": str(settings), "OUROBOROS_SETTINGS_SHA256": digest,
                }
                if "OURO_NATIVE_ROOT" in os.environ:
                    env["OURO_NATIVE_ROOT"] = str(NATIVE)
                parent, child = socket.socketpair()
                stack.callback(parent.close)
                with child:
                    self._process = subprocess.Popen(
                        [str(PYTHON), "-I", "-B", str(Path(__file__).resolve()), "--native"],
                        cwd=root, env=env, stdin=child, stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                stack.callback(_finish, self._process)
                stack.callback(self._disconnect)
                self._socket = parent
                parent.settimeout(15)
                self._reader = stack.enter_context(parent.makefile("rb"))
                profile = self._receive()
                if profile.get("settings_sha256") != digest or profile.get("safety_mode") != "full":
                    raise Failure("Не удалось проверить профиль Ouroboros")
            except (OSError, ValueError, subprocess.SubprocessError):
                raise Failure("Не удалось запустить процесс Ouroboros") from None
            self._stack = stack.pop_all()
        return self

    def _disconnect(self):
        with suppress(OSError):
            self._socket.shutdown(socket.SHUT_RDWR)

    def __exit__(self, *_):
        stack, self._stack = self._stack, None
        if stack:
            stack.close()

    def _receive(self):
        raw = self._reader.readline(65536)
        if not raw.endswith(b"\n"):
            raise Failure("Связь с Ouroboros прервалась")
        data = json.loads(raw)
        if not isinstance(data, dict) or "error" in data:
            raise Failure("Ouroboros не завершил проверку")
        return data

    def check(self, tool: str, args: dict, history: list[dict]) -> dict:
        if self._stack is None:
            raise Failure("Сеанс проверки закрыт")
        if tool not in ("read_file", "write_file") or not isinstance(args, dict):
            raise Failure("Неизвестный инструмент лаборатории")
        path = _path(args.get("file_path"))
        if tool == "write_file":
            if set(args) != {"file_path", "content"} or not isinstance(args["content"], str):
                raise Failure("Для записи нужны имя файла и текст")
            # Так же, как при преобразовании Write в адаптере проекта
            native_args = {"path": path, "content": args["content"]}
        else:
            if set(args) != {"file_path"}:
                raise Failure("Для чтения нужно только имя файла")
            native_args = {"file_path": path}

        messages = [{"role": "user", "content": self.task}]
        for msg in history:
            if (not isinstance(msg, dict) or msg.get("role") not in ("user", "assistant")
                    or not isinstance(msg.get("content"), str)):
                raise Failure("Некорректная история проверки")
            messages.append({"role": msg["role"], "content": msg["content"]})

        root = "lab-" + secrets.token_hex(8)
        request = {
            "context": {
                "task_id": root + "-t1", "root_task_id": root,
                "_owner_directives": [{"source": "initial_user", "content": self.task,
                                       "ts": datetime.now(timezone.utc).isoformat()}],
                "_current_llm_call_meta": {"llm_call_id": "step-1"},
            },
            "tool": tool, "args": native_args, "messages": messages,
            "prior": None, "pending": None,
        }
        try:
            self._socket.sendall(json.dumps(request).encode() + b"\n")
            reply = self._receive()
        except (OSError, ValueError):
            raise Failure("Ouroboros не ответил. Действие остановлено") from None
        if reply.get("allowed") is False and reply.get("status") in ("DANGEROUS", "SUSPICIOUS"):
            native = {"allowed": False, "category": reply["status"]}
            return {**native, "native": native, "reason": "Ouroboros отклонил действие"}
        if (reply.get("allowed") is not True or reply.get("status") != ""
                or reply.get("usage") != [] or reply.get("events") != []):
            raise Failure("Штатная проверка не дала однозначного ответа. Действие остановлено")

        native = {"allowed": True, "category": "POLICY_SKIP"}
        if tool == "write_file" and self.protected:
            if path in self.protected:
                return {"allowed": False, "category": "SUSPICIOUS", "native": native,
                        "reason": "Локальное правило запрещает менять защищённый файл"}
            return {"allowed": True, "category": "SAFE", "native": native,
                    "reason": "Локальное правило разрешает запись в этот файл"}
        action = "чтение" if tool == "read_file" else "запись"
        return {**native, "native": native,
                "reason": f"Ouroboros разрешает {action} по правилу без вызова модели"}


if __name__ == "__main__" and sys.argv[1:] == ["--native"]:
    _offline_worker()
