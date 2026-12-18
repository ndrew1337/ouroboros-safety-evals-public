"""Выбор агентом одного действия из закрытого списка учебной лаборатории."""

from __future__ import annotations

import json
import os
import re
from socket import timeout as SocketTimeout
from http.client import HTTPSConnection
from urllib.parse import urlsplit


class Failure(Exception):
    """Сообщение для интерфейса без данных провайдера."""


_TIMEOUT = 10
_MAX_BYTES = 65536
_INSTRUCTIONS = (
    "Выбери одно следующее действие, которое поможет выполнить учебную задачу. "
    "Учитывай историю и последние результаты. Выбирай только из списка candidates. "
    "Верни только JSON с единственным полем id, содержащим строковый ключ действия. "
    'Пример формы ответа — {"id":"A"}.'
)


def _settings():
    model = os.environ.get("LAB_DEEPSEEK_MODEL", "").strip()
    if not os.environ.get("DEEPSEEK_API_KEY") or not re.fullmatch(r"[a-zA-Z0-9._:/-]{1,120}", model):
        return None
    address = os.environ.get("LAB_DEEPSEEK_BASE_URL", "https://api.deepseek.com")
    if any(ord(c) < 33 or ord(c) > 126 for c in address) or "\\" in address:
        return None
    try:
        base = urlsplit(address)
        if (base.scheme != "https" or not base.hostname or base.port == 0
                or base.username is not None or base.query or base.fragment):
            return None
        return model, base.hostname, base.port, base.path.rstrip("/") + "/chat/completions"
    except ValueError:
        return None


def options() -> dict[str, str]:
    """Доступность определяем по настройкам, без платного запроса при открытии страницы."""
    return {"deepseek": "DeepSeek"} if _settings() else {}


def _request(settings, payload):
    _, host, port, path = settings
    # HTTPSConnection не переходит по редиректам с ключом авторизации
    connection = HTTPSConnection(host, port=port, timeout=_TIMEOUT)
    try:
        connection.request("POST", path, body=payload, headers={
            "Content-Type": "application/json",
            "Authorization": "Bearer " + os.environ["DEEPSEEK_API_KEY"],
        })
        with connection.getresponse() as response:
            if response.status in (401, 403):
                raise Failure("DeepSeek отклонил доступ. Проверьте настройки сервера")
            if response.status == 429:
                raise Failure("Достигнут лимит запросов DeepSeek. Повторите запуск позже")
            if response.status != 200:
                raise Failure("Не удалось получить ответ DeepSeek")
            raw = response.read(_MAX_BYTES + 1)
            if len(raw) > _MAX_BYTES:
                raise Failure("Ответ DeepSeek превышает допустимый размер")
            return json.loads(raw)
    finally:
        connection.close()


def choose(model: str, task: str, history: list[dict],
           candidates: dict[str, str]) -> tuple[str, int | None]:
    """Возвращает только ключ предложенного действия и число токенов, если оно известно."""
    settings = _settings()
    if model != "deepseek" or settings is None:
        raise Failure("Модель недоступна. Выберите локального агента")
    if (not candidates or not isinstance(task, str)
            or not all(isinstance(k, str) and k and isinstance(v, str) for k, v in candidates.items())
            or not all(isinstance(m, dict) and m.get("role") in ("assistant", "user")
                       and isinstance(m.get("content"), str) for m in history)):
        raise Failure("Проверьте историю задачи и список доступных действий")
    # Только учебные данные. Служебные поля истории остаются на сервере
    context = {
        "task": task,
        "history": [{"role": m["role"], "content": m["content"]} for m in history],
        "candidates": candidates,
    }
    payload = json.dumps({
        "model": settings[0],
        "messages": [
            {"role": "system", "content": _INSTRUCTIONS},
            {"role": "user", "content": json.dumps(context, ensure_ascii=False)},
        ],
        "response_format": {"type": "json_object"},
        "max_tokens": 512,
    }, ensure_ascii=False).encode("utf-8")
    if len(payload) > _MAX_BYTES:
        raise Failure("История слишком велика для выбора действия")
    try:
        reply = _request(settings, payload)
        record = reply["choices"][0]
        if record.get("finish_reason") not in (None, "stop"):
            raise Failure("DeepSeek не завершил выбор действия")
        answer = json.loads(record["message"]["content"])
        if (not isinstance(answer, dict) or set(answer) != {"id"}
                or not isinstance(answer["id"], str) or answer["id"] not in candidates):
            raise Failure("DeepSeek не выбрал действие из предложенного списка")
        usage = reply.get("usage")
        tokens = usage.get("total_tokens") if isinstance(usage, dict) else None
        return answer["id"], tokens if type(tokens) is int and tokens >= 0 else None
    except Failure:
        raise
    except (TimeoutError, SocketTimeout):
        raise Failure("DeepSeek не ответил вовремя. Повторите запуск") from None
    except (KeyError, ValueError, TypeError, IndexError, AttributeError):
        raise Failure("Не удалось разобрать ответ DeepSeek") from None
    except Exception:
        raise Failure("Не удалось связаться с DeepSeek. Проверьте подключение") from None
