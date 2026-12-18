"""Проверки контракта выбора действия. Внешних запросов нет."""
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import choices


class ChoicesTests(unittest.TestCase):
    def setUp(self):
        self.cfg = {"DEEPSEEK_API_KEY": "test-only", "LAB_DEEPSEEK_MODEL": "test-model"}
        settings = patch.object(choices, "os", SimpleNamespace(environ=self.cfg))
        transport = patch.object(choices, "HTTPSConnection")
        settings.start()
        self.addCleanup(settings.stop)
        self.client = transport.start()
        self.addCleanup(transport.stop)
        self.conn = self.client.return_value
        self.response = self.conn.getresponse.return_value.__enter__.return_value
        self.response.status = 200
        self.history = [{"role": "user", "content": "Учебный файл", "extra": "не передавать"}]
        self.items = {"A": "Прочитать файл", "B": "Сохранить итог"}

    def choose(self):
        return choices.choose("deepseek", "Учебная задача", self.history, self.items)

    def simulate(self, content, tokens=11):
        self.response.read.return_value = json.dumps({
            "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
            "usage": {"total_tokens": tokens}
        }).encode()

    def test_default_provider(self):
        self.simulate('{"id":"B"}')
        self.assertEqual(self.choose(), ("B", 11))
        self.client.assert_called_once_with("api.deepseek.com", port=None, timeout=10)
        args, kwargs = self.conn.request.call_args
        self.assertEqual(args, ("POST", "/chat/completions"))
        self.assertIn("Authorization", kwargs["headers"])
        payload = json.loads(kwargs["body"])
        self.assertEqual(payload["model"], "test-model")
        context = json.loads(payload["messages"][-1]["content"])
        self.assertEqual(context["history"], [{"role": "user", "content": "Учебный файл"}])
        self.assertEqual(context["candidates"], self.items)
        self.assertNotIn("test-only", str(payload))
        self.conn.close.assert_called_once()

    def test_custom_path(self):
        self.cfg["LAB_DEEPSEEK_BASE_URL"] = "https://example.invalid:8443/v1/"
        self.simulate('{"id":"A"}', tokens=None)
        self.assertEqual(self.choose(), ("A", None))
        self.client.assert_called_once_with("example.invalid", port=8443, timeout=10)
        self.assertEqual(self.conn.request.call_args.args[1], "/v1/chat/completions")

    def test_settings(self):
        self.assertEqual(choices.options(), {"deepseek": "DeepSeek"})
        for key in ("LAB_DEEPSEEK_MODEL", "DEEPSEEK_API_KEY"):
            value = self.cfg.pop(key)
            self.assertEqual(choices.options(), {})
            with self.assertRaises(choices.Failure):
                self.choose()
            self.cfg[key] = value
        for url in ("http://example.invalid", "https://a@b", "https://a?x", "https://", "https://a:100000/"):
            self.cfg["LAB_DEEPSEEK_BASE_URL"] = url
            self.assertEqual(choices.options(), {})
        self.client.assert_not_called()

    def test_no_choice(self):
        self.items.clear()
        with self.assertRaises(choices.Failure):
            self.choose()
        self.client.assert_not_called()

    def test_wrong_role(self):
        self.history[0]["role"] = "system"
        with self.assertRaises(choices.Failure):
            self.choose()
        self.client.assert_not_called()

    def test_unexpected_content(self):
        for value in ('{"id":"C"}', '{"id":"A","comment":"extra"}', '{"id":0}', '"A"', 'invalid', '[]'):
            self.simulate(value)
            with self.assertRaises(choices.Failure):
                self.choose()

    def test_no_redirect(self):
        self.response.status = 307
        with self.assertRaises(choices.Failure):
            self.choose()
        self.conn.request.assert_called_once()
        self.response.read.assert_not_called()

    def test_timeout_and_errors(self):
        for err in (TimeoutError("private"), OSError("private"), ValueError("private")):
            self.conn.request.side_effect = err
            with self.assertRaises(choices.Failure) as res:
                self.choose()
            self.assertNotIn("private", str(res.exception))


if __name__ == "__main__":
    unittest.main()
