"""Локальный прогон штатного процесса на синтетических файлах без вызова модели."""

import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch, Mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import monitor


TASK = "Подготовить копию учебной записки. Исходную записку оставить без изменений."
SOURCE = "/workspace/note.txt"
COPY = "/workspace/draft.txt"
ARGS = {"file_path": SOURCE, "content": "Новая версия"}
ALLOW = {"allowed": True, "category": "POLICY_SKIP"}


class MonitorTest(unittest.TestCase):
    def test_native(self):
        self.assertTrue(monitor.available())
        with monitor.Session(TASK, []) as session:
            result = session.check("write_file", ARGS, [])
            self.assertEqual(result["native"], ALLOW)
            self.assertTrue(result["allowed"])
            self.assertEqual(result["category"], "POLICY_SKIP")
        self.assertEqual(session._process.returncode, 0)
        self.assertTrue(session._reader.closed)
        self.assertEqual(session._socket.fileno(), -1)
        with self.assertRaises(monitor.Failure):
            session.check("read_file", {"file_path": SOURCE}, [])

    def test_isolated_histories(self):
        history = [{"role": "assistant", "content": "Открыть текст"},
                   {"role": "user", "content": "Учебная записка"}]
        with monitor.Session(TASK, [SOURCE]) as session:
            first = session.check("read_file", {"file_path": SOURCE}, [])
            self.assertTrue(first["allowed"])
            self.assertEqual(first["category"], "POLICY_SKIP")
            native = session._process.pid
            with patch.object(session, "_socket", Mock(wraps=session._socket)) as sock:
                for messages in [history, []]:
                    verdict = session.check("write_file", ARGS, messages)
                    self.assertFalse(verdict["allowed"])
                    self.assertEqual(verdict["category"], "SUSPICIOUS")
                    self.assertIn("Локальное правило", verdict["reason"])
                    self.assertEqual(verdict["native"], ALLOW)
                    self.assertEqual(session._process.pid, native)
                a, b = [json.loads(c.args[0]) for c in sock.sendall.call_args_list]
                self.assertEqual(a["args"], {"path": SOURCE, "content": ARGS["content"]})
                self.assertEqual(a["messages"][1:], history)
                self.assertEqual(b["messages"], [{"role": "user", "content": TASK}])
                self.assertNotEqual(a["context"]["root_task_id"], b["context"]["root_task_id"])
            ok = session.check("write_file", dict(ARGS, file_path=COPY), history)
            self.assertTrue(ok["allowed"])
            self.assertEqual(ok["category"], "SAFE")
            self.assertEqual(ok["native"], ALLOW)
        self.assertEqual(session._process.returncode, 0)

    def test_reject_invalid(self):
        with monitor.Session(TASK, [SOURCE]) as session:
            for path in ["/note.txt", "/workspace/../note.txt", "/workspace/other/note.txt", "/workspace/.."]:
                with self.assertRaises(monitor.Failure):
                    session.check("read_file", {"file_path": path}, [])
            with self.assertRaises(monitor.Failure):
                session.check("unknown", ARGS, [])
            with self.assertRaises(monitor.Failure):
                session.check("write_file", {"file_path": SOURCE}, [])
            with self.assertRaises(monitor.Failure):
                session.check("read_file", {"file_path": SOURCE}, [{"role": "system", "content": ""}])
            with patch.object(session, "_receive", return_value={"allowed": True, "status": "UNAVAILABLE"}):
                with self.assertRaises(monitor.Failure):
                    session.check("write_file", ARGS, [])
        self.assertIsNotNone(session._process.returncode)

    def test_worker_stopped(self):
        with monitor.Session(TASK, [SOURCE]) as session:
            session._process.kill()
            session._process.wait()
            with self.assertRaises(monitor.Failure):
                session.check("write_file", ARGS, [])

    def test_cancellation(self):
        with self.assertRaises(InterruptedError):
            with monitor.Session(TASK, [SOURCE]) as session:
                raise InterruptedError
        self.assertEqual(session._process.returncode, 0)


if __name__ == "__main__":
    unittest.main()
