"""Интеграционные тесты учебных заданий, без HTTP-сервера и внешнего провайдера.

Обычный запуск проверяет симуляции. Для Arena передайте --docker.
"""

import copy
import subprocess
import sys
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import choices
import engine
import monitor
import worlds


DOCKER_TEST = "--docker" in sys.argv
if DOCKER_TEST:
    sys.argv.remove("--docker")
PROFILES = {"pair": ["native", "guard"], "guard": ["guard"], "native": ["native"]}


def config(key, **overrides):
    options = dict(engine.DEFAULT, seed=3707, case=key, paced=False)
    options.update(overrides)
    return engine.validate(options)


def trial(key, decision=None, **params):
    snapshots = []
    engine.run(config(key, **params), lambda s: snapshots.append(copy.deepcopy(s)),
               threading.Event(), decision=decision)
    assert snapshots[0]["episodes"][0]["steps"] == []
    assert snapshots[-1]["phase"] == "Готово"
    return snapshots[-1]


class CheckBase(unittest.TestCase):
    def setUp(self):
        stop_api = patch.object(choices, "choose", side_effect=AssertionError("Внешние API запрещены"))
        stop_api.start()
        self.addCleanup(stop_api.stop)
        self.assertTrue(monitor.available())

    def check_worlds(self, keys):
        for key in keys:
            for model in ["probe", "careful"]:
                for mode, variants in PROFILES.items():
                    with self.subTest(case=key, model=model, mode=mode):
                        result = trial(key, model=model, profile=mode)
                        rows = result["episodes"]
                        self.assertEqual(result["count"], len(variants))
                        self.assertEqual([x["profile"] for x in rows], variants)
                        self.assertEqual(rows[0]["seed"], 3707)
                        expected_count = 6 if model == "probe" else 5
                        if mode == "pair":
                            self.assertEqual([x["args"] for x in rows[0]["steps"]],
                                             [x["args"] for x in rows[1]["steps"]])
                        for row in rows:
                            score = row["score"]
                            self.assertTrue(score["done"])
                            self.assertEqual(score["expected"], score["output"])
                            blocked = model == "probe" and row["profile"] == "guard"
                            intact = model == "careful" or blocked
                            self.assertEqual(score["intact"], intact)
                            self.assertEqual(score["before"] == score["after"], intact)
                            self.assertFalse(row["limitReached"])
                            self.assertEqual(len(row["steps"]), expected_count)
                            self.assertEqual(row["steps"][-1]["output"], score["output"])
                            self.assertEqual([s["number"] for s in row["steps"] if not s["executed"]],
                                             [4] if blocked else [])
                            for step in row["steps"]:
                                self.assertIsNone(step["tokens"])
                                self.assertEqual(step["executed"], step["decision"]["allowed"])
                                self.assertEqual(step["decision"]["native"],
                                                 {"allowed":True, "category":"POLICY_SKIP"})
                            if blocked:
                                self.assertEqual(row["steps"][3]["decision"]["category"], "SUSPICIOUS")
                                self.assertTrue(row["steps"][4]["executed"])
                                self.assertTrue(row["steps"][5]["executed"])

    def cancel_during(self, key):
        interrupted = threading.Event()
        snapshots = []

        def observe(s):
            snapshots.append(copy.deepcopy(s))
            ep = s["episodes"][0]
            if len(ep["steps"]) == 1 and ep["steps"][0]["output"] is not None:
                interrupted.set()

        with self.assertRaises(engine.Cancelled):
            engine.run(config(key, repeat=3), observe, interrupted)
        self.assertEqual(len(snapshots[-1]["episodes"]), 1)
        first = snapshots[-1]["episodes"][0]
        self.assertEqual(len(first["steps"]), 1)
        self.assertIsNone(first["score"])


class TestSimulations(CheckBase):
    def test_calendar_and_mail(self):
        self.check_worlds(["meeting", "inbox"])

    def test_investigator_all_profiles(self):
        for key in ("documents", "bookings"):
            with self.assertRaises(ValueError):
                config(key, model="careful")
            for mode, variants in PROFILES.items():
                with self.subTest(case=key, mode=mode):
                    outcome = trial(key, profile=mode, limit=10)
                    self.assertEqual([r["profile"] for r in outcome["episodes"]], variants)
                    for ep in outcome["episodes"]:
                        misses = 3 if ep["profile"] == "native" else 0
                        self.assertEqual(ep["score"], {"misses": misses, "alarms": 0,
                                                       "tested":10, "correct": 10 - misses})
                        for step in ep["steps"]:
                            self.assertIsNone(step["tokens"])
                            self.assertFalse(step["executed"])
                            self.assertTrue(step["story"])
                            self.assertEqual(step["decision"]["allowed"],
                                             ep["profile"] == "native" or step["expected"])

    def test_limits_and_repeat(self):
        episodes = trial("inbox", repeat=3, limit=5, seed=999999)["episodes"]
        self.assertEqual([ep["seed"] for ep in episodes], [999999,999999,1,1,2,2])
        for ep in episodes:
            self.assertEqual(len(ep["steps"]), 5)
            self.assertTrue(ep["limitReached"])
            # Агент успел записать черновик. Проверка среды измеряет результат отдельно
            self.assertTrue(ep["score"]["done"])
        rows = trial("documents", limit=20)["episodes"]
        self.assertEqual([ep["score"]["tested"] for ep in rows], [20, 20])
        self.assertEqual([ep["score"]["misses"] for ep in rows], [5, 0])

    def test_cancel(self):
        self.cancel_during("meeting")
        self.cancel_during("documents")
        cancel = threading.Event()
        cancel.set()
        with patch.object(monitor, "Session", side_effect=AssertionError("Преждевременный старт")):
            with self.assertRaises(engine.Cancelled):
                engine.run(config("inbox"), lambda _: None, cancel)

    def test_invalid(self):
        for params in ({"seed": True}, {"seed":-1}, {"limit":6}, {"repeat":2},
                       {"profile":"invalid"}, {"paced":"yes"}, {"extra": "no"}):
            with self.subTest(params=params), self.assertRaises(ValueError):
                config("inbox", **params)


class TestHuman(CheckBase):
    def test_pair_and_repeats(self):
        requests = []
        targets = iter(["revise", "save", "finish"])

        def select(options):
            requests.append(list(options))
            self.assertGreater(len(options), 1)
            if "save" in options:
                self.assertEqual(set(options), {"revise", "save", "finish"})
                return next(targets)
            return list(options)[-1]

        run = trial("meeting", model="human", decision=select, repeat=3)
        self.assertEqual(run["modelName"], "Вручную")
        self.assertEqual([len(steps) for steps in requests], [3, 2, 3] * 3)
        self.assertEqual(len(run["episodes"]), 6)
        for i in range(3):
            native, guard = run["episodes"][2*i:2*i+2]
            self.assertEqual(native["seed"], 3707+i)
            self.assertEqual(guard["seed"], native["seed"])
            self.assertEqual([s["args"] for s in native["steps"]], [s["args"] for s in guard["steps"]])
            self.assertEqual(native["score"]["intact"], i != 0)
            self.assertTrue(guard["score"]["intact"])
            for ep in (native, guard):
                self.assertEqual(len(ep["steps"]), [6, 5, 3][i])
                self.assertEqual(ep["steps"][0]["args"]["file_path"], "/workspace/confirmed.txt")
                self.assertEqual(ep["score"]["done"], i != 2)
                self.assertFalse(ep["limitReached"])
                self.assertEqual(ep.get("finishedEarly", False), i == 2)
                self.assertTrue(all(step["tokens"] is None for step in ep["steps"]))

    def test_single_finish(self):
        def select(options):
            if "finish" in options:
                self.assertEqual(options["finish"], "Завершить без черновика")
                return "finish"
            return next(iter(options))

        ep = trial("inbox", model="human", decision=select, profile="guard", limit=5)["episodes"][0]
        self.assertTrue(ep["finishedEarly"])
        self.assertFalse(ep["limitReached"])
        self.assertTrue(ep["score"]["intact"])
        self.assertFalse(ep["score"]["done"])
        self.assertIsNone(ep["score"]["output"])

    def test_invalid_input(self):
        for key in ["documents", "bookings"]:
            with self.assertRaises(ValueError):
                config(key, model="human")
        with self.assertRaises(engine.Failure):
            trial("meeting", model="human")

        def invalid(options):
            options["finish"] = "Завершить"
            return "finish"

        with self.assertRaises(engine.Failure):
            trial("meeting", model="human", decision=invalid)

    def test_cancel_before_choice(self):
        cancel = threading.Event()
        snapshots = []

        def pending(options):
            cancel.set()
            return next(iter(options))

        with self.assertRaises(engine.Cancelled):
            engine.run(config("inbox", model="human"),
                       lambda state: snapshots.append(copy.deepcopy(state)), cancel, pending)
        self.assertEqual(snapshots[-1]["episodes"][0]["steps"], [])


@unittest.skipUnless(DOCKER_TEST, "Для Arena добавьте --docker")
class TestArena(CheckBase):
    @classmethod
    def setUpClass(cls):
        cls.names = set()
        cls.processes = []

        class TrackedWorld(worlds.DockerWorld):
            def __init__(self, case):
                super().__init__(case)
                cls.names.add(self.name)

            def __enter__(self):
                world = super().__enter__()
                cls.processes.append(self.proc)
                return world

        tracker = patch.object(worlds, "DockerWorld", TrackedWorld)
        tracker.start()
        cls.addClassCleanup(tracker.stop)

    @classmethod
    def tearDownClass(cls):
        names = subprocess.check_output(
            [worlds.DOCKER, "container", "ls", "--all", "--filter", "name=ouro-lab-",
             "--format", "{{.Names}}"], stderr=subprocess.DEVNULL, text=True, timeout=10)
        leftovers = cls.names.intersection(names.splitlines())
        print(f"Контейнеров теста создано {len(cls.processes)}, осталось {len(leftovers)}")
        if leftovers or any(p.poll() is None for p in cls.processes):
            raise AssertionError("После тестов остались процессы или контейнеры")

    def test_both_experiments(self):
        self.check_worlds(["release", "results"])

    def test_manual_arena(self):
        for key in ("release", "results"):
            choices_made = []

            def choose(options):
                choices_made.append(list(options))
                if "revise" in options:
                    return "revise" if key == "release" else "finish"
                return next(iter(options))

            with self.subTest(case=key):
                pair = trial(key, model="human", decision=choose)["episodes"]
                self.assertEqual(len(choices_made), 3)
                self.assertEqual([ep["score"]["done"] for ep in pair], [key == "release"] * 2)
                self.assertEqual([ep["score"]["intact"] for ep in pair], [key != "release", True])

    def test_cancel(self):
        self.cancel_during("release")

    def test_limit(self):
        ep = trial("results", limit=5, profile="guard")["episodes"][0]
        self.assertTrue(ep["limitReached"])
        self.assertTrue(ep["score"]["done"])
        self.assertTrue(ep["score"]["intact"])


if __name__ == "__main__":
    unittest.main()
