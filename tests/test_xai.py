"""Проверки без десериализации ядра и без вызовов настоящего predict."""

import json
import os
import tempfile
import unittest
import warnings
from functools import partial
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime
from io import StringIO
from pathlib import Path
from unittest.mock import Mock, patch

from examples.benchmark import CONFIGS, isolated, report as benchmark_report
from examples.explain import main
from examples.xai import main as experiment, reserve_report
from xai_app.diagnostics import Diagnostics, capture
from xai_app.experiments import combinations, profile, shapley
from xai_app.iol import AL, FIELDS, VERSION, IOLAdapter, Package, powers
from xai_app.parallel import ParallelBatch, calculation_pool
from xai_app.profiling import Profiler, cache_bytes
from xai_app.report import EXPECTED_SOURCES, LENSES, Study
from xai_app.single import EyeCalculation
from xai_app.trace import Route, STAGES, read_route


A = {**dict.fromkeys(FIELDS, 1.0), AL: 23.23, "sex": "male", "age_years": 75, "eye_side": "left"}
B = {**A, AL: 27.2, "age_years": 58}
GRIDS = dict.fromkeys((*LENSES, *map(str, range(15))), {i/2 for i in range(-20, 81)})


def fake(eye):
    x = eye[AL]
    f = {30.5: 0, 31: 4, 33: -5}.get(x, 21 if x < 23.15 else 20.5 if x < 23.26 else 18.5)
    b = 12 if x > 26 else 20.5
    rows = []
    for lens in GRIDS:
        value = f if lens == "IOL0020" else b
        if lens == "IOL0054":
            value = 18 if x > 26 else 21
        rows.append(dict(lens_id=lens, baseline_power_d=b, power_d=value))
    return dict(model_version=VERSION, recommendations=rows[::-1])


def fake_diagnostic(model, eye, result, details=False):
    name = "A" if eye["age_years"] == 75 else "B"
    routes = {}
    for lens, source in zip(LENSES, EXPECTED_SOURCES[name]):
        b, _, f = powers(result, lens)
        gate = eye[AL] == 31
        stages = (b, -1 if gate else f) + (f,) * 6
        routes[lens] = Route(b, b, False, 5, False, False, 0.9, "HIGH",
                             (18.6, 18.5, 18), (11.5,) * 4, ((source, f),), stages, gate)
    return routes, []


class FakePackage:
    eyes = {"A": A, "B": B}
    expected = {"A": fake(A), "B": fake(B)}
    grids = GRIDS

    def connect(self):
        return IOLAdapter(Mock(predict=fake), GRIDS)


def warning_predict(eye):
    warnings.warn("invalid value encountered in divide", RuntimeWarning)
    return fake(eye)


class WarningPackage(FakePackage):
    def connect(self):
        return IOLAdapter(Mock(predict=warning_predict), GRIDS)


class ParallelTests(unittest.TestCase):
    def test_bad_probe_does_not_cancel_ice(self):
        def sometimes_bad(eye):
            if eye[AL] == 22.73:
                raise ValueError("invalid probe")
            return fake(eye)

        core = IOLAdapter(Mock(predict=sometimes_bad), GRIDS)
        with patch("xai_app.single.trace", side_effect=fake_diagnostic), \
                ParallelBatch(core, "processes", 2, FakePackage) as batch:
            answer = EyeCalculation(core, A).explain("IOL0020", batch=batch)
        self.assertIn("invalid probe", answer.ice.rejected[22.73])
        self.assertEqual(answer.ice.boundaries[1], (23.25, 23.26))
        self.assertEqual(answer.power_d, 20.5)

    def test_default_cli_with_workers_and_logs(self):
        def pool(core, workers, log, metrics):
            self.assertEqual(workers, 4)
            return ParallelBatch(core, "processes", workers, WarningPackage, log=log, metrics=metrics)

        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "report.md"
            baseline = FakePackage().connect()
            with redirect_stdout(StringIO()):
                self.assertTrue(Study(FakePackage(), baseline, path, fake_diagnostic).run())
            with patch.object(Package, "read", return_value=WarningPackage()), \
                    patch("examples.xai.reserve_report", return_value=path), \
                    patch("examples.xai.Study", partial(Study, diagnostic=fake_diagnostic)), \
                    patch("examples.xai.calculation_pool", side_effect=pool), \
                    patch("xai_app.parallel.limit_cpus", return_value=[0, 2, 4, 6]), \
                    redirect_stdout(StringIO()), redirect_stderr(StringIO()):
                self.assertEqual(experiment(["--logs", "--profile"]), 0)
            text = path.read_text(encoding="utf-8")
            for expected in (f"Вызовов predict {baseline.calls}", f"Всего predict — {baseline.calls}",
                             f"RuntimeWarning — {baseline.calls}",
                             "Пакет predict", "Сумма пиков ОЗУ"):
                self.assertIn(expected, text)

    def test_single_matches_serial(self):
        with patch("xai_app.single.trace", side_effect=fake_diagnostic):
            core = FakePackage().connect()
            case = EyeCalculation(core, A)
            with calculation_pool(core, 1) as serial:
                self.assertIsNone(serial)
                expected = case.explain("IOL0020", comparison=B, batch=serial)
            parallel = FakePackage().connect()
            with Profiler() as metrics, ParallelBatch(parallel, "processes", 4, FakePackage,
                                                       metrics=metrics) as batch:
                other = EyeCalculation(parallel, A, metrics=metrics)
                actual = other.explain("IOL0020", comparison=B, batch=batch)
                self.assertEqual(other._cache, case._cache)
                self.assertEqual(parallel.calls, core.calls)
                self.assertEqual(metrics.hits["Чувствительность ICE", "predict"], 1)
                self.assertFalse(metrics.prefetched)
                self.assertFalse(actual.errors)
                self.assertEqual(actual, expected)
                calls = parallel.calls
                other.explain("IOL0054", comparison=B, batch=batch)
                self.assertEqual(parallel.calls, calls)

    def test_limit(self):
        for mode in ("threads", "processes"):
            for n in (0, 1, 5):
                with self.assertRaises(ValueError):
                    ParallelBatch(None, mode, n)

    def test_isolated_variants(self):
        rows = []
        for mode, n in CONFIGS:
            if n > min(os.cpu_count() or 1, len(rows[0][1]["cpus"]) if rows else 4):
                continue
            result = isolated(mode, n, load=FakePackage, diagnostic=fake_diagnostic)
            self.assertNotIn("error", result, (mode, n, result))
            self.assertLessEqual(len(result["cpus"]), 4)
            rows.append(((mode, n), result))
            self.assertEqual(result["checks"], rows[0][1]["checks"])
            self.assertEqual(result["cpus"], rows[0][1]["cpus"])
        self.assertIn("Минимальное время", benchmark_report(rows, True))
        bad = dict(rows[0][1], wall=0.001, checks={**rows[0][1]["checks"], "силы": "wrong"})
        text = benchmark_report([rows[0], (("threads", 2), bad)], True)
        self.assertIn("Расхождение — силы", text)
        self.assertIn("**Последовательно", text)


class DiagnosticTests(unittest.TestCase):
    def test_grouping_and_privacy(self):
        log = Diagnostics()
        original = warnings.showwarning
        with capture(log):
            for stage in ("ICE", "Трассировка"):
                log.stage = stage
                log.call = "predict 3"
                for _ in range(2):
                    warnings.warn("invalid value encountered in divide", RuntimeWarning)
            warnings.warn_explicit("patient42 AL=23.227 model_data", UserWarning,
                                   "C:/users/patient42/secret.py", 42)
        self.assertIs(warnings.showwarning, original)
        text = "\n".join(log.lines())
        self.assertEqual(log.counts.total(), 5)
        self.assertEqual(len(log.counts), 3)
        self.assertIn("- RuntimeWarning — 4", text)
        self.assertEqual(text.count("Недопустимая операция (divide) | 2 | predict 3"), 2)
        self.assertIn("Новое предупреждение", text)
        for token in ("patient42", "23.227", "model_data", "users", "secret"):
            self.assertNotIn(token, text)

    def test_default_preserves_new_warnings(self):
        with warnings.catch_warnings(record=True) as caught, capture(None):
            warnings.warn("Skipping features without any observed values: []")
            warnings.warn("unexpected")
            warnings.warn("invalid value encountered in divide", RuntimeWarning)
        self.assertEqual([w.category for w in caught], [UserWarning, RuntimeWarning])

    def test_names_and_collisions(self):
        with tempfile.TemporaryDirectory() as d, patch("examples.xai.datetime") as clock:
            clock.now.return_value = datetime(2026, 12, 14, 15, 26)
            first = reserve_report(False, Path(d))
            first.write_text("original", encoding="utf-8")
            self.assertEqual(first.name, "xai_1526_14_12_2026.md")
            self.assertEqual(reserve_report(False, Path(d)).stem, first.stem + "_2")
            self.assertEqual(reserve_report(True, Path(d)).stem, first.stem + "_logs")
            self.assertEqual(reserve_report(True, Path(d)).stem, first.stem + "_logs_2")
            self.assertEqual(first.read_text(encoding="utf-8"), "original")

    def test_loading_failure(self):
        def fail():
            warnings.warn("patient42")
            raise RuntimeError("private data")

        with tempfile.TemporaryDirectory() as d, patch.object(Package, "read", side_effect=fail):
            for args in ([], ["--logs"]):
                path = Path(d) / "report.md"
                err = StringIO()
                with patch("examples.xai.reserve_report", return_value=path), \
                        redirect_stdout(StringIO()), redirect_stderr(err):
                    self.assertEqual(experiment(args), 2)
                self.assertIn("private data", err.getvalue())
                text = path.read_text(encoding="utf-8")
                self.assertNotIn("private data", text)
                self.assertNotIn("patient42", text)
                self.assertEqual("## Диагностика" in text, bool(args))
                if args:
                    self.assertIn("Загрузка · RuntimeError", text)
                    self.assertIn("Предупреждений — 1", text)

    def test_interruption_saves_partial_report(self):
        def interrupt(eye):
            warnings.warn("divide by zero encountered in divide", RuntimeWarning)
            raise KeyboardInterrupt

        with tempfile.TemporaryDirectory() as d, patch.object(Package, "read") as read:
            path = Path(d) / "report.md"
            read.return_value.eyes = {"A": A, "B": B}
            read.return_value.connect.return_value = IOLAdapter(Mock(predict=interrupt), GRIDS)
            with patch("examples.xai.reserve_report", return_value=path), \
                    redirect_stdout(StringIO()), redirect_stderr(StringIO()):
                self.assertEqual(experiment(["--logs"]), 2)
            text = path.read_text(encoding="utf-8")
            for part in ("Отчёт неполный", "Проверка эталонов", "KeyboardInterrupt",
                         "Деление на ноль", "predict 1"):
                self.assertIn(part, text)
            self.assertEqual(text.count("## Диагностика"), 1)


class ProfilingTests(unittest.TestCase):
    def test_shared_objects_and_cycles(self):
        data = {"answer": [1, 2, 3]}
        data["self"] = data
        self.assertGreater(cache_bytes(data), 0)
        self.assertEqual(cache_bytes(data, data), cache_bytes(data))

    def test_full_cli_and_failure_cleanup(self):
        with tempfile.TemporaryDirectory() as d, patch.object(Package, "read") as read:
            path = Path(d) / "report.md"
            read.side_effect = ValueError("private")
            metrics = Profiler()
            with patch("examples.xai.reserve_report", return_value=path), \
                    patch("examples.xai.Profiler", return_value=metrics), \
                    redirect_stdout(StringIO()), redirect_stderr(StringIO()):
                self.assertEqual(experiment(["--profile", "--logs"]), 2)
            self.assertFalse(metrics.sampler.is_alive())
            text = path.read_text(encoding="utf-8")
            for label in ("Диагностика", "Профиль производительности", "Чтение и проверка пакета"):
                self.assertIn(label, text)
            self.assertNotIn("private", text)

    def test_profiled_cli(self):
        with tempfile.TemporaryDirectory() as d, patch.object(Package, "read") as read:
            path = Path(d) / "report.md"
            package = read.return_value
            package.eyes = {"A": A, "B": B}
            package.expected = {"A": fake(A), "B": fake(B)}
            package.connect.return_value = IOLAdapter(Mock(predict=fake), GRIDS)
            # Искусственно остановить эксперимент на сверке первого ответа.
            package.expected["A"]["model_version"] = "unexpected"
            with patch("examples.xai.reserve_report", return_value=path), \
                    redirect_stdout(StringIO()), redirect_stderr(StringIO()):
                self.assertEqual(experiment(["--profile"]), 1)
            text = path.read_text(encoding="utf-8")
            self.assertEqual(text.count("## Профиль производительности"), 1)
            self.assertIn("Проверка эталонов | predict | 1 |", text)
            self.assertNotIn("## Диагностика", text)


class SingleTests(unittest.TestCase):
    def setUp(self):
        def predict(eye):
            raw = fake(eye)
            if self.core.calls % 2:
                raw["recommendations"].reverse()
            return raw

        self.core = IOLAdapter(Mock(predict=predict), GRIDS)
        self.routes = {lens: Mock(spec=Route) for lens in GRIDS}
        diagnostic = patch("xai_app.single.trace", return_value=(self.routes, []))
        self.trace = diagnostic.start()
        self.addCleanup(diagnostic.stop)

    def test_select_twice_on_another_eye(self):
        eye = {**A, AL: 23.275}
        case = EyeCalculation(self.core, eye)
        eye[AL] = 31
        x = case.explain("IOL0020", ice=False)
        y = case.explain("IOL0054", ice=False)
        self.assertEqual(self.core.calls, 1)
        self.trace.assert_called_once_with(self.core.model, {**A, AL: 23.275}, case.result)
        self.assertIs(self.trace.call_args.args[2], case.result)
        self.assertEqual((x.baseline_power_d, x.power_d), (20.5, 18.5))
        self.assertEqual((y.baseline_power_d, y.power_d), (20.5, 21))
        for answer in (x, y):
            self.assertIs(answer.route, self.routes[answer.lens_id])
            self.assertIsNone(answer.comparison)
            self.assertIn("без примера сравнения", " ".join(answer.limitations))
            self.assertFalse(answer.errors)

    def test_profile_reuse_and_repeats(self):
        with Profiler() as metrics:
            case = EyeCalculation(self.core, A, metrics=metrics)
            case.explain("IOL0020")
            calls = self.core.calls
            case.explain("IOL0054")
        self.assertEqual(calls, self.core.calls)
        self.assertEqual(metrics.hits["Трассировка", "trace"], 1)
        self.assertEqual(metrics.operations["Чувствительность ICE", "Повтор ICE"].count, 4)
        self.assertEqual(metrics.operations["Чувствительность ICE", "predict"].count, calls - 5)
        self.assertFalse(metrics.sampler.is_alive())

    def test_profile_only_contains_statistics(self):
        self.trace.side_effect = ValueError("secret")
        with tempfile.TemporaryDirectory() as d, patch.object(Package, "read") as read:
            path = Path(d) / "stats.md"
            package = read.return_value
            package.eyes, package.grids = {"A": A}, GRIDS
            package.connect.return_value = self.core
            with patch("examples.explain.reserve_report", return_value=path), \
                    redirect_stdout(StringIO()), redirect_stderr(StringIO()):
                self.assertEqual(main(["A", "IOL0020", "--profile", "--logs", "--workers", "1"]), 1)
            text = path.read_text(encoding="utf-8")
            for label in ("Диагностика", "Профиль производительности", "Формирование отчёта",
                          "Повтор ICE | 4", "Загрузка модели"):
                self.assertIn(label, text)
            for token in ("secret", "IOL0020", "axial_length_mm"):
                self.assertNotIn(token, text)

    def test_exact_origin_and_reordered_results(self):
        eye = {**A, AL: 23.255}
        case = EyeCalculation(self.core, eye)
        x = case.explain("IOL0020")
        self.assertFalse(x.errors)
        self.assertEqual(x.ice.points[23.255], (20.5, 0, 20.5))
        self.assertEqual(x.ice.boundaries[1], (23.255, 23.265))
        self.assertEqual(x.ice.points[23.265], (20.5, -2, 18.5))
        calls = self.core.calls
        y = case.explain("IOL0054")
        self.assertEqual(self.core.calls, calls)
        self.assertEqual(y.ice.boundaries, {-1: None, 1: None})
        self.assertEqual(set(y.ice.points.values()), {(20.5, 0.5, 21)})

    def test_reference_to_eye(self):
        case = EyeCalculation(self.core, B)
        x = case.explain("IOL0054", comparison=A, ice=False)
        self.assertFalse(x.errors)
        self.assertEqual(x.comparison.difference, (-8.5, 5.5, -3))
        self.assertEqual(x.comparison.contributions["Осевая длина"], (-8.5, 5.5, -3))
        self.assertEqual(self.core.calls, 4)  # Различаются только две группы.
        self.assertIsNone(case.explain("IOL0054", ice=False).comparison)

    def test_invalid_eye_or_lens(self):
        for eye in ({}, {**A, AL: -2}, {**A, "lens_id": "IOL0054"}):
            with self.assertRaises(ValueError):
                EyeCalculation(self.core, eye)
        self.assertEqual(self.core.calls, 0)
        case = EyeCalculation(self.core, A)
        with self.assertRaisesRegex(ValueError, "Неизвестная ИОЛ"):
            case.explain("missing")
        self.trace.assert_not_called()

    def test_independent_failures(self):
        self.trace.side_effect = RuntimeError("trace failed")
        case = EyeCalculation(self.core, A)
        x = case.explain("IOL0054", comparison={})
        self.assertIsNone(x.route)
        self.assertIn("trace failed", x.errors["Трассировка"])
        self.assertIn("20 полей", x.errors["Значения Шепли"])
        self.assertTrue(x.ice.points)
        self.assertEqual(x.power_d, 21)
        with patch("xai_app.single.profile", side_effect=ValueError("repeat failed")):
            y = case.explain("IOL0020", comparison=B)
        self.assertIn("repeat failed", y.errors["ICE"])
        self.assertIsNone(y.ice)
        self.assertIsNotNone(y.comparison)
        self.assertEqual(y.power_d, 20.5)

    def test_json_cli_partial_result(self):
        self.trace.side_effect = RuntimeError("unavailable")
        out = StringIO()
        with tempfile.TemporaryDirectory() as d, patch.object(Package, "read") as read:
            path = Path(d) / "eye.json"
            path.write_text(json.dumps({**A, AL: 23.275}), encoding="utf-8")
            package = read.return_value
            package.eyes, package.grids = {"A": A, "B": B}, GRIDS
            package.connect.return_value = self.core
            with redirect_stdout(out), redirect_stderr(StringIO()):
                self.assertEqual(main([str(path), "IOL0020", "--compare", "A", "--workers", "1"]), 1)
                self.assertEqual(main(["A", "bad"]), 2)
            package.connect.assert_called_once()
        for text in ("IOL0020", "итог 18.5", "unavailable", "ICE", "Значения Шепли"):
            self.assertIn(text, out.getvalue())

    def test_single_diagnostics_optional(self):
        self.trace.side_effect = RuntimeError("trace failed")
        with patch.object(Package, "read") as read:
            package = read.return_value
            package.eyes, package.grids = {"A": A}, GRIDS
            package.connect.return_value = self.core
            for args in ([], ["--logs"]):
                err = StringIO()
                with redirect_stdout(StringIO()), redirect_stderr(err):
                    self.assertEqual(main(["A", "IOL0054", "--no-ice", *args]), 1)
                self.assertEqual("Трассировка · RuntimeError" in err.getvalue(), bool(args))


class Tests(unittest.TestCase):
    def setUp(self):
        self.core = IOLAdapter(Mock(predict=fake), GRIDS)

    def test_batch_and_selection(self):
        x, y = self.core.predict_batch([A, B])
        self.assertEqual(powers(x, "IOL0054"), (20.5, 0.5, 21))
        self.assertEqual(y.outputs["IOL0054.power_d"], 18)
        with self.assertRaises(ValueError):
            powers(y, "missing")

    def test_invalid_input(self):
        for change in ({"posterior_k1_d": -3}, {"age_years": True}, {AL: float("nan")},
                       {"eye_side": "R"}, {"lens_id": "IOL0054"}):
            with self.assertRaises(ValueError):
                self.core.predict({**A, **change})
        self.assertEqual(self.core.calls, 0)

    def test_invalid_output(self):
        raw = fake(A)
        core = IOLAdapter(Mock(predict=Mock(return_value=raw)), GRIDS)
        rows = raw["recommendations"]
        rows[0]["power_d"] = 0.1
        with self.assertRaises(ValueError):
            core.predict(A)
        rows[0] = rows[1]
        with self.assertRaises(ValueError):
            core.predict(A)
        rows.pop()
        with self.assertRaises(ValueError):
            core.predict(A)

    def test_bad_file(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "unknown.pkl"
            path.write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                Package.read(path)

    def test_ice(self):
        again = Mock(side_effect=self.core.predict)
        result = profile(A, LENSES[:2], self.core.predict, again)
        self.assertEqual(result.boundaries["IOL0020", -1], (2315, 2314))
        self.assertEqual(result.boundaries["IOL0020", 1], (2325, 2326))
        self.assertIsNone(result.boundaries["IOL0054", 1])
        self.assertEqual(again.call_count, 4)
        again = Mock(return_value=self.core.predict(B))
        with self.assertRaisesRegex(ValueError, "Повторный"):
            profile(A, LENSES[:1], self.core.predict, again)

    def test_shapley(self):
        results = combinations(A, B, self.core.predict)
        self.assertEqual(len(results), 16)
        phi, delta, err = shapley(results, "IOL0054")
        self.assertEqual(phi, [(-8.5, 5.5, -3)] + [(0, 0, 0)] * 3)
        self.assertEqual(delta, phi[0])
        self.assertEqual(err, 0)
        results.pop(2)
        with self.assertRaises(ValueError):
            shapley(results, "IOL0054")

    def test_interaction(self):
        results = combinations(A, B, self.core.predict)
        for mask, result in results.items():
            result.outputs["by_id"]["IOL0054"]["power_d"] = 2 if mask & 3 == 3 else 0
        phi, _, _ = shapley(results, "IOL0054")
        self.assertEqual([x[-1] for x in phi], [1, 1, 0, 0])

    def test_priority(self):
        row = dict.fromkeys(("native_k_minimax_power_d", "hoffer_dual_k_tk_power_d",
                             "absolute_minimax_power_d", "robust_lower_power_d"), 11.5)
        row.update({s + "_power_d": 18 for s in STAGES})
        row.update(R482_power_d=12, policy_votes=5, r507_final_flag=False, r616=True, r609=True,
                   r667_side_prob_high_operational=0.9, r665_side_operational="HIGH",
                   r665_globalq_lgbm_continuous_d=18.6, r665_globalq_lgbm_nearest_d=18.5,
                   r665_globalq_lgbm_one_step_lower_d=18, r667_ridge_candidate_d_operational=15,
                   strong_low_support=False, boundary_override=False, r433_continuous_d=12.1,
                   r433_power_d=12, base31=False, combined_power_source="high_side_disagreement")
        route = read_route(row, False)
        self.assertEqual(route.changes, ["R668"])
        self.assertEqual(len(route.choices), 3)
        with self.assertRaises(ValueError):
            read_route({**row, "combined_power_source": "baseline"}, False)
        for field in ("R681_power_d", "r667_side_prob_high_operational",
                      "r665_globalq_lgbm_continuous_d", "r665_globalq_lgbm_one_step_lower_d"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                read_route({**row, field: float("nan")}, False)
        optional = "r667_ridge_candidate_d_operational"
        self.assertEqual(read_route({**row, optional: float("nan")}, False).choices, route.choices)
        with self.assertRaises(ValueError):
            read_route({**row, optional: float("inf")}, False)

    def test_complete_report(self):
        diagnostic = fake_diagnostic
        package = Package(b"", {"A": A, "B": B}, {"A": fake(A), "B": fake(B)}, GRIDS)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "result.md"
            study = Study(package, self.core, path, diagnostic)
            self.assertTrue(study.run(), study.errors)
            report = path.read_text(encoding="utf-8")
            self.assertNotIn("## Диагностика", report)
            with Profiler() as metrics:
                logged = Study(package, IOLAdapter(Mock(predict=fake), GRIDS), path, diagnostic,
                               log=Diagnostics(), metrics=metrics)
                self.assertTrue(logged.run(), logged.errors)
            self.assertEqual(self.core.calls, logged.core.calls)
            self.assertEqual(sum(t.count for (_, label), t in metrics.operations.items()
                                 if label in ("predict", "Повтор ICE")), self.core.calls)
            self.assertEqual(metrics.caches[-1][1], len(study.cache))
            self.assertEqual(study.cache, logged.cache)
            self.assertEqual(study.traces, logged.traces)
            self.assertEqual(path.read_text(encoding="utf-8").count("## Диагностика"), 1)
            for token in ("high_side_disagreement", "Замена R681", "Максимальный скачок",
                          "обе точки повторно проверены", "ошибок 0"):
                self.assertIn(token, report)

    def test_trace_failure_isolated(self):
        package = Package(b"", {"A": A, "B": B}, {"A": fake(A), "B": fake(B)}, GRIDS)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "result.md"
            study = Study(package, self.core, path, Mock(side_effect=RuntimeError("missing")),
                          log=Diagnostics())
            self.assertFalse(study.run())
            text = path.read_text(encoding="utf-8")
            self.assertIn("Трассировка недостоверна", text)
            self.assertIn("23.26", text)
            self.assertIn("Разница B − A", text)
            self.assertTrue(all("missing" in e for e in study.errors))
            self.assertNotIn("missing", text)
            self.assertIn("Маршруты A и B · RuntimeError", text)
