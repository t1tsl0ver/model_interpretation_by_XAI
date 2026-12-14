"""Проверки без десериализации ядра и без вызовов настоящего predict."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from xai_app.experiments import combinations, profile, shapley
from xai_app.iol import AL, FIELDS, VERSION, IOLAdapter, Package, powers
from xai_app.report import EXPECTED_SOURCES, LENSES, Study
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

    def test_complete_report(self):
        def diagnostic(model, eye, result, details=False):
            name = "A" if eye["age_years"] == 75 else "B"
            routes = {}
            for lens, source in zip(LENSES, EXPECTED_SOURCES[name]):
                b, _, f = powers(result, lens)
                gate = eye[AL] == 31
                stages = (b, -1 if gate else f) + (f,) * 6
                routes[lens] = Route(b, b, False, 5, False, False, 0.9, "HIGH",
                                     (18.6, 18.5, 18), (11.5,) * 4, ((source, f),),
                                     stages, gate)
            return routes, []

        package = Package(b"", {"A": A, "B": B}, {"A": fake(A), "B": fake(B)}, GRIDS)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "result.md"
            study = Study(package, self.core, path, diagnostic)
            self.assertTrue(study.run(), study.errors)
            report = path.read_text(encoding="utf-8")
            for token in ("high_side_disagreement", "Замена R681", "Максимальный скачок",
                          "обе точки повторно проверены", "ошибок 0"):
                self.assertIn(token, report)

    def test_trace_failure_isolated(self):
        package = Package(b"", {"A": A, "B": B}, {"A": fake(A), "B": fake(B)}, GRIDS)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "result.md"
            study = Study(package, self.core, path, Mock(side_effect=RuntimeError("missing")))
            self.assertFalse(study.run())
            text = path.read_text(encoding="utf-8")
            self.assertIn("Трассировка недостоверна", text)
            self.assertIn("23.26", text)
            self.assertIn("Разница B − A", text)
            self.assertTrue(all("missing" in e for e in study.errors))
