"""Проверки формы и отчёта без Tk, загрузки ядра и файлов модели."""

import unittest
from dataclasses import replace

from xai_app.biometry import InputError, form_values, parse_eye
from xai_app.contracts import CoreResult
from xai_app.iol import AL, FIELDS
from xai_app.lens_report import build_report
from xai_app.single import LensExplanation, Sensitivity
from xai_app.trace import Route


class FormTest(unittest.TestCase):
    def setUp(self):
        self.eye = {**dict.fromkeys(FIELDS, 1.0), AL: 23.23, "sex": "male", "eye_side": "left",
                    "age_years": 75, "posterior_k1_d": -5.82, "posterior_k2_d": -5.91}

    def test_roundtrip(self):
        values = form_values(self.eye)
        self.assertEqual(len(values), 20)
        self.assertEqual(values[AL], "23,23")
        self.assertEqual(parse_eye(values), self.eye)
        self.assertEqual(parse_eye({**values, AL: "23.23"}), self.eye)

    def test_field_errors(self):
        for key, raw in [(AL, ""), (AL, "NaN"), (AL, "0"), ("sex", "?"), ("eye_side", "?"),
                         ("age_years", "75.5"), ("anterior_k1_axis_deg", "181"),
                         ("total_k1_d", "2"), ("posterior_k1_d", "-6")]:
            with self.subTest(field=key, raw=raw), self.assertRaises(InputError) as error:
                parse_eye({**form_values(self.eye), key: raw})
            self.assertEqual(error.exception.field, key)


class LensReportTest(unittest.TestCase):
    def setUp(self):
        self.lens = "test"
        row = dict(lens_id=self.lens, lens_name="Example", baseline_power_d=20.5, power_d=21,
                   minimum_legal_power_d=6, maximum_legal_power_d=30,
                   evidence_level="low", dataset_count=4)
        self.result = CoreResult({"by_id": {self.lens: row}, "public": {"model_version": "test-version"}})
        self.route = Route(20.71, 20.5, False, 5, False, False, 0.06, "LOW",
                           (13.9, 14, 13.5), (21,) * 4, (("low_side_disagreement", 21),),
                           (20.5,) + (21,) * 7, False)
        self.ice = Sensitivity({23.23: (20.5, 0.5, 21), 23.30: (20.5, 0.5, 21),
                                23.31: (20.5, 0, 20.5)}, {-1: None, 1: (23.30, 23.31)}, {})
        self.answer = LensExplanation(self.lens, 20.5, 21, self.route, self.ice)

    def report(self, answer):
        return build_report(self.result, self.lens, 23.23, answer)

    def test_two_levels(self):
        report = self.report(self.answer)
        self.assertIn("Example  ·  test  ·  21 дптр", report.title)
        self.assertIn("+0,5", report.summary)
        self.assertIn("от 6 до 30", report.summary)
        self.assertIn("оптический расчёт", report.reason)
        self.assertNotIn("R668", report.reason)
        self.assertIn("R668", report.details)
        self.assertIn("test.power_d", report.details)
        self.assertIn("4", report.evidence)
        self.assertIn("малый", report.evidence)
        self.assertIn("21 → 20,5", report.sensitivity)
        self.assertIn("22,73 до 23,73", report.sensitivity)

    def test_no_transition_and_missing_probes(self):
        data = Sensitivity({23.23: (20.5, 0.5, 21)}, {-1: None, 1: None}, {23.73: "invalid"})
        report = self.report(replace(self.answer, ice=data))
        self.assertEqual(report.sensitivity.count("переход не подтверждён"), 2)
        self.assertIn("Не удалось проверить точки", report.sensitivity)
        self.assertNotIn("проверены повторно", report.sensitivity)

    def test_missing_explanation_preserves_result(self):
        for answer in (None, LensExplanation(self.lens, 20.5, 21, errors={"ICE": "failed"})):
            report = self.report(answer)
            self.assertIn("21 дптр", report.title)
            self.assertIn("недоступно", report.reason)
            self.assertIn("не удалось", report.sensitivity)
        self.assertIn("failed", report.details)
        partial = self.report(replace(self.answer, route=None))
        self.assertIn("недоступно", partial.reason)
        self.assertIn("проверены повторно", partial.sensitivity)

    def test_wrong_target(self):
        for answer in (replace(self.answer, lens_id="other"), replace(self.answer, power_d=18),
                       replace(self.answer, route=replace(self.route, stages=(20.5,) * 8)),
                       replace(self.answer, ice=replace(self.ice, points={}))):
            with self.assertRaises(ValueError):
                self.report(answer)
