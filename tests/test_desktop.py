"""Проверки переходов и ошибок Qt без загрузки модели."""

import os
import unittest
from time import monotonic
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from xai_app.desktop import Window
from xai_app.desktop_help import InfoButton, info_link
from xai_app.iol import AL, FIELDS, IOLAdapter, VERSION
from xai_app.single import LensExplanation, Sensitivity


EYE = {**dict.fromkeys(FIELDS, 1.0), "age_years": 60, "sex": "male",
       "eye_side": "right", AL: 23.5, "posterior_k1_d": -5.7, "posterior_k2_d": -6.0}


class DesktopTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        rows = [dict(lens_id=f"IOL{i:04}", lens_name=f"Model {i}", power_d=21.0,
                     baseline_power_d=20.5, minimum_legal_power_d=10, maximum_legal_power_d=30,
                     dataset_count=10, evidence_level="medium") for i in range(18)]
        model = Mock()
        model.predict.return_value = dict(model_version=VERSION, recommendations=rows[::-1])
        self.package = Mock(eyes={"A": EYE, "B": {**EYE, AL: 26.4}})
        self.package.connect.return_value = IOLAdapter(model, {r["lens_id"]: {20.5, 21} for r in rows})
        self.w = Window(load=lambda: self.package)
        self.w.show()
        self.addCleanup(self.w.close)
        self.form, self.report = self.w.form, self.w.results
        self.app.processEvents()

    def wait(self):
        end = monotonic() + 5
        while self.w.job:
            self.assertLess(monotonic(), end)
            self.w.job.wait(10)
            self.app.processEvents()

    def calculate(self):
        self.form.examples["A"].click()
        self.w.run_button.click()
        self.wait()
        self.assertEqual(self.report.table.rowCount(), 18)
        self.assertIsNone(self.report.lens)
        self.report.table.selectRow(1)
        self.assertEqual(self.report.lens, "IOL0001")
        self.assertIn("21,0", self.report.power.text())

    def test_validation(self):
        self.w.run_button.click()
        self.assertIn("Глаз", self.w.status.text())
        self.form.examples["A"].click()
        self.assertEqual(self.form.read(), EYE)
        self.form.fields[AL].setText("23.5")
        self.assertEqual(self.form.read(), EYE)
        for field, invalid in ((AL, "nan"), (AL, "0"), ("age_years", "1.5"),
                               ("anterior_k1_d", "2"), ("posterior_k2_d", "-5"),
                               ("total_k1_axis_deg", "181")):
            with self.subTest(field=field):
                self.form.fill(EYE)
                self.form.fields[field].setText(invalid)
                self.w.run_button.click()
                self.assertIsNone(self.w.job)
        self.package.connect.assert_not_called()

    def test_edit_and_return(self):
        self.calculate()
        self.w.back.click()
        self.assertEqual(self.form.read(), EYE)
        self.w.run_button.click()
        self.assertEqual(self.report.lens, "IOL0001")
        self.w.back.click()
        self.form.fields[AL].setText("23,8")
        self.assertFalse(self.report.rows)
        self.assertIsNone(self.report.lens)
        self.w.run_button.click()
        self.wait()
        self.package.connect.assert_called_once()
        self.assertIn("23,8", self.report.context.text())

    def test_volume_help_keeps_selection_and_fades(self):
        self.calculate()
        self.assertFalse(self.form.findChildren(InfoButton))
        popup = self.report.help_popup
        table = self.report.table
        self.assertEqual(table.columnCount(), 3)
        self.assertFalse(table.findChildren(InfoButton))
        buttons = {b.title: b for b in self.report.findChildren(InfoButton)}
        self.assertNotIn("Итоговая сила ИОЛ", buttons)
        button = buttons["Объём данных"]
        QTest.mouseMove(button)
        self.assertFalse(popup.isVisible())
        QTest.mouseClick(button, Qt.LeftButton)
        self.assertEqual(popup.title.text(), "Объём данных")
        self.assertIn("вероятность успеха", popup.body.text())
        self.assertEqual(self.report.lens, "IOL0001")
        QTest.mouseMove(popup.body)
        QTest.qWait(1100)
        self.assertTrue(popup.isVisible())
        self.assertEqual(popup.opacity.opacity(), 1)
        QTest.mouseMove(self.w, QPoint(10, 10))
        QTest.qWait(350)
        self.assertTrue(0 < popup.opacity.opacity() < 1)
        QTest.mouseMove(button)
        QTest.qWait(100)
        self.assertEqual(popup.opacity.opacity(), 1)
        QTest.mouseMove(self.w, QPoint(10, 10))
        QTest.qWait(1100)
        self.assertFalse(popup.isVisible())

    def test_rule_help_and_navigation(self):
        self.calculate()
        details = self.report.details
        popup = self.report.help_popup
        details.setText(info_link("R616"))
        details.show()
        self.app.processEvents()
        point = QPoint(details.fontMetrics().horizontalAdvance("\u00a0") + 8, details.height() // 2)
        QTest.mouseMove(details, point)
        QTest.mouseClick(details, Qt.LeftButton, pos=point)
        self.assertTrue(popup.isVisible())
        self.assertIn("R616", popup.title.text())
        QTest.mouseMove(popup.body)
        QTest.mouseMove(self.w, QPoint(10, 10))
        QTest.qWait(150)
        QTest.mouseMove(details, point)
        QTest.qWait(100)
        self.assertEqual(popup.opacity.opacity(), 1)
        QTest.keyClick(self.w, Qt.Key_Escape)
        self.assertFalse(popup.isVisible())
        details.linkActivated.emit("R609")
        self.assertIn("R609", popup.title.text())
        self.report.table.selectRow(3)
        self.assertFalse(popup.isVisible())
        self.report.findChild(InfoButton).click()
        self.w.back.click()
        self.assertFalse(popup.isVisible())

    def test_zero_power_and_zero_axis(self):
        self.form.fill(EYE)
        powers = [k for k in FIELDS if k.endswith(("_k1_d", "_k2_d"))]
        for key in FIELDS:
            if key.endswith("_deg"):
                self.form.fields[key].setText("0")
        self.form.read()
        for key in powers:
            self.form.fields[key].setText("0,0")
        self.w.run_button.click()
        self.assertTrue(all(self.form.fields[k].toolTip() for k in powers))
        self.package.connect.assert_not_called()

    def test_dropdown_items_visible(self):
        for name in ("sex", "eye_side"):
            combo = self.form.fields[name]
            combo.showPopup()
            self.app.processEvents()
            view = combo.view()
            for i in range(combo.count()):
                self.assertTrue(view.viewport().rect().contains(view.visualRect(combo.model().index(i, 0))))
            combo.hidePopup()

    def test_locked_calculation_and_per_lens_cache(self):
        self.calculate()
        answer = LensExplanation("IOL0001", 20.5, 21, ice=Sensitivity({}, {-1: None, 1: None}, {}))
        table = self.report.table
        with patch.object(self.w.session.case, "explain", return_value=answer) as explain:
            self.report.explain.click()
            self.assertFalse(table.isEnabled())
            self.assertFalse(self.w.back.isEnabled())
            self.assertFalse(self.report.reference.isEnabled())
            point = table.visualItemRect(table.item(2, 1)).center()
            QTest.mouseClick(table.viewport(), Qt.LeftButton, pos=point)
            self.wait()
            self.assertEqual(self.report.lens, "IOL0001")
            self.assertEqual(explain.call_args.kwargs["comparison"], self.package.eyes["B"])
            self.assertTrue(table.isEnabled())
            self.report.tabs.setCurrentIndex(2)
            self.assertIn("переход не подтверждён", self.report.details.text())
            table.selectRow(2)
            self.assertFalse(self.report.tabs.isVisible())
            table.selectRow(1)
            self.assertTrue(self.report.tabs.isVisible())
            explain.assert_called_once()
            self.w.back.click()
            self.form.fields[AL].setText("23,6")
            self.assertFalse(self.report.answers)

    def test_explanation_failure_unlocks_controls(self):
        self.calculate()
        with patch.object(self.w.session.case, "explain", side_effect=ValueError("Сбой объяснения")):
            self.report.explain.click()
            self.wait()
        self.assertTrue(self.report.table.isEnabled())
        self.assertTrue(self.w.back.isEnabled())
        self.assertTrue(self.report.reference.isEnabled())
        self.assertIn("Сбой объяснения", self.w.status.text())
        self.assertIn("21,0", self.report.power.text())

    def test_reference_switch(self):
        self.form.fill({**EYE, AL: 25.0})
        self.w.run_button.click()
        self.wait()
        self.report.table.selectRow(1)
        self.assertEqual(self.report.reference.count(), 2)
        with patch.object(self.w.session.case, "explain",
                          return_value=LensExplanation("IOL0001", 20.5, 21)) as explain:
            self.report.explain.click()
            self.wait()
            self.assertEqual(explain.call_args.kwargs["comparison"], self.package.eyes["A"])
            self.report.reference.setCurrentIndex(1)
            self.assertFalse(self.report.details.text())
            self.report.explain.click()
            self.wait()
            self.assertEqual(explain.call_args.kwargs["comparison"], self.package.eyes["B"])

    def test_late_explanation_after_selection_and_input_change(self):
        self.calculate()
        answer = LensExplanation("IOL0001", 20.5, 21, limitations=["Старое объяснение"])
        with patch.object(self.w.session.case, "explain", return_value=answer):
            self.report.explain.click()
            self.report.table.selectRow(2)
            self.wait()
            self.assertEqual(self.report.details.text(), "")
            self.report.table.selectRow(1)
            self.report.explain.click()
            self.wait()
            self.assertIn("Старое объяснение", self.report.details.text())
            self.report.table.selectRow(2)
            self.report.explain.click()
            self.form.fill(self.package.eyes["B"])
            self.wait()
            self.assertFalse(self.report.rows)
            self.assertEqual(self.report.details.text(), "")

    def test_partial_report(self):
        self.calculate()
        answer = LensExplanation("IOL0001", 20.5, 21, errors={"ICE": "Ошибка пробы"})
        with patch.object(self.w.session.case, "explain", return_value=answer):
            self.report.explain.click()
            self.wait()
        self.assertIn("Ошибка пробы", self.report.details.text())
        self.assertIn("21,0", self.report.power.text())
        self.report.table.selectRow(2)
        self.assertEqual(self.report.details.text(), "")

    def test_load_error(self):
        self.package.connect.side_effect = ValueError("Нет модели")
        self.form.examples["A"].click()
        self.w.run_button.click()
        self.wait()
        self.assertIn("Нет модели", self.w.status.text())
        self.assertEqual(self.w.pages.currentIndex(), 0)
        self.assertTrue(self.w.run_button.isEnabled())
        self.assertEqual(self.form.read(), EYE)
