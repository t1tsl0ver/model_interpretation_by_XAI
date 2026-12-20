"""Сквозная проверка формы, таблицы и отчёта Qt на A и B с настоящим ядром."""

import unittest
from time import monotonic, sleep

from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QEnterEvent

from xai_app.desktop import Window, application
from xai_app.iol import AL, Package
from xai_app.lens_report import number
from xai_app.parallel import configure


class DesktopCheck(unittest.TestCase):
    def setUp(self):
        self.package = Package.read()
        self.app = application()
        self.window = Window(self.package, configure(4))
        self.window.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
        self.window.show()
        self.addCleanup(self.window.close)
        self.app.processEvents()

    def wait(self):
        start = monotonic()
        while self.window.future is not None:
            self.app.processEvents()
            self.assertLess(monotonic() - start, 600, self.window.status.text())
            sleep(0.04)
        self.app.processEvents()
        return monotonic() - start

    def assert_toggle_at_window_edge(self):
        self.app.processEvents()
        w = self.window
        toggle = w.diagram.toggle
        bottom = toggle.mapTo(w, toggle.rect().bottomLeft())
        self.assertEqual(bottom.y(), w.rect().bottom())
        self.assertLessEqual(abs(2 * bottom.x() + toggle.width() - w.width()), 2)

    def test_eye_controls(self):
        w = self.window
        self.assertTrue(w.status.isHidden())
        self.assert_toggle_at_window_edge()
        w.fill("A")
        diagram = w.diagram
        values = diagram.values()
        self.assertEqual(len(values), 20)
        self.assertEqual(diagram.toggle.text(), "")
        self.assertIn("20 / 20", diagram.toggle.toolTip())
        w.fade.setCurrentTime(w.fade.duration())
        self.assertEqual(w.opacity.opacity(), 1.)
        self.assertTrue(diagram.sheet.isHidden())
        self.assert_toggle_at_window_edge()
        diagram.toggle.click()
        diagram.animation.setCurrentTime(diagram.animation.duration())
        self.assertTrue(diagram.sheet.isVisible())
        self.assertEqual(diagram.toggle.y(), diagram.sheet.y())
        grid = diagram.menu.layout()
        self.assertEqual(grid.itemAtPosition(0, 0).widget().text(), "Основные измерения")
        self.assertEqual(grid.itemAtPosition(4, 0).widget().text(), "Дополнительные данные")
        for row, titles in (
            (1, ("Осевая длина", "Глубина передней камеры", "Толщина хрусталика")),
            (2, ("Диаметр роговицы (WTW)", "Толщина роговицы в центре", "Кератометрия")),
            (5, ("Возраст", "Пол", "Глаз")),
        ):
            for col, title in enumerate(titles):
                self.assertTrue(grid.itemAtPosition(row, col).widget().text().endswith(title))
        for i, (choice, _, keys) in diagram.choices.items():
            self.assertTrue(diagram.menu.isVisible())
            self.assertFalse(any(edit.isVisible() for edit in diagram.edits.values()))
            choice.click()
            self.assertEqual({k for k, edit in diagram.edits.items() if edit.isVisible()}, set(keys))
            self.assertEqual(diagram.view.selected, i if i < 6 else None)
            diagram.back.click()
        diagram.reveal(AL)
        w.fields[AL].clear()
        w.fade.setCurrentTime(w.fade.duration())
        self.assertTrue(w.calculate_button.isHidden())
        self.assertFalse(w.calculate_button.isEnabled())
        self.assertEqual(w.status.text(), "")
        w.fields[AL].setText(values[AL])
        w.fade.setCurrentTime(w.fade.duration())
        self.assertTrue(w.calculate_button.isVisible())
        diagram.back.click()
        diagram.toggle.click()
        diagram.animation.setCurrentTime(diagram.animation.duration())
        self.assertTrue(diagram.sheet.isHidden())
        diagram.view.manipulated.emit()
        w.slide.setCurrentTime(w.slide.duration())
        self.assertTrue(w.report_button.isVisible())
        self.assertEqual(w.rail_clip.width(), 0)
        self.assert_toggle_at_window_edge()
        self.app.sendEvent(w.edge, QEnterEvent(QPointF(), QPointF(), QPointF()))
        w.slide.setCurrentTime(w.slide.duration())
        self.assertTrue(w.rail_open)
        self.assert_toggle_at_window_edge()
        diagram.view.manipulated.emit()
        w.report_button.click()
        self.assertIs(w.pages.currentWidget(), w.results)
        self.assertTrue(w.rail_open)
        w.nav.button(0).click()
        self.assertEqual(values, diagram.values())
        w.fields[AL].setText("0")
        w.calculate_button.click()
        self.assertTrue(w.fields[AL].isVisible())
        self.assertIn("Осевая длина", w.status.text())

    def test_examples(self):
        w = self.window
        self.assertEqual(len(w.fields), 20)
        self.assertTrue(w.calculate_button.isHidden())
        self.assertFalse(w.calculate_button.isEnabled())
        lens = "IOL0054"
        for name in ("A", "B"):
            with self.subTest(case=name):
                w.nav.button(0).click()
                self.assertIs(w.pages.currentWidget(), w.form)
                w.examples[name].click()
                w.calculate_button.click()
                seconds = self.wait()
                rows = self.package.expected[name]["recommendations"]
                self.assertIs(w.pages.currentWidget(), w.results, w.status.text())
                self.assertIs(w.results.currentWidget(), w.choices)
                self.assertEqual(w.table.rowCount(), 18)
                self.assertFalse(w.table.selectedItems())
                self.assertFalse(w.explain_button.isEnabled())
                for i, row in enumerate(rows):
                    self.assertEqual([w.table.item(i, j).text() for j in range(4)],
                                     [row["lens_name"], row["lens_id"], number(row["baseline_power_d"]),
                                      number(row["power_d"])])
                w.table.selectRow(next(i for i, r in enumerate(rows) if r["lens_id"] == lens))
                w.explain_button.click()
                duration = self.wait()
                self.assertIsNotNone(w.report, w.status.text())
                print(f"{name} · расчёт {seconds:.1f} с, объяснение {duration:.1f} с",
                      w.report.title, w.report.reason, w.report.sensitivity, sep="\n", flush=True)
                self.assertIs(w.results.currentWidget(), w.result)
                self.assertEqual(w.status.text(), "Отчёт готов.")
                self.assertIn(lens, w.lens_name.text())
                self.assertEqual(w.power.text(), "21 дптр" if name == "A" else "18 дптр")
                self.assertIn("Обе точки проверены повторно", w.report.sensitivity)
                self.assertEqual(len(w.sections), 5)
                self.assertTrue(all(s.body.isHidden() for s in w.sections))
                reason, _, _, details, points = w.sections
                reason.header.click()
                details.header.click()
                self.assertIn("R714", details.body.text())
                self.assertTrue(reason.body.isVisible() and details.body.isVisible())
                self.assertTrue(points.body.isHidden())
                details.header.click()
                self.assertTrue(reason.body.isVisible() and details.body.isHidden())
                w.nav.button(0).click()
                w.nav.button(1).click()
                self.assertTrue(reason.body.isVisible())
                w.back.click()
                self.assertIs(w.results.currentWidget(), w.choices)
                self.assertIsNone(w.report)
                self.assertFalse(w.sections)
                w.nav.button(0).click()
                w.fields[AL].setText("0")
                self.assertEqual(w.table.rowCount(), 0)
                self.assertIs(w.results.currentWidget(), w.empty)
                w.calculate_button.click()
                self.assertIn("Осевая длина", w.status.text())
                self.assertIsNone(w.future)


if __name__ == "__main__":
    unittest.main()
