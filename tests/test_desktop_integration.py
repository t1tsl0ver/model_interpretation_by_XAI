"""Полный запуск окна на доверенной сборке. Включается флагом IOL_TEST_CORE=1."""

import os
import unittest
from time import monotonic

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from xai_app.desktop import Window
from xai_app.parallel import configure


def wait_for_job(window, timeout=300):
    end = monotonic() + timeout
    while window.job is not None:
        QApplication.processEvents()
        if monotonic() > end:
            raise TimeoutError(window.status.text())
        if window.job:
            window.job.wait(15)
    QApplication.processEvents()


@unittest.skipUnless(os.environ.get("IOL_TEST_CORE") == "1", "требуется доверенная сборка")
class DesktopIntegrationTests(unittest.TestCase):
    def test_examples(self):
        app = QApplication.instance() or QApplication([])
        app.setStyle("Fusion")
        window = Window(configure(4))
        window.resize(1100, 780)
        window.show()
        self.addCleanup(window.close)
        results = window.results
        for name in ("A", "B"):
            window.form.examples[name].click()
            app.processEvents()
            package = window.session.package
            self.assertEqual(window.form.read(), package.eyes[name])
            window.run_button.click()
            wait_for_job(window)
            self.assertEqual(window.pages.currentIndex(), 1, window.status.text())
            expected = {r["lens_id"]: r for r in package.expected[name]["recommendations"]}
            self.assertEqual(results.rows, expected)
            self.assertIsNone(results.lens)
            results.table.selectRow(sorted(expected).index("IOL0054"))
            self.assertEqual(results.lens, "IOL0054")
            results.explain.click()
            wait_for_job(window)
            text = results.details.text()
            self.assertIn("R668", text)
            self.assertNotIn("<img", text.split("<br><br>")[0])
            self.assertIn('href="R616"', text)
            self.assertNotIn("Ошибка", text)
            answer = results.answers[results.request]
            self.assertFalse(answer.errors, answer.errors)
            self.assertEqual(results.request[1], "B" if name == "A" else "A")
            sign = 1 if name == "B" else -1
            self.assertAlmostEqual(answer.comparison.difference[2], -3 * sign)
            for group, value in (("Осевая длина", -4.75), ("Кератометрия", 4.25),
                                 ("Остальные размеры", -2.5), ("Общие сведения", 0)):
                self.assertAlmostEqual(answer.comparison.contributions[group][2], value * sign)
            results.tabs.setCurrentIndex(1)
            self.assertIn("Кератометрия", results.details.text())
            self.assertNotIn("<img", results.details.text().split("<table")[1])
            results.tabs.setCurrentIndex(2)
            self.assertIn("осевой длины", results.details.text())
            self.assertIsNotNone(answer.ice)
            print(name, results.name.text(), results.power.text(), flush=True)
            window.back.click()
