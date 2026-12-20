"""Локальное окно Qt. Запуск из корня проекта через python -m xai_app.desktop."""

import sys
from pathlib import Path
from time import monotonic

from PySide6.QtCore import QDir, QThread, QTimer, Signal
from PySide6.QtGui import QIcon, QPixmap
from PySide6.QtWidgets import (
    QApplication, QFrame, QHBoxLayout, QLabel, QProgressBar, QPushButton,
    QScrollArea, QStackedWidget, QVBoxLayout, QWidget,
)

from .desktop_form import BiometryForm, label
from .desktop_report import Results
from .diagnostics import capture
from .iol import Package
from .parallel import calculation_pool, configure
from .single import EyeCalculation


class Session:
    """Последовательный доступ к одной модели и кешу текущего глаза."""

    def __init__(self, workers, load):
        self.workers = workers
        self.load = load
        self.package = None
        self.core = None
        self.case = None

    def read(self):
        if self.package is None:
            self.package = self.load()
        return self.package

    def calculate(self, eye, progress):
        if self.core is None:
            progress("Загрузка модели…")
            self.core = self.read().connect()
        progress("Расчёт силы для 18 ИОЛ…")
        self.case = EyeCalculation(self.core, eye)
        return self.case.result.outputs["by_id"]

    def explain(self, request, progress):
        lens, reference = request
        def stage(text):
            progress(f"{lens} — {text}… Выбор линзы временно заблокирован.")

        with calculation_pool(self.core, self.workers) as batch:
            return self.case.explain(lens, batch=batch, comparison=self.package.eyes[reference],
                                     progress=stage)


class Job(QThread):
    progress = Signal(str)

    def __init__(self, operation, argument, revision, parent):
        super().__init__(parent)
        self.operation = operation
        self.argument = argument
        self.revision = revision
        self.error = ""
        self.result = None
        self.started_at = monotonic()

    def run(self):
        try:
            with capture(None):
                self.result = self.operation(self.argument, self.progress.emit)
        except Exception as exc:
            self.error = str(exc) or type(exc).__name__


class Window(QWidget):
    def __init__(self, workers=1, load=Package.read):
        super().__init__()
        self.session = Session(workers, load)
        self.job = None
        self.revision = 0
        self.closing = False
        self.setWindowTitle("Расчёт силы ИОЛ")
        self.setObjectName("window")
        QDir.setSearchPaths("iol", [str(Path(__file__).resolve().parent)])
        self.setStyleSheet(Path(__file__).with_name("desktop.qss").read_text(encoding="utf-8"))
        self.setMinimumSize(900, 590)
        size = self.screen().availableGeometry()
        self.resize(min(1160, size.width() - 48), min(840, size.height() - 64))
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        header = QFrame()
        header.setObjectName("header")
        bar = QHBoxLayout(header)
        bar.setContentsMargins(26, 15, 26, 15)
        bar.setSpacing(12)
        logo = QPixmap()
        logo.loadFromData(b'<svg width="72" height="72" viewBox="0 0 36 36" xmlns="http://www.w3.org/2000/svg">'
                          b'<rect width="36" height="36" rx="10" fill="#006c70"/>'
                          b'<path d="M5 18Q18 0 31 18Q18 36 5 18Z" stroke="white" fill="none" stroke-width="2"/>'
                          b'<circle cx="18" cy="18" r="4.5" fill="white"/></svg>', "SVG")
        logo.setDevicePixelRatio(2)
        self.setWindowIcon(QIcon(logo))
        mark = QLabel()
        mark.setPixmap(logo)
        bar.addWidget(mark)
        bar.addWidget(label("Расчёт силы ИОЛ", "brand"))
        bar.addStretch()
        self.steps = [label("1    Ввод данных", "step"), label("2    ИОЛ и отчёт", "step")]
        bar.addWidget(self.steps[0])
        bar.addWidget(label("→", "muted"))
        bar.addWidget(self.steps[1])
        layout.addWidget(header)

        self.pages = QStackedWidget()
        self.pages.setContentsMargins(24, 20, 24, 10)
        self.form = BiometryForm()
        self.form.changed.connect(self._invalidate)
        self.form.example_requested.connect(self._example)
        self.input_page = QScrollArea()
        self.input_page.setWidgetResizable(True)
        self.input_page.setFrameShape(QScrollArea.NoFrame)
        self.input_page.setWidget(self.form)
        self.pages.addWidget(self.input_page)
        self.results = Results()
        self.results.selection_changed.connect(self._selection)
        self.results.explain.clicked.connect(self._explain)
        self.pages.addWidget(self.results)
        layout.addWidget(self.pages, 1)

        footer = QHBoxLayout()
        footer.setContentsMargins(26, 8, 26, 18)
        footer.setSpacing(14)
        self.back = QPushButton("←   К измерениям")
        self.back.clicked.connect(lambda: self._page(0))
        self.clear = QPushButton("Очистить форму")
        self.clear.clicked.connect(lambda: self.form.fill(None))
        footer.addWidget(self.back)
        footer.addWidget(self.clear)
        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setFixedSize(84, 6)
        self.progress.setTextVisible(False)
        self.progress.hide()
        footer.addWidget(self.progress)
        self.elapsed = label("", "muted")
        self.elapsed.hide()
        footer.addWidget(self.elapsed)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.status = label("", "muted")
        self.status.setWordWrap(True)
        self.status.setMaximumHeight(58)
        footer.addWidget(self.status, 1)
        self.run_button = QPushButton("Рассчитать   →")
        self.run_button.setObjectName("primary")
        self.run_button.clicked.connect(self._calculate)
        footer.addWidget(self.run_button)
        layout.addLayout(footer)
        self._page(0)

    def _page(self, index):
        self.pages.setCurrentIndex(index)
        self.back.setVisible(index == 1)
        self.clear.setVisible(index == 0)
        self.run_button.setVisible(index == 0)
        for i, step in enumerate(self.steps):
            step.setProperty("active", i == index)
            step.style().polish(step)
        if not self.job:
            self._hint()

    def _message(self, text, error=False):
        self.status.setStyleSheet("color: #ac2436;" if error else "")
        self.status.setText(text)
        self.status.setToolTip(text)

    def _hint(self):
        if self.pages.currentIndex() == 0:
            self._message("Все поля обязательны. Дробные числа можно вводить с запятой или точкой.")
        else:
            self._message("Исследовательский расчёт. Клиническая точность не оценивалась.")

    def _selection(self):
        self.revision += 1
        if not self.job:
            self._hint()

    def _invalidate(self):
        self.revision += 1
        if self.results.rows:
            self.results.clear()
            self.run_button.setText("Рассчитать   →")
        if not self.job:
            self._hint()

    def _example(self, name):
        try:
            eye = self.session.read().eyes[name]
        except Exception as exc:
            self._message(f"Не удалось прочитать пример. {exc}", True)
            return
        self.form.fill(eye)
        if not self.job:
            self._message(f"Загружен искусственный пример {name}. Измерения можно изменить.")

    def _calculate(self):
        if self.results.rows:
            self._page(1)
            return
        try:
            eye = self.form.read()
        except ValueError as exc:
            self._message(str(exc), True)
            field = self.form.focusWidget()
            if field:
                self.input_page.ensureWidgetVisible(field)
            return
        self._start(self.session.calculate, eye)

    def _explain(self):
        if self.results.lens:
            self._start(self.session.explain, self.results.request)

    def _start(self, operation, argument):
        if self.job:
            return
        self.job = Job(operation, argument, self.revision, self)
        self.form.setEnabled(False)
        self.clear.setEnabled(False)
        self.back.setEnabled(False)
        self.results.table.setEnabled(False)
        self.results.reference.setEnabled(False)
        self.run_button.setEnabled(False)
        self.results.explain.setEnabled(False)
        self.progress.show()
        self._tick()
        self.elapsed.show()
        self.timer.start(1000)
        self.job.progress.connect(self._message)
        self.job.finished.connect(self._finished)
        self.job.start()

    def _tick(self):
        seconds = int(monotonic() - self.job.started_at)
        self.elapsed.setText(f"{seconds // 60:02d}:{seconds % 60:02d}")

    def _finished(self):
        self.timer.stop()
        self.elapsed.hide()
        job, self.job = self.job, None
        job.deleteLater()
        if self.closing:
            self.close()
            return
        self.progress.hide()
        self.form.setEnabled(True)
        self.clear.setEnabled(True)
        self.back.setEnabled(True)
        self.results.table.setEnabled(True)
        self.results.reference.setEnabled(True)
        self.run_button.setEnabled(True)
        self.results.explain.setEnabled(True)
        self._hint()
        if job.revision != self.revision:
            self._message("Выбор или данные изменились. Прежний результат не показан.", True)
            return
        if job.error:
            self._message(f"Не удалось выполнить расчёт. {job.error}", True)
        elif job.operation == self.session.calculate:
            self.results.populate(job.result, job.argument, self.session.package.eyes)
            self.run_button.setText("К результатам   →")
            self._page(1)
        elif job.argument == self.results.request and job.result.lens_id == self.results.lens:
            self.results.show_answer(job.result)
            if job.result.errors:
                self._message("Объяснение неполное. Подробности в отчёте.", True)
        else:
            self._message("Ответ относится к другой линзе или другому примеру сравнения.", True)

    def closeEvent(self, event):
        if self.job:
            event.ignore()
            self.closing = True
            self.setEnabled(False)
            self._message("Окно закроется после завершения текущего расчёта…")
        else:
            event.accept()


def main():
    workers = configure(4)
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    window = Window(workers)
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
