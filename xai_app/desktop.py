"""Окно Qt для одного глаза. Запуск через python -m xai_app.desktop."""

from concurrent.futures import ThreadPoolExecutor
from time import monotonic

from PySide6.QtCore import QEasingCurve, QEvent, Qt, QTimer, QVariantAnimation
from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QBoxLayout, QButtonGroup, QComboBox,
                               QGraphicsOpacityEffect, QHBoxLayout, QHeaderView, QLineEdit, QMessageBox,
                               QProgressBar, QStackedWidget, QTableWidget, QTableWidgetItem,
                               QVBoxLayout, QWidget)

from .biometry import CATEGORIES, LABELS, InputError, form_values, parse_eye
from .desktop_widgets import STYLE, Page, Section, button, label, navigation
from .diagnostics import capture
from .iol import AL, Package
from .lens_report import build_report, change, number
from .parallel import calculation_pool, configure
from .single import EyeCalculation


class Calculator:
    """Один последовательный исполнитель владеет ядром и кешем расчёта."""

    def __init__(self, package, workers):
        self.package, self.workers = package, workers
        self.core = None

    def calculate(self, eye):
        with capture(None):
            if self.core is None:
                self.core = self.package.connect()
            return EyeCalculation(self.core, eye)

    def explain(self, case, lens_id):
        with capture(None), calculation_pool(self.core, self.workers) as batch:
            return case.explain(lens_id, batch=batch)


class Window(QWidget):
    def __init__(self, package, workers=1):
        super().__init__()
        self.package = package
        self.calculator = Calculator(package, workers)
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._poll)
        self.future = self.case = self.report = self.lens_id = None
        self.revision = 0
        self.fields, self.sections = {}, []
        self.setWindowTitle("Расчёт силы ИОЛ")
        self.setMinimumSize(820, 540)
        self.resize(1100, min(900, self.screen().availableGeometry().height() - 70))
        self.setStyleSheet(STYLE)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.pages = QStackedWidget()
        self.rail_clip = QWidget()
        self.rail = self._rail()
        self.rail.setParent(self.rail_clip)
        self.rail_width = self.rail.sizeHint().width()
        self.rail_clip.setFixedWidth(self.rail_width)
        self.rail_clip.installEventFilter(self)
        layout.addWidget(self.rail_clip)
        self.slide = QVariantAnimation(self)
        self.slide.setDuration(240)
        self.slide.setEasingCurve(QEasingCurve.Type.InOutCubic)
        self.slide.valueChanged.connect(self.rail_clip.setFixedWidth)
        self.slide.finished.connect(self._rail_finished)
        self.rail_open = True
        main = QVBoxLayout()
        self.main_layout = main
        # На вкладке ввода сообщения располагаются над формой. Нижний край
        # окна остаётся свободным для кнопки выдвижной панели.
        main.setDirection(QBoxLayout.Direction.BottomToTop)
        main.setSpacing(0)
        layout.addLayout(main, 1)
        main.addWidget(self.pages, 1)
        self.form = QWidget()
        self.pages.addWidget(self.form)
        self.results = QStackedWidget()
        self.pages.addWidget(self.results)
        self._form()
        self._results()
        self.diagram.view.manipulated.connect(lambda: self._show_rail(False))
        self.pages.currentChanged.connect(self._page_changed)
        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setFixedHeight(3)
        self.progress.setTextVisible(False)
        self.progress.hide()
        main.addWidget(self.progress)
        self.status = label("", wrap=True)
        self.status.setContentsMargins(32, 7, 32, 10)
        main.addWidget(self.status)
        self.status.hide()
        self.edge = QWidget(self)
        self.edge.setStyleSheet("background: transparent;")
        self.edge.installEventFilter(self)
        self.edge.hide()
        self._buttons()

    def eventFilter(self, obj, event):
        if obj is self.rail_clip and event.type() == QEvent.Type.Resize:
            self.rail.setGeometry(obj.width() - self.rail_width, 0, self.rail_width, obj.height())
            if hasattr(self, "diagram"):
                self.diagram.align_toggle(obj.width())
        elif obj is getattr(self, "edge", None) and event.type() == QEvent.Type.Enter:
            self._show_rail(True)
        return super().eventFilter(obj, event)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.edge.setGeometry(0, 0, 10, self.height())

    def _show_rail(self, opened):
        if self.rail_open == opened:
            return
        self.rail_open = opened
        self.report_button.setVisible(not opened)
        self.slide.stop()
        self.rail.show()
        self.edge.hide()
        self.slide.setStartValue(self.rail_clip.width())
        self.slide.setEndValue(self.rail_width if opened else 0)
        self.slide.start()

    def _rail_finished(self):
        if not self.rail_open:
            self.rail.hide()
            self.edge.show()
            self.edge.raise_()

    def _page_changed(self, index):
        self.main_layout.setDirection(QBoxLayout.Direction.TopToBottom if index == 1
                                      else QBoxLayout.Direction.BottomToTop)
        if index == 1:
            self._show_rail(True)

    def _rail(self):
        rail = QWidget()
        rail.setObjectName("rail")
        layout = QVBoxLayout(rail)
        layout.setContentsMargins(12, 30, 12, 20)
        layout.setSpacing(10)
        brand = label("IOL", "brand")
        brand.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(brand)
        layout.addSpacing(24)
        self.nav = QButtonGroup(self)
        for i, (title, kind) in enumerate((("Ввод", "keyboard"), ("Отчёт", "page"))):
            item = navigation(title, kind)
            self.nav.addButton(item, i)
            layout.addWidget(item)
        self.nav.button(0).setChecked(True)
        self.nav.idClicked.connect(self.pages.setCurrentIndex)
        self.pages.currentChanged.connect(lambda index: self.nav.button(index).setChecked(True))
        layout.addStretch()
        return rail

    def _field(self, key):
        if key in CATEGORIES:
            widget = QComboBox()
            widget.setPlaceholderText("Выберите")
            widget.addItems(list(CATEGORIES[key]))
            widget.setCurrentIndex(-1)
            widget.currentIndexChanged.connect(self._edited)
        else:
            widget = QLineEdit()
            widget.setMaxLength(24)
            widget.textChanged.connect(self._edited)
        widget.setAccessibleName(LABELS[key])
        self.fields[key] = widget
        return widget

    def _form(self):
        # Загрузить NumPy после настройки числа потоков в configure().
        from .eye_diagram import EyeDiagram

        outer = QHBoxLayout(self.form)
        outer.setContentsMargins(32, 26, 32, 0)
        outer.setSpacing(0)
        column = QWidget()
        column.setMaximumWidth(860)
        outer.addStretch()
        outer.addWidget(column, 1)
        outer.addStretch()
        content = QVBoxLayout(column)
        content.setContentsMargins(0, 0, 0, 0)
        content.setSpacing(10)
        header = QHBoxLayout()
        header.addWidget(label("Биометрия глаза", "title"))
        header.addStretch()
        self.report_button = button("Отчёт", lambda: self.pages.setCurrentIndex(1))
        self.report_button.hide()
        header.addWidget(self.report_button)
        self.examples = {}
        for key in ("A", "B"):
            self.examples[key] = button(f"Пример {key}", lambda checked=False, k=key: self.fill(k))
            header.addWidget(self.examples[key])
        header.addWidget(button("Очистить", lambda: self.fill(None), "quiet"))
        content.addLayout(header)
        self.calculate_button = button("Рассчитать силу ИОЛ", self.calculate, "primary")
        self.diagram = EyeDiagram(self._field, self.calculate_button)
        self.diagram.align_toggle(self.rail_clip.width())
        content.addWidget(self.diagram, 1)
        self.complete = False
        self.opacity = QGraphicsOpacityEffect(self.calculate_button)
        self.opacity.setOpacity(0.)
        self.calculate_button.setGraphicsEffect(self.opacity)
        self.calculate_button.hide()
        self.fade = QVariantAnimation(self)
        self.fade.setDuration(240)
        self.fade.setEasingCurve(QEasingCurve.Type.InOutCubic)
        self.fade.valueChanged.connect(self.opacity.setOpacity)
        self.fade.finished.connect(lambda: self.calculate_button.setVisible(self.complete))

    def _refresh_input(self):
        complete = self.diagram.refresh()
        if self.complete == complete:
            return
        self.complete = complete
        self.fade.stop()
        # При исчезновении отключаем нажатия сразу, сохраняя исходный цвет кнопки.
        self.calculate_button.setStyleSheet("" if complete else
            "QPushButton#primary:disabled { background: #f3f3f3; color: #0a0a0a; }")
        self.calculate_button.show()
        self.fade.setStartValue(self.opacity.opacity())
        self.fade.setEndValue(float(complete))
        self.fade.start()

    def _results(self):
        self.empty = Page()
        self.empty.content.addStretch()
        self.empty.content.addWidget(label("Отчёт", "title"))
        self.empty.content.addWidget(label("Для выбора ИОЛ сначала рассчитайте силу на вкладке «Ввод»."))
        self.empty.content.addWidget(button("Перейти к вводу", lambda: self.pages.setCurrentIndex(0)),
                                     0, Qt.AlignmentFlag.AlignLeft)
        self.empty.content.addStretch()
        self.results.addWidget(self.empty)
        self.choices = Page()
        self.results.addWidget(self.choices)
        content = self.choices.content
        content.addWidget(label("Выбор ИОЛ", "title"))
        content.addWidget(label("Выберите одну из 18 моделей. Порядок в каталоге не является рейтингом.", wrap=True))
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Модель ИОЛ", "ID", "База, дптр", "Итог, дптр"])
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setDefaultSectionSize(38)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Interactive)
        self.table.setColumnWidth(0, 230)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setShowGrid(False)
        self.table.setMinimumHeight(245)
        self.table.itemSelectionChanged.connect(self._buttons)
        content.addWidget(self.table, 1)
        self.explain_button = button("Объяснить расчёт", self.explain, "primary")
        content.addWidget(self.explain_button, 0, Qt.AlignmentFlag.AlignRight)
        self.result = Page()
        self.results.addWidget(self.result)
        header = QHBoxLayout()
        header.addWidget(label("Отчёт", "title"))
        header.addStretch()
        self.back = button("Сменить ИОЛ", self._choose_again)
        header.addWidget(self.back)
        self.result.content.addLayout(header)
        self.lens_name = label("", "heading")
        self.power = label("", "power")
        self.summary = label("", wrap=True)
        self.result.content.addWidget(self.lens_name)
        self.result.content.addWidget(self.power)
        self.result.content.addWidget(self.summary)
        self.parts = QVBoxLayout()
        self.parts.setSpacing(0)
        self.result.content.addLayout(self.parts)
        self.result.content.addWidget(label("Клиническая точность не оценивалась.", wrap=True))
        self.result.content.addStretch()

    def _status(self, message, error=False):
        self.status.setStyleSheet("color: #ffaaaa;" if error else "")
        self.status.setText(message)
        self.status.setVisible(bool(message))

    def fill(self, key):
        values = form_values(self.package.eyes[key]) if key else {}
        for name, field in self.fields.items():
            field.blockSignals(True)
            if name in CATEGORIES:
                field.setCurrentIndex(field.findText(values.get(name, "")))
            else:
                field.setText(values.get(name, ""))
            field.blockSignals(False)
        self._edited()

    def _choose_again(self):
        self.revision += 1
        self.report = self.lens_id = None
        self.results.setCurrentWidget(self.choices if self.case else self.empty)
        self.table.clearSelection()
        self._clear_sections()
        self._buttons()
        if self.case:
            self._status("Выберите ИОЛ в таблице.")

    def _edited(self):
        self.case = None
        self._refresh_input()
        self._choose_again()
        self.table.setRowCount(0)
        self._status("")

    def _buttons(self):
        ready = self.future is None
        self.calculate_button.setEnabled(ready and self.complete)
        self.explain_button.setEnabled(ready and bool(self.table.selectedItems()))

    def calculate(self):
        if self.future or not self.complete:
            return
        self._edited()
        try:
            self.eye = parse_eye(self.diagram.values())
        except InputError as exc:
            field = self.fields[exc.field]
            self.diagram.reveal(exc.field)
            field.setFocus()
            self._status(str(exc), True)
            return
        self._start("Расчёт сил для 18 ИОЛ", self.calculator.calculate, self.eye)

    def _show_table(self, case):
        rows = case.result.outputs["public"]["recommendations"]
        self.table.setRowCount(len(rows))
        for i, row in enumerate(rows):
            cells = (row["lens_name"], row["lens_id"], number(row["baseline_power_d"]), number(row["power_d"]))
            for j, value in enumerate(cells):
                cell = QTableWidgetItem(value)
                if j:
                    cell.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.table.setItem(i, j, cell)
        self.case = case
        self.table.scrollToTop()
        self._choose_again()
        self.pages.setCurrentIndex(1)

    def explain(self):
        if self.future or not self.case or not self.table.selectedItems():
            return
        self.lens_id = self.table.item(self.table.currentRow(), 1).text()
        row = self.case.result.outputs["by_id"][self.lens_id]
        self.lens_name.setText(f"{row['lens_name']}   ·   {self.lens_id}")
        self.power.setText(f"{number(row['power_d'])} дптр")
        self.summary.setText(f"Базовая сила {number(row['baseline_power_d'])} дптр    Поправка {change(row)} дптр")
        self.results.setCurrentWidget(self.result)
        self.result.verticalScrollBar().setValue(0)
        self._start("Проверка правил и чувствительности", self.calculator.explain, self.case, self.lens_id)

    def _start(self, message, operation, *args):
        self.task_revision = self.revision
        self.started = monotonic()
        self.message = message
        self.future = self.pool.submit(operation, *args)
        self._buttons()
        self._status(message + "…")
        self.progress.show()
        self.timer.start(150)

    def _poll(self):
        current = self.task_revision == self.revision
        if not self.future.done():
            message = self.message if current else "Завершается предыдущий расчёт"
            self._status(f"{message}…  {int(monotonic() - self.started)} с")
            return
        self.timer.stop()
        task, self.future = self.future, None
        self.progress.hide()
        self._buttons()
        if not current:
            self._status("")
            return
        if self.case is None:
            try:
                self._show_table(task.result())
            except Exception as exc:
                self._edited()
                self._status(f"Расчёт не выполнен. Проверьте данные и подключение ядра. {exc}", True)
            return
        try:
            answer = task.result()
            self.report = build_report(self.case.result, self.lens_id, self.eye[AL], answer)
            partial = bool(answer.errors)
            self._status("Часть объяснения недоступна. См. подробности." if partial else "Отчёт готов.", partial)
        except Exception as exc:
            self.report = build_report(self.case.result, self.lens_id, self.eye[AL], None)
            self._status(f"Объяснение недоступно. Расчёт сохранён. {exc}", True)
        self._render()

    def _clear_sections(self):
        for section in self.sections:
            self.parts.removeWidget(section)
            section.hide()
            section.deleteLater()
        self.sections.clear()

    def _render(self):
        self._clear_sections()
        report = self.report
        self.summary.setText(report.summary)
        for title, text in (("Как получена итоговая сила", report.reason),
                            ("Чувствительность к осевой длине", report.sensitivity),
                            ("Объём данных по модели ИОЛ", report.evidence),
                            ("Технические подробности", report.details),
                            ("Проверенные точки ICE", report.points)):
            if text:
                section = Section(title, text)
                self.sections.append(section)
                self.parts.addWidget(section)

    def closeEvent(self, event):
        self.timer.stop()
        self.pool.shutdown(wait=False, cancel_futures=True)
        super().closeEvent(event)


def application():
    app = QApplication.instance() or QApplication([])
    app.setStyle("Fusion")
    palette = app.palette()
    for role, color in ((QPalette.ColorRole.Window, "#090909"), (QPalette.ColorRole.Base, "#151515"),
                        (QPalette.ColorRole.Button, "#171717"), (QPalette.ColorRole.Text, "#f5f5f5"),
                        (QPalette.ColorRole.ButtonText, "#f5f5f5"), (QPalette.ColorRole.WindowText, "#f5f5f5"),
                        (QPalette.ColorRole.Highlight, "#efefef"), (QPalette.ColorRole.HighlightedText, "#090909")):
        palette.setColor(role, QColor(color))
    app.setPalette(palette)
    return app


def main():
    app = application()
    try:
        package = Package.read()
        workers = configure(4)
    except Exception as exc:
        QMessageBox.critical(None, "Расчёт силы ИОЛ", f"Не удалось подготовить ядро. {exc}")
        return
    window = Window(package, workers)
    window.show()
    app.exec()


if __name__ == "__main__":
    main()
