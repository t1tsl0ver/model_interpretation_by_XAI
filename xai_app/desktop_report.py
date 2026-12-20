"""Выбор ИОЛ и отчёт по результату той же версии входных данных."""

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView, QGridLayout, QHBoxLayout, QHeaderView,
    QPushButton, QScrollArea, QStyle, QStyledItemDelegate, QStyleOptionViewItem,
    QTabBar, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from .desktop_explanation import report_pages
from .desktop_form import choice_box, label, number, panel
from .desktop_help import TERMS, HelpPopup, HelpText, InfoButton
from .iol import AL


class RowDelegate(QStyledItemDelegate):
    """Фокус принадлежит строке, рамка отдельной ячейки не нужна."""

    def paint(self, painter, option, index):
        opts = QStyleOptionViewItem(option)
        opts.state &= ~QStyle.State_HasFocus
        super().paint(painter, opts, index)


class Results(QWidget):
    selection_changed = Signal()

    def __init__(self):
        super().__init__()
        self.rows = {}
        self.answers = {}
        self.reference_eyes = {}
        self.lens = None
        self.help_popup = HelpPopup(self)
        self.context = label("", "muted")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(14)
        top = QHBoxLayout()
        top.addWidget(label("Выбор ИОЛ", "title"))
        top.addStretch()
        top.addWidget(self.context)
        layout.addLayout(top)
        split = QHBoxLayout()
        split.setSpacing(16)
        layout.addLayout(split, 1)

        left = panel()
        column = QVBoxLayout(left)
        column.setContentsMargins(12, 12, 12, 12)
        self.table = table = QTableWidget(0, 3)
        table.setItemDelegate(RowDelegate(table))
        table.setAccessibleName("Результаты расчёта ИОЛ")
        table.setHorizontalHeaderLabels(["Код", "Модель", "Сила, дптр"])
        table.verticalHeader().hide()
        table.verticalHeader().setMinimumSectionSize(26)
        table.verticalHeader().setSectionResizeMode(QHeaderView.Stretch)
        table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        table.horizontalHeader().setMinimumSectionSize(28)
        table.horizontalHeader().setHighlightSections(False)
        table.setShowGrid(False)
        table.setAlternatingRowColors(True)
        table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        table.setSelectionMode(QAbstractItemView.SingleSelection)
        table.setSelectionBehavior(QAbstractItemView.SelectRows)
        table.itemSelectionChanged.connect(self._select)
        column.addWidget(table)
        column.addWidget(label("18 ИОЛ отсортированы по коду, без ранжирования", "muted"))
        split.addWidget(left, 9)

        right = panel()
        column = QVBoxLayout(right)
        column.setContentsMargins(18, 14, 14, 14)
        self.placeholder = label("Выберите ИОЛ в таблице слева", "section")
        self.placeholder.setAlignment(Qt.AlignCenter)
        column.addWidget(self.placeholder)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QScrollArea.NoFrame)
        self.scroll.verticalScrollBar().valueChanged.connect(self.help_popup.dismiss)
        content = QWidget()
        body = QVBoxLayout(content)
        body.setContentsMargins(0, 0, 8, 0)
        body.setSpacing(8)
        self.name = label("", "section")
        body.addWidget(self.name)
        self.power = label("", "power")
        body.addWidget(self.power)
        grid = QGridLayout()
        grid.setVerticalSpacing(5)
        self.values = []
        metrics = (("Базовая сила", "base"), ("Поправка", "delta"),
                   ("Диапазон силы ИОЛ", "range"), ("Объём данных", "volume"))
        for i, (title, key) in enumerate(metrics):
            caption = QHBoxLayout()
            caption.setSpacing(4)
            caption.addWidget(label(title, "muted"))
            caption.addWidget(InfoButton(self.help_popup, *TERMS[key]))
            caption.addStretch()
            grid.addLayout(caption, i, 0)
            value = label("", "metric")
            grid.addWidget(value, i, 1, Qt.AlignRight)
            self.values.append(value)
        body.addLayout(grid)
        controls = QHBoxLayout()
        controls.addWidget(label("Сравнение для Шепли", "muted"))
        controls.addWidget(InfoButton(self.help_popup, *TERMS["reference"]))
        self.reference = choice_box()
        self.reference.setAccessibleName("Искусственный пример для расчёта Шепли")
        self.reference.currentIndexChanged.connect(self._display)
        controls.addWidget(self.reference, 1)
        body.addLayout(controls)
        self.explain = QPushButton("Объяснить результат")
        self.explain.setObjectName("primary")
        body.addWidget(self.explain)
        self.tabs = QTabBar()
        self.tabs.setDrawBase(False)
        for title in ("Как получен итог", "Шепли", "ICE"):
            self.tabs.addTab(title)
        self.tabs.currentChanged.connect(self._display_tab)
        body.addWidget(self.tabs)
        self.details = HelpText(self.help_popup)
        body.addWidget(self.details)
        body.addStretch()
        self.scroll.setWidget(content)
        column.addWidget(self.scroll)
        split.addWidget(right, 11)
        self.scroll.hide()

    def populate(self, rows, eye, examples):
        self.clear()
        self.rows = rows
        self.length = eye[AL]
        self.reference_eyes = examples
        self.reference.clear()
        for name, sample in examples.items():
            if sample != eye:
                self.reference.addItem(f"Пример {name} ({number(sample[AL])} мм)", name)
        side = "Левый глаз (OS)" if eye["eye_side"] == "left" else "Правый глаз (OD)"
        self.context.setText(f"{side} — осевая длина {number(self.length)} мм")
        self.table.setRowCount(len(rows))
        for i, (lens, row) in enumerate(sorted(rows.items())):
            for j, text in enumerate((lens, row["lens_name"], number(row["power_d"]))):
                item = QTableWidgetItem(text)
                item.setToolTip(text)
                if j == 2:
                    item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                self.table.setItem(i, j, item)
        self.table.scrollToTop()

    def clear(self):
        self.help_popup.dismiss()
        self.answers.clear()
        self.table.setRowCount(0)
        self.rows = {}
        self._select()

    def _select(self):
        selected = self.table.selectionModel().selectedRows()
        self.scroll.setVisible(bool(selected))
        self.placeholder.setVisible(not selected)
        self.lens = self.table.item(selected[0].row(), 0).text() if selected else None
        self._display()
        self.selection_changed.emit()
        if not self.lens:
            return
        row = self.rows[self.lens]
        self.name.setText(f"{row['lens_name']} — {self.lens}")
        self.power.setText(f"Итоговая сила     {number(row['power_d'])} дптр")
        delta = row["power_d"] - row["baseline_power_d"]
        volume = {"low": "малый", "medium": "средний", "high": "большой"}
        values = (f"{number(row['baseline_power_d'])} дптр",
                  f"{'+' if delta > 0 else ''}{number(delta)} дптр",
                  f"{number(row['minimum_legal_power_d'])} … {number(row['maximum_legal_power_d'])} дптр",
                  f"{row['dataset_count']} ({volume.get(row['evidence_level'], row['evidence_level'])})")
        for widget, value in zip(self.values, values):
            widget.setText(value)
        self.scroll.verticalScrollBar().setValue(0)

    @property
    def request(self):
        return self.lens, self.reference.currentData()

    def show_answer(self, answer):
        self.answers[self.request] = answer
        self._display()

    def _display(self):
        self.help_popup.dismiss()
        answer = self.answers.get(self.request)
        self.explain.setVisible(answer is None or bool(answer.errors))
        self.explain.setText("Повторить объяснение" if answer else "Объяснить результат")
        self.tabs.setVisible(answer is not None)
        self.details.setVisible(answer is not None)
        self.pages = ()
        self.details.clear()
        if answer:
            ref = self.reference.currentData()
            self.pages = report_pages(answer, ref, self.reference_eyes[ref], self.length)
            self.tabs.setCurrentIndex(0)
            self._display_tab(0)

    def _display_tab(self, index):
        self.help_popup.dismiss()
        if self.pages:
            self.details.setText(self.pages[index])

    def hideEvent(self, event):
        self.help_popup.dismiss()
        super().hideEvent(event)

    def resizeEvent(self, event):
        self.help_popup.dismiss()
        super().resizeEvent(event)
