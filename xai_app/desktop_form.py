"""Поля биометрии одного глаза и локальная проверка перед расчётом."""

import math
import re

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QComboBox, QFrame, QGridLayout, QHBoxLayout, QLabel, QLineEdit, QListView,
    QPushButton, QVBoxLayout, QWidget,
)

from .iol import AL, validate_eye


SURFACES = {"anterior": "Передняя", "total": "Полная", "posterior": "Задняя"}
GENERAL = (
    ("eye_side", "Глаз", {"left": "Левый (OS)", "right": "Правый (OD)"}),
    ("sex", "Пол", {"male": "Мужской", "female": "Женский"}),
    ("age_years", "Возраст, лет", None),
    (AL, "Осевая длина, мм", None),
    ("anterior_chamber_depth_mm", "Глубина передней камеры, мм", None),
    ("lens_thickness_mm", "Толщина хрусталика, мм", None),
    ("white_to_white_mm", "Диаметр WTW, мм", None),
    ("central_cornea_thickness_um", "Толщина роговицы, мкм", None),
)


def label(text, style=""):
    widget = QLabel(text)
    widget.setTextFormat(Qt.PlainText)
    widget.setObjectName(style)
    return widget


def panel():
    box = QFrame()
    box.setObjectName("panel")
    return box


def number(value):
    return str(value).replace(".", ",")


def choice_box():
    box = QComboBox()
    view = QListView()
    view.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
    box.setView(view)
    return box


def parse_value(key, text):
    text = text.strip().replace(",", ".")
    if not text:
        raise ValueError("Заполните поле")
    if key == "age_years":
        if not re.fullmatch(r"[0-9]+", text):
            raise ValueError("Укажите возраст в полных годах")
        return int(text)
    if not re.fullmatch(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)", text):
        raise ValueError("Введите число с запятой или точкой")
    value = float(text)
    if not math.isfinite(value):
        raise ValueError("Слишком большое число")
    if key.endswith(("_mm", "_um")) and value <= 0:
        raise ValueError("Размер должен быть больше нуля")
    if key.endswith(("_k1_d", "_k2_d")):
        if key.startswith("posterior_"):
            if value >= 0:
                raise ValueError("Для задней поверхности укажите отрицательную силу в дптр")
        elif value <= 0:
            raise ValueError("Укажите положительную силу в дптр")
    if key.endswith("_deg") and not 0 <= value <= 180:
        raise ValueError("Укажите ось от 0 до 180°")
    return value


class BiometryForm(QWidget):
    changed = Signal()
    example_requested = Signal(str)

    def __init__(self):
        super().__init__()
        self.fields = {}
        self.examples = {}
        layout = QVBoxLayout(self)
        layout.setContentsMargins(2, 0, 6, 0)
        layout.setSpacing(16)
        top = QHBoxLayout()
        top.addWidget(label("Биометрия глаза", "title"))
        top.addStretch()
        top.addWidget(label("Тестовые данные", "muted"))
        for name in ("A", "B"):
            button = QPushButton("Пример " + name)
            button.clicked.connect(lambda checked=False, n=name: self.example_requested.emit(n))
            self.examples[name] = button
            top.addWidget(button)
        layout.addLayout(top)
        general = panel()
        grid = QGridLayout(general)
        grid.setContentsMargins(20, 17, 20, 20)
        grid.setHorizontalSpacing(16)
        grid.setVerticalSpacing(7)
        for i, (key, title, choices) in enumerate(GENERAL):
            row, col = divmod(i, 4)
            field = self._field(key, title, choices)
            grid.addWidget(label(title, "caption"), row * 3, col)
            grid.addWidget(field, row * 3 + 1, col)
            grid.setColumnStretch(col, 1)
        grid.setRowMinimumHeight(2, 3)
        layout.addWidget(general)

        ker = panel()
        grid = QGridLayout(ker)
        grid.setContentsMargins(20, 17, 20, 20)
        grid.setHorizontalSpacing(16)
        grid.setVerticalSpacing(10)
        grid.addWidget(label("Кератометрия", "section"), 0, 0, 1, 5)
        grid.addWidget(label("Поверхность", "muted"), 1, 0)
        columns = [("k1_d", "K1, дптр"), ("k1_axis_deg", "Ось 1, °"),
                   ("k2_d", "K2, дптр"), ("k2_axis_deg", "Ось 2, °")]
        for col, (_, title) in enumerate(columns, 1):
            grid.addWidget(label(title, "caption"), 1, col)
            grid.setColumnStretch(col, 1)
        for row, (prefix, name) in enumerate(SURFACES.items(), 2):
            grid.addWidget(label(name), row, 0)
            for col, (suffix, title) in enumerate(columns, 1):
                field = self._field(f"{prefix}_{suffix}", f"{name} поверхность, {title}")
                grid.addWidget(field, row, col)
        layout.addWidget(ker)
        layout.addStretch()

    def _field(self, key, title, choices=None):
        if choices:
            field = choice_box()
            field.setPlaceholderText("Выберите")
            for value, name in choices.items():
                field.addItem(name, value)
            field.setCurrentIndex(-1)
            field.currentIndexChanged.connect(self._edited)
        else:
            field = QLineEdit()
            field.setMaxLength(32)
            field.textChanged.connect(self._edited)
        field.setAccessibleName(title)
        field.setObjectName(key)
        self.fields[key] = field
        return field

    def _edited(self):
        self._mark(self.sender(), "")
        self.changed.emit()

    @staticmethod
    def _mark(field, message):
        field.setToolTip(message)
        field.setStyleSheet("border: 1px solid #bd3541; background: #fff6f5;" if message else "")

    def fill(self, eye):
        for key, field in self.fields.items():
            if isinstance(field, QComboBox):
                field.setCurrentIndex(field.findData(eye[key]) if eye else -1)
            else:
                field.setText(number(eye[key]) if eye else "")
            self._mark(field, "")

    def read(self):
        eye, errors = {}, {}
        for key, field in self.fields.items():
            if isinstance(field, QComboBox):
                eye[key] = field.currentData()
                if eye[key] is None:
                    errors[key] = "Выберите значение"
            else:
                try:
                    eye[key] = parse_value(key, field.text())
                except ValueError as exc:
                    errors[key] = str(exc)
        for surface in SURFACES:
            k1, k2 = f"{surface}_k1_d", f"{surface}_k2_d"
            if k1 not in eye or k2 not in eye:
                continue
            if surface == "posterior":
                if eye[k1] < eye[k2]:
                    errors[k1] = "K1 должна быть больше или равна K2"
            elif eye[k1] > eye[k2]:
                errors[k1] = "K1 должна быть меньше или равна K2"
        for key, field in self.fields.items():
            self._mark(field, errors.get(key, ""))
        if errors:
            key = next(iter(errors))
            first = self.fields[key]
            first.setFocus()
            raise ValueError(f"{first.accessibleName()} — {errors[key].lower()}")
        validate_eye(eye)
        return eye
