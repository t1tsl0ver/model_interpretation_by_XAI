"""Визуальные компоненты окна Qt."""

from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (QHBoxLayout, QLabel, QPushButton, QScrollArea, QSizePolicy,
                               QToolButton, QVBoxLayout, QWidget)

STYLE = """
QWidget { color: #f5f5f5; background: #090909; font: 14px "Segoe UI"; }
QWidget#rail, QWidget#rail QLabel { background: #101010; }
QLabel#brand { font: bold 21px "Consolas"; }
QLabel#title { font-size: 28px; font-weight: 600; }
QLabel#heading { font-size: 17px; font-weight: 600; }
QLabel#muted { color: #b7b7b7; font-size: 13px; }
QLabel#error { color: #ffaaaa; }
QLabel#power { font: bold 38px "Consolas"; }
QLineEdit, QComboBox {
    font-size: 15px; background: #151515; border: 1px solid #373737;
    border-radius: 6px; padding: 6px 10px; min-height: 21px;
    selection-color: black; selection-background-color: white;
}
QLineEdit:hover, QComboBox:hover { border-color: #727272; }
QLineEdit:focus, QComboBox:focus { border-color: #fafafa; }
QComboBox QAbstractItemView { background: #1d1d1d; selection-color: #090909; selection-background-color: white; }
QPushButton, QToolButton {
    background: #171717; border: 1px solid #363636; border-radius: 7px;
    padding: 8px 14px; font-weight: 500;
}
QPushButton:hover, QToolButton:hover { background: #292929; }
QPushButton#primary, QToolButton:checked { background: #f3f3f3; color: #0a0a0a; font-weight: 600; }
QPushButton#primary { padding: 10px 24px; }
QPushButton#primary:hover { background: #d8d8d8; }
QPushButton#quiet, QToolButton { background: transparent; border-color: transparent; color: #bcbcbc; }
QPushButton#quiet:hover, QToolButton:!checked:hover { color: white; background: #242424; }
QToolButton:checked { background: #f3f3f3; color: #090909; }
QPushButton:disabled, QPushButton#primary:disabled { background: #202020; color: #939393; }
QPushButton#section {
    background: transparent; text-align: left; padding: 14px 5px;
    border: 0; border-radius: 0;
    font-size: 16px; font-weight: 600;
}
QPushButton#section:hover, QPushButton#section:focus { background: #191919; }
QLabel#body { font-size: 15px; color: #d3d3d3; padding: 0px 16px 20px 34px; }
QScrollArea, QTableWidget { border: 0; }
QTableWidget { outline: none; selection-background-color: #efefef; selection-color: #090909; }
QTableWidget::item { padding: 5px; }
QTableWidget::item:hover:!selected { background: #191919; }
QHeaderView::section {
    background: #161616; border: 0; padding: 9px; color: #c6c6c6; font-weight: 600;
}
QScrollBar:vertical { width: 10px; background: #101010; margin: 0; }
QScrollBar::handle:vertical { background: #505050; border-radius: 4px; min-height: 32px; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical { background: transparent; }
QProgressBar { background: #252525; border: 0; }
QProgressBar::chunk { background: #f2f2f2; }
"""


def label(text, style="muted", wrap=False):
    item = QLabel()
    item.setTextFormat(Qt.TextFormat.PlainText)
    item.setObjectName(style)
    item.setWordWrap(wrap)
    item.setText(text)
    return item


def button(text, action, style=""):
    item = QPushButton(text)
    item.setObjectName(style)
    item.clicked.connect(action)
    item.setCursor(Qt.CursorShape.PointingHandCursor)
    return item


def _icon(kind, dark=False):
    image = QPixmap(48, 48)
    image.fill(Qt.GlobalColor.transparent)
    painter = QPainter(image)
    painter.scale(2, 2)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(QPen(QColor("#111111" if dark else "#ededed"), 1.6,
                        Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
    if kind == "keyboard":
        painter.drawRoundedRect(1, 5, 22, 14, 2, 2)
        for y in (9, 12):
            for x in range(5, 20, 3):
                painter.drawPoint(x, y)
        painter.drawLine(8, 15, 16, 15)
    elif kind == "page":
        painter.drawRoundedRect(5, 2, 14, 20, 2, 2)
        for y, end in ((8, 16), (12, 16), (16, 13)):
            painter.drawLine(8, y, end, y)
    elif kind in ("up", "down"):
        edge, tip = (16, 9) if kind == "up" else (9, 16)
        painter.drawLine(5, edge, 12, tip)
        painter.drawLine(12, tip, 19, edge)
    else:
        painter.drawLine(9, 5, 16, 12)
        painter.drawLine(16, 12, 9, 19)
    painter.end()
    image.setDevicePixelRatio(2)
    return image


def measurement_toggle(action):
    item = button("", action, "measurementToggle")
    item.setCheckable(True)
    icon = QIcon()
    icon.addPixmap(_icon("up"), QIcon.Mode.Normal, QIcon.State.Off)
    icon.addPixmap(_icon("down"), QIcon.Mode.Normal, QIcon.State.On)
    item.setIcon(icon)
    item.setIconSize(QSize(26, 26))
    item.setFixedHeight(34)
    item.setStyleSheet("""
        QPushButton#measurementToggle {
            background: #111111; border: 1px solid #676767;
            border-top-left-radius: 6px; border-top-right-radius: 6px; padding: 0;
        }
        QPushButton#measurementToggle:hover, QPushButton#measurementToggle:focus {
            background: #232323; border-color: #cccccc;
        }
    """)
    return item


def navigation(title, kind):
    item = QToolButton()
    icon = QIcon()
    for state, dark in ((QIcon.State.Off, False), (QIcon.State.On, True)):
        for mode in (QIcon.Mode.Normal, QIcon.Mode.Active):
            icon.addPixmap(_icon(kind, dark), mode, state)
    item.setIcon(icon)
    item.setIconSize(QSize(24, 24))
    item.setText(title)
    item.setFixedSize(78, 72)
    item.setCheckable(True)
    item.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextUnderIcon)
    item.setCursor(Qt.CursorShape.PointingHandCursor)
    return item


class Section(QWidget):
    """Каждый раздел открывается независимо от других."""

    def __init__(self, title, text):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.header = QPushButton("  " + title)
        self.header.setObjectName("section")
        self.header.setCheckable(True)
        self.header.setCursor(Qt.CursorShape.PointingHandCursor)
        self.header.setIconSize(QSize(19, 19))
        self.body = label(text, "body", True)
        self.body.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.header)
        layout.addWidget(self.body)
        self.header.toggled.connect(self.expand)
        self.expand(False)

    def expand(self, opened):
        self.header.setIcon(QIcon(_icon("down" if opened else "right")))
        self.body.setVisible(opened)


class Page(QScrollArea):
    """Ограничение ширины текста и вертикальная прокрутка на небольших экранах."""

    def __init__(self):
        super().__init__()
        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        canvas = QWidget()
        outer = QHBoxLayout(canvas)
        outer.setContentsMargins(32, 26, 32, 24)
        column = QWidget()
        column.setMaximumWidth(860)
        column.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        outer.addStretch(0)
        outer.addWidget(column, 1)
        outer.addStretch(0)
        self.content = QVBoxLayout(column)
        self.content.setContentsMargins(0, 0, 0, 0)
        self.content.setSpacing(16)
        self.setWidget(canvas)
