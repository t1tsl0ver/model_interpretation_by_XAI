"""Вращаемая 3D-схема измерений с программным выводом в Qt."""

from time import perf_counter

from PySide6.QtCore import QEasingCurve, QEvent, QPointF, Qt, QTimer, QVariantAnimation, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen
from PySide6.QtWidgets import QGridLayout, QHBoxLayout, QStackedWidget, QVBoxLayout, QWidget

from .biometry import CATEGORIES, K_FIELDS, K_LABELS, LABELS, SIZES, SURFACES
from .desktop_widgets import button, label, measurement_toggle
from .eye_cloud import (EyeCloud, LENS_BACK, LENS_FRONT, cornea_z,
                        nearest_view, rotation)

# Пары концов размерных линий в системе координат модели.
DIMENSIONS = (
    ((0, 0, -.98), (0, 0, 1.075)),
    ((0, 0, LENS_FRONT), (0, 0, 1.035)),
    ((0, 0, LENS_BACK), (0, 0, LENS_FRONT)),
    ((-.54, 0, .842), (.54, 0, .842)),
    ((0, 0, 1.035), (0, 0, 1.075)),
    None,
)


class EyeView(QWidget):
    manipulated = Signal()
    HOME = (-.78, -.13)
    MAX_ZOOM = 1.75

    def __init__(self):
        super().__init__()
        self.cloud = EyeCloud()
        self.setMinimumSize(300, 160)
        self.setCursor(Qt.CursorShape.OpenHandCursor)
        self.yaw, self.pitch = self.HOME
        self.zoom = 1.
        self.full_height = 0
        self.selected = self.drag = None
        self.cache_key = None
        self.transition = None
        self.manual_pending = False
        self.resume_at = self.last_tick = perf_counter()
        self.frame_ms = 32
        self.frame = QTimer(self)
        self.frame.setSingleShot(True)
        self.frame.timeout.connect(self._tick)

    def showEvent(self, event):
        super().showEvent(event)
        self.last_tick = perf_counter()
        self.frame.start(50)

    def hideEvent(self, event):
        self.frame.stop()
        super().hideEvent(event)

    def pause(self):
        self.resume_at = perf_counter() + 6
        if self.isVisible() and not self.frame.isActive():
            self.frame.start(50)

    def focus_measurement(self, index):
        self.selected = index
        self.manual_pending = False
        origin = (self.yaw, self.pitch, self.zoom)
        target = nearest_view(self.yaw, self.pitch, index)
        duration = .32 + .19 * abs(target[0] - self.yaw)
        self.transition = (perf_counter(), duration, origin, target)
        self.pause()
        self.frame.start(0)

    def _tick(self):
        if not self.isVisible():
            return
        now = perf_counter()
        dt = min(now - self.last_tick, .10)
        self.last_tick = now
        if self.manual_pending:
            self.manual_pending = False
            self.update()
        if self.transition:
            start, duration, origin, target = self.transition
            t = min(1., (now - start) / duration)
            ease = t*t*(3 - 2*t)
            self.yaw, self.pitch, self.zoom = (a + (b-a)*ease for a, b in zip(origin, target))
            if t >= 1:
                self.transition = None
            self.frame.start(self.frame_ms)
        elif self.drag is not None or now < self.resume_at:
            # Пока пользователь вводит значения, не запускаем холостые отрисовки.
            if self.drag is None:
                self.frame.start(max(1, int(1000*(self.resume_at - now))))
            return
        else:
            self.yaw += dt * .085
            self.frame.start(max(55, self.frame_ms))
        self.update()

    def _motion(self):
        self.transition = None
        self.manual_pending = True
        self.pause()
        if self.frame.remainingTime() > self.frame_ms:
            self.frame.start(self.frame_ms)

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.transition = None
            self.drag = event.globalPosition()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)

    def mouseReleaseEvent(self, event):
        self.drag = None
        self.pause()
        self.setCursor(Qt.CursorShape.OpenHandCursor)

    def mouseMoveEvent(self, event):
        if self.drag is not None:
            # Левое меню сдвигает виджет во время вращения.
            delta = event.globalPosition() - self.drag
            if delta.isNull():
                return
            self.manipulated.emit()
            self.drag = event.globalPosition()
            self.yaw += delta.x() * .009
            self.pitch = max(-1.5, min(1.5, self.pitch + delta.y() * .009))
            self._motion()
            return

    def wheelEvent(self, event):
        self.manipulated.emit()
        self.zoom = min(self.MAX_ZOOM, max(.62, self.zoom * 1.12**(event.angleDelta().y()/120)))
        self._motion()
        event.accept()

    def paintEvent(self, event):
        w, h = self.width(), self.height()
        matrix = rotation(self.yaw, self.pitch)
        radius = min(w, h) * .37 * self.zoom
        reference = min(w, max(h, self.full_height)) * .37 * self.MAX_ZOOM
        key = (w, h, reference, round(self.yaw*radius*2), round(self.pitch*radius*2),
               round(radius*2), self.selected)
        if key != self.cache_key:
            start = perf_counter()
            pixels = self.cloud.render(matrix, radius, w, h, self.selected, reference)
            self.image = QImage(pixels.data, w, h, pixels.strides[0], QImage.Format.Format_Grayscale8).copy()
            self.cache_key = key
            self.frame_ms = max(28, min(110, int((perf_counter() - start)*1600)))

        def project(xyz):
            x, y, _ = matrix @ xyz
            return QPointF(float(w/2 + x*radius), float(h/2 + y*radius))

        p = QPainter(self)
        p.drawImage(0, 0, self.image)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        if self.selected == 5:
            # Две дуги по поверхности роговицы, без привязки к рисунку радужки.
            p.setPen(QPen(QColor("#dddddd"), 1.2, Qt.PenStyle.DotLine))
            for dx, dy in ((1, 0), (0, 1)):
                prev = None
                for j in range(-18, 19):
                    r = j * .02
                    point = project((r*dx, r*dy, cornea_z(r)))
                    if prev is not None:
                        p.drawLine(prev, point)
                    prev = point
        if self.selected is not None and DIMENSIONS[self.selected]:
            left, right = map(project, DIMENSIONS[self.selected])
            p.setPen(QPen(QColor("white"), 1.3, Qt.PenStyle.DashLine))
            p.drawLine(left, right)
            p.setPen(QPen(QColor("white"), 1.5))
            for end in (left, right):
                p.drawEllipse(end, 3, 3)
        p.end()


class EyeDiagram(QWidget):
    """Сначала выбор параметра, затем редактор внутри той же панели."""

    def __init__(self, field, calculate_button):
        super().__init__()
        self.view = EyeView()
        self.view.setParent(self)
        self.calculate_button = calculate_button
        self.calculate_button.setParent(self)
        self.toggle = measurement_toggle(self._toggle)
        self.toggle.setParent(self)
        self.sheet = QStackedWidget(self)
        self.sheet.setObjectName("measurements")
        self.sheet.setStyleSheet("""
            QStackedWidget#measurements { background: #111111; border: 0; border-radius: 12px; }
            QWidget#menu, QWidget#editor, QWidget#fields, QLabel { background: transparent; }
            QPushButton#choice { text-align: left; padding: 8px 6px; border: 0; font-size: 13px; }
            QPushButton#choice:focus { background: #333333; }
            QLineEdit { padding: 5px 8px; font: 15px "Consolas"; }
        """)
        self.menu = QWidget()
        self.menu.setObjectName("menu")
        self.editor = QWidget()
        self.editor.setObjectName("editor")
        self.sheet.addWidget(self.menu)
        self.sheet.addWidget(self.editor)
        self.fields = QStackedWidget()
        self.fields.setObjectName("fields")
        self.back = button("←  К измерениям", self.show_menu, "quiet")
        self.heading = label("", "heading")
        heading = QHBoxLayout()
        heading.addWidget(self.back)
        heading.addWidget(self.heading)
        heading.addStretch()
        layout = QVBoxLayout(self.editor)
        layout.setContentsMargins(15, 46, 15, 15)
        layout.addLayout(heading)
        layout.addWidget(self.fields)
        self.edits = {}
        self.choices = {}
        self.groups = {}
        self.current = None
        self._menu(field)
        self.fraction = 0.
        self.rail_width = 0
        self.animation = QVariantAnimation(self)
        self.animation.setDuration(240)
        self.animation.setEasingCurve(QEasingCurve.Type.InOutCubic)
        self.animation.valueChanged.connect(self._position)
        self.sheet.hide()
        self.toggle.raise_()
        self.calculate_button.raise_()
        self.refresh()
        self.setMinimumHeight(max(470, self.sheet.sizeHint().height() + 180))

    def _menu(self, field):
        grid = QGridLayout(self.menu)
        grid.setContentsMargins(15, 46, 15, 15)
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(7)
        grid.addWidget(label("Основные измерения", "heading"), 0, 0, 1, 3)
        grid.setRowMinimumHeight(3, 10)
        grid.addWidget(label("Дополнительные данные", "heading"), 4, 0, 1, 3)
        for col in range(3):
            grid.setColumnStretch(col, 1)
        names = ("Осевая длина", "Глубина передней камеры", "Толщина хрусталика",
                 "Диаметр роговицы (WTW)", "Толщина роговицы в центре", "Кератометрия",
                 "Возраст", "Пол", "Глаз")
        groups = [(key,) for key in SIZES]
        groups.append(tuple(k for keys in K_FIELDS.values() for k in keys))
        groups.extend((key,) for key in ("age_years", *CATEGORIES))
        for i, (name, keys) in enumerate(zip(names, groups, strict=True)):
            choice = button(name, lambda checked=False, n=i: self.select(n), "choice")
            grid.addWidget(choice, (1, 2, 5)[i // 3], i % 3)
            self.choices[i] = (choice, name, keys)
            page = QWidget()
            page.setStyleSheet("QWidget#fieldPage { background: transparent; }")
            page.setObjectName("fieldPage")
            form = QGridLayout(page)
            form.setContentsMargins(12, 0, 12, 6)
            for key in keys:
                edit = field(key)
                edit.setMinimumWidth(44)
                edit.setToolTip(LABELS[key])
                if key not in CATEGORIES:
                    edit.returnPressed.connect(lambda k=key: self._next(k))
                edit.installEventFilter(self)
                self.edits[key] = edit
                self.groups[key] = i
            if len(keys) == 1:
                key = keys[0]
                edit = self.edits[key]
                edit.setMaximumWidth(260)
                form.setAlignment(Qt.AlignmentFlag.AlignCenter)
                form.addWidget(label(LABELS[key]), 0, 0)
                form.addWidget(edit, 1, 0)
            else:
                for col, title in enumerate(K_LABELS, 1):
                    form.addWidget(label(title), 0, col)
                for row, (s, fields) in enumerate(K_FIELDS.items(), 1):
                    form.addWidget(label(SURFACES[s]), row, 0)
                    for col, key in enumerate(fields, 1):
                        form.addWidget(self.edits[key], row, col)
            self.fields.addWidget(page)

    def values(self):
        return {key: (edit.currentText() if key in CATEGORIES else edit.text()).strip()
                for key, edit in self.edits.items()}

    def refresh(self):
        values = self.values()
        count = sum(bool(value) for value in values.values())
        action = "Скрыть измерения" if self.toggle.isChecked() else "Открыть измерения"
        self.toggle.setAccessibleName(action)
        self.toggle.setToolTip(f"{action} · заполнено {count} / {len(values)}")
        for choice, name, keys in self.choices.values():
            done = all(values[k] for k in keys)
            choice.setText(("✓  " if done else "›  ") + name)
            choice.setToolTip("Заполнено" if done else "Открыть для ввода")
        return count == len(values)

    def _toggle(self, opened):
        self.animation.stop()
        if opened:
            self.show_menu()
        self.refresh()
        self.sheet.setEnabled(opened)
        self.sheet.show()
        self.animation.setStartValue(self.fraction)
        self.animation.setEndValue(float(opened))
        self.animation.start()

    def _position(self, fraction):
        self.fraction = fraction
        w, h = self.width(), self.height()
        sheet_h = self.sheet.sizeHint().height()
        top = h - round(sheet_h * fraction)
        self.sheet.setGeometry(0, top, w, sheet_h)
        self.sheet.setVisible(fraction > 0 or self.toggle.isChecked())
        self.calculate_button.adjustSize()
        available = max(40, w - 2 * (self.calculate_button.width() + 20))
        self.toggle.setFixedWidth(min(round(160 + 60 * fraction), available))
        self.align_toggle(self.rail_width)
        self.calculate_button.move(w - self.calculate_button.width() - 10,
                                   top - round((1 - fraction) * self.calculate_button.height()))
        self.view.full_height = h - self.calculate_button.height() - 5
        self.view.setGeometry(0, 0, w, min(self.toggle.y(), self.calculate_button.y()) - 5)

    def align_toggle(self, rail_width):
        # Закрытая кнопка по центру всего окна, открытая — по центру панели.
        self.rail_width = rail_width
        offset = round(rail_width * (1 - self.fraction))
        x = (self.width() - self.toggle.width() - offset) // 2
        edge = self.sheet.y() if self.fraction else self.height()
        y = edge - round((1 - self.fraction) * self.toggle.height())
        self.toggle.move(x, y)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._position(self.fraction)

    def eventFilter(self, obj, event):
        if event.type() in (QEvent.Type.KeyPress, QEvent.Type.MouseButtonPress, QEvent.Type.FocusIn):
            self.view.pause()
        return super().eventFilter(obj, event)

    def show_menu(self):
        self.sheet.setCurrentWidget(self.menu)
        if self.current is not None:
            self.choices[self.current][0].setFocus()

    def select(self, index, key=None):
        self.current = index
        _, name, keys = self.choices[index]
        self.heading.setText(name)
        self.fields.setCurrentIndex(index)
        self.sheet.setCurrentWidget(self.editor)
        if index < len(DIMENSIONS):
            self.view.focus_measurement(index)
        else:
            self.view.transition = None
            self.view.selected = None
            self.view.update()
        edit = self.edits[key or keys[0]]
        edit.setFocus()
        if hasattr(edit, "selectAll"):
            edit.selectAll()

    def reveal(self, key):
        self.animation.stop()
        self.toggle.setChecked(True)
        self.sheet.setEnabled(True)
        self.refresh()
        self._position(1.)
        self.select(self.groups[key], key)

    def _next(self, key):
        keys = self.choices[self.groups[key]][2]
        index = keys.index(key) + 1
        if index < len(keys):
            edit = self.edits[keys[index]]
            edit.setFocus()
            edit.selectAll()
        else:
            self.show_menu()
