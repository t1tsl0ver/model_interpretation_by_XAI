"""Подсказки на экране результатов. Одно всплывающее окно на все обозначения."""

from PySide6.QtCore import QPropertyAnimation, QSize, Qt
from PySide6.QtGui import QCursor, QIcon, QShortcut
from PySide6.QtWidgets import (
    QFrame, QGraphicsOpacityEffect, QLabel, QToolButton, QVBoxLayout,
)

from .desktop_form import label


TERMS = {
    "base": ("Базовая сила (R482)",
             "Исходная сила для этой ИОЛ перед пересмотром. Модель учитывает доступные "
             "значения силы конкретной линзы, поэтому база может отличаться от начальной оценки."),
    "delta": ("Поправка",
              "Из итоговой силы вычитают базовую. Например, при базе 20,5 и итоге 21,0 "
              "поправка равна +0,5 дптр. Ноль означает, что итог совпал с базой."),
    "range": ("Диапазон силы ИОЛ",
              "Минимальная и максимальная сила этой модели линзы в каталоге. Внутри диапазона "
              "доступны отдельные значения. Шаг у разных линз может отличаться."),
    "volume": ("Объём данных",
               "Число записей для этой модели ИОЛ в наборе данных ядра. Слова «малый», "
               "«средний» и «большой» описывают количество записей. Категория объёма "
               "данных не показывает вероятность успеха."),
    "reference": ("Пример сравнения",
                  "Точка отсчёта для вкладов Шепли. Используется та же ИОЛ на искусственном "
                  "примере A или B. Смена примера меняет объясняемую разницу, "
                  "но итоговая сила для введённых данных остаётся прежней."),
    "R616": ("R616 — проверка расхождений",
             "Голоса показывают, нужно ли пересмотреть базу. Они не оценивают качество линзы. "
             "В каждой из пяти групп сравнивают четыре пары прогнозов. Группа даёт голос, "
             "если все четыре расхождения превышают свои пороги. Нужны минимум три голоса "
             "и отсутствие блокировки R507. Другие правила могут изменить силу даже при 0 из 5."),
    "R507": ("R507 — блокировка",
             "При срабатывании этой проверки модель не использует пересмотр по голосам R616 "
             "и правило семейства R609. Другие этапы расчёта остаются активны."),
    "R609": ("R609 — проверка семейства ИОЛ",
             "В каждом проверенном поднаборе есть записи этого семейства, но среди подходящих "
             "записей нет попаданий по критерию ядра. При отсутствии блокировки модель берёт "
             "оптический расчёт. Для этого правила не нужны голоса R616."),
    "R667": ("R667 — выбор ветви",
             "При пересмотре по R616 оценка от 0,5 включает верхнюю ветвь, ниже 0,5 — нижнюю. "
             "Названия указывают способ расчёта. Они не предсказывают знак поправки."),
    "R665": ("R665 — расчёт верхней ветви",
             "Отдельная модель даёт оценку силы. Для верхней ветви используется кандидат "
             "на один шаг ниже ближайшей доступной силы."),
    "R668": ("R668 — выбор варианта силы",
             "Модель начинает с базы и по очереди проверяет правила замены. Если подходят "
             "несколько правил, остаётся вариант последнего сработавшего правила. "
             "После этого возможны дополнительные изменения."),
    "R681": ("R681 — особая геометрия глаза",
             "Для редкой комбинации измерений модель использует медианную силу из опорных "
             "данных для таких случаев и находит ближайший вариант в каталоге ИОЛ."),
    "R684": ("R684 — проверка границ",
             "Модель проверяет варианты у границ диапазона силы этой ИОЛ. "
             "Расчёт учитывает минимальную и максимальную доступные силы."),
    "R701": ("R701 — уточнение верхней ветви",
             "Для части входов модель уточняет, как далеко сдвинуть оценку в сторону "
             "максимальной силы ИОЛ. Выбирается ближайшее доступное значение."),
    "R703": ("R703 — замена оценки сдвига",
             "Вместо индивидуальной оценки сдвига из R701 программа использует медианную "
             "долю сдвига из опорных данных и снова выбирает доступную силу."),
    "R704": ("R704 — уточнение нижней ветви",
             "Программа сравнивает два прогноза ниже порога модели. Из подходящих вариантов "
             "она берёт ближайший к этому порогу."),
    "R714": ("R714 — последняя проверка",
             "Для части расчётов нижней ветви модель дополнительно проверяет распределение "
             "возможных сил. Значение после этого этапа становится итоговым."),
    "optics": ("Оптический расчёт",
               "Для этой ИОЛ программа получает несколько оценок по оптическим формулам. "
               "Она берёт середину между наименьшей и наибольшей оценками и выбирает "
               "ближайшую доступную силу из каталога."),
    "shapley": ("Групповые значения Шепли",
                "Показывают, как четыре группы данных вместе объясняют разницу с примером. "
                "Для каждой группы берут среднее изменение при всех 24 порядках замены. "
                "Сумма вкладов в итог равна разнице итоговых сил до округления."),
    "ice": ("ICE — чувствительность результата",
            "Программа меняет только осевую длину и повторяет расчёт для выбранной ИОЛ. "
            "Переход показывает две близкие проверенные точки, на которых модель выбрала "
            "разную силу. Остальные измерения остаются прежними."),
}


def info_link(key):
    """Значок внутри текста отчёта. Неразрывный пробел удерживает его рядом с термином."""
    return (f'&nbsp;<a href="{key}"><img src="iol:info.svg" width="17" height="17" '
            f'align="middle" alt="Справка {key}"></a>')


class HelpPopup(QFrame):
    def __init__(self, parent):
        super().__init__(parent)
        self.setObjectName("helpPopup")
        self.hide()
        self.source = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(15, 12, 15, 14)
        layout.setSpacing(6)
        self.title = label("", "helpTitle")
        self.body = label("")
        for field in (self.title, self.body):
            field.setWordWrap(True)
            field.setTextInteractionFlags(Qt.TextSelectableByMouse)
            layout.addWidget(field)
        self.opacity = QGraphicsOpacityEffect(self)
        self.setGraphicsEffect(self.opacity)
        self.fade = QPropertyAnimation(self.opacity, b"opacity", self)
        self.fade.setDuration(1000)
        self.fade.setStartValue(1.0)
        self.fade.setEndValue(0.0)
        self.fade.finished.connect(self.dismiss)
        self.escape = QShortcut(Qt.Key_Escape, self)
        self.escape.activated.connect(self.dismiss)

    def present(self, source, point, title, text):
        self.source = source
        self.hold()
        self.title.setText(title)
        self.body.setText(text)
        area = self.parentWidget().rect().adjusted(4, 4, -4, -4)
        width = min(342, area.width())
        self.resize(width, self.layout().totalHeightForWidth(width))
        x = point.x() + 14
        if x + width > area.right():
            x = point.x() - width - 14
        y = min(point.y() - 24, area.bottom() - self.height())
        self.move(max(area.left(), x), max(area.top(), y))
        self.raise_()
        self.show()

    def hold(self):
        self.fade.stop()
        self.opacity.setOpacity(1.0)

    def release(self):
        if self.source and not self.underMouse():
            self.fade.start()

    def dismiss(self):
        self.fade.stop()
        self.source = None
        self.hide()

    def enterEvent(self, event):
        self.hold()
        super().enterEvent(event)

    def leaveEvent(self, event):
        self.release()
        super().leaveEvent(event)


class InfoButton(QToolButton):
    def __init__(self, popup, title, text):
        super().__init__()
        self.popup = popup
        self.title = title
        self.text_body = text
        self.setObjectName("infoButton")
        self.setAccessibleName("Пояснение — " + title)
        self.setAccessibleDescription(text)
        self.setCursor(Qt.PointingHandCursor)
        self.setIcon(QIcon("iol:info.svg"))
        self.setIconSize(QSize(18, 18))
        self.setFixedSize(22, 22)
        self.clicked.connect(self._open)

    def _open(self):
        anchor = self.mapTo(self.popup.parentWidget(), self.rect().center())
        self.popup.present(self, anchor, self.title, self.text_body)

    def enterEvent(self, event):
        if self.popup.source is self:
            self.popup.hold()
        super().enterEvent(event)

    def leaveEvent(self, event):
        if self.popup.source is self:
            self.popup.release()
        super().leaveEvent(event)

    def focusOutEvent(self, event):
        if self.popup.source is self and not self.underMouse():
            self.popup.release()
        super().focusOutEvent(event)


class HelpText(QLabel):
    def __init__(self, popup):
        super().__init__()
        self.popup = popup
        self.key = None
        self.hovered_key = None
        self.setTextFormat(Qt.RichText)
        self.setWordWrap(True)
        self.setTextInteractionFlags(Qt.TextSelectableByMouse | Qt.LinksAccessibleByMouse |
                                     Qt.LinksAccessibleByKeyboard)
        self.linkActivated.connect(self._open)
        self.linkHovered.connect(self._hover)

    def _open(self, key):
        self.key = key
        area = self.popup.parentWidget()
        point = area.mapFromGlobal(QCursor.pos()) if self.underMouse() else area.rect().center()
        self.popup.present(self, point, *TERMS[key])

    def _hover(self, key):
        self.hovered_key = key
        if self.popup.source is self:
            if key == self.key:
                self.popup.hold()
            else:
                self.popup.release()

    def enterEvent(self, event):
        # QLabel не повторяет linkHovered при возврате на ту же ссылку снаружи.
        if self.popup.source is self and self.key == self.hovered_key:
            self.popup.hold()
        super().enterEvent(event)

    def leaveEvent(self, event):
        if self.popup.source is self:
            self.popup.release()
        super().leaveEvent(event)

    def focusOutEvent(self, event):
        if self.popup.source is self and not self.underMouse():
            self.popup.release()
        super().focusOutEvent(event)
