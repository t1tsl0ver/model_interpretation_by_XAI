"""Пояснения к одному расчёту. Числа берутся из проверенной трассы и проб."""

from html import escape

from .desktop_form import number
from .desktop_help import info_link
from .iol import AL
from .trace import STAGES


def signed(x):
    return f"{x:+.3f}".replace(".", ",") if x else "0,000"


def decision_text(answer):
    route = answer.route
    if route is None:
        return "Не удалось восстановить путь решения. Итоговая сила получена от ядра."
    base, selected = route.stages[:2]
    parts = [f"<b>1. Базовая сила — {number(base)} дптр.</b> "
             f"Начальную оценку (R433) {number(round(route.continuous, 4))} дптр модель привела "
             f"к доступной силе {number(route.snapped)} дптр."]
    if route.snapped != base:
        parts.append(f"Затем правило расчёта базы изменило силу до {number(base)} дптр.")

    check = (f"<b>2. Пересмотр базы (R616)</b>{info_link('R616')} "
             f"За пересмотр — {route.votes} из 5 групп проверок. Нужно хотя бы 3.")
    if route.blocked:
        check += f" Правило R507{info_link('R507')} заблокировало пересмотр."
    elif route.votes >= 3:
        side = "верхнюю" if route.side == "HIGH" else "нижнюю"
        check += (f" Оценка R667{info_link('R667')} — {number(round(route.high, 6))} при пороге 0,5. "
                  f"Модель выбрала {side} ветвь.")
    else:
        check += " Порог не достигнут."
    parts.append(check)

    reasons = {
        "baseline": "Модель сохранила базовую силу.",
        "public_family_support": (f"Независимо от голосования сработало правило семейства линз "
                                  f"R609{info_link('R609')}. Модель выбрала оптический расчёт{info_link('optics')}."),
        "low_side_disagreement": f"Для нижней ветви модель взяла оптический расчёт{info_link('optics')}.",
        "strong_low_support": f"Правило усиленной поддержки нижней ветви выбрало оптический расчёт{info_link('optics')}.",
        "anterior_boundary_override": "Пограничное правило заменило предыдущий выбор.",
    }
    if route.source == "high_side_disagreement":
        raw, nearest, lower = route.depth
        reason = (f"Верхняя ветвь R665{info_link('R665')} дала оценку {number(round(raw, 4))} дптр. "
                  f"Ближайшая доступная сила — {number(nearest)} дптр. "
                  f"По правилу этой ветви взят вариант на один шаг ниже — {number(lower)} дптр.")
    else:
        reason = reasons[route.source]
    parts.append(f"<b>3. Выбор силы (R668)</b>{info_link('R668')} "
                 f"<b>— {number(selected)} дптр.</b> {reason}")
    changes = [f"Правило {stage}{info_link(stage)} изменило силу с {number(before)} до {number(after)} дптр."
               for stage, before, after in zip(STAGES[2:], route.stages[1:], route.stages[2:])
               if before != after]
    parts[-1] += " " + (" ".join(changes) or "Дальше сила не менялась.")
    return "<br><br>".join(parts)


def shapley_text(answer, reference, reference_eye, length):
    comp = answer.comparison
    if comp is None:
        return "Вклады Шепли недоступны для этого расчёта."
    delta = comp.difference[2]
    start = answer.power_d - delta
    rows = []
    for name, values in [*comp.contributions.items(), ("Разница", comp.difference)]:
        cells = "".join(f'<td align="right">{signed(x)}</td>' for x in values[:2])
        rows.append(f'<tr><td>{name}</td>{cells}<td align="right"><b>{signed(values[2])}</b></td></tr>')
    return (
        f"<b>Что изменило итог для этой ИОЛ?</b>{info_link('shapley')}<br>"
        f"Искусственный пример {reference} — {number(start)} дптр. "
        f"Текущие данные — {number(answer.power_d)} дптр. "
        f"Осевая длина — {number(reference_eye[AL])} и {number(length)} мм соответственно."
        '<table width="100%" cellpadding="2" cellspacing="0"><tr><td>Вклад, дптр</td>'
        '<td align="right">База</td><td align="right">Поправка</td><td align="right">Итог</td></tr>'
        + "".join(rows) + "</table>"
        "Столбец «Итог» показывает, на сколько каждая группа увеличила (+) "
        "или уменьшила (−) силу относительно примера. Вклады округлены.<br><br>"
        "Это средние изменения по всем 24 порядкам замены групп. "
        "Смешанные наборы гипотетические."
    )


def ice_text(answer, length):
    data = answer.ice
    if data is None:
        return "Проверка чувствительности недоступна."
    lines = [f"<b>Как меняется сила при изменении только осевой длины?</b>{info_link('ice')}",
             f"Исходно {number(length)} мм и {number(answer.power_d)} дптр. "
             "Проверены гипотетические изменения на ±0,5 мм с шагом 0,05 мм "
             "и уточнением до 0,01 мм."]
    for sign, side in ((-1, "Уменьшение"), (1, "Увеличение")):
        edge = data.boundaries[sign]
        if edge:
            x, y = edge
            p, q = data.points[x][2], data.points[y][2]
            lines.append(f"<b>{side}.</b> При переходе от {number(x)} к {number(y)} мм "
                         f"сила изменилась с {number(p)} до {number(q)} дптр.")
        else:
            lines.append(f"<b>{side}.</b> На проверенных точках переход не подтверждён.")
    lines.append("Между пробами возможны пропущенные переходы. Это проверка чувствительности модели.")
    return "<br><br>".join(lines)


def report_pages(answer, reference, reference_eye, length):
    warnings = [f"{escape(k)} — {escape(v)}" for k, v in answer.errors.items()]
    warnings.extend(escape(text) for text in answer.limitations)
    notice = "<br>".join(warnings) + "<br><br>" if warnings else ""
    return (notice + decision_text(answer),
            shapley_text(answer, reference, reference_eye, length),
            ice_text(answer, length))
