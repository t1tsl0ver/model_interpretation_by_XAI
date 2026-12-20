"""Отчёт об итоговой силе одной выбранной ИОЛ для окна приложения."""

from dataclasses import dataclass
from decimal import Decimal

from .contracts import CoreResult
from .report import describe
from .single import LensExplanation, Sensitivity
from .trace import STAGES, Route


@dataclass(frozen=True)
class LensReport:
    title: str
    summary: str
    reason: str
    sensitivity: str
    evidence: str
    details: str
    points: str = ""


def number(x):
    return format(Decimal(str(x)).normalize(), "f").replace(".", ",")


def change(row):
    delta = Decimal(str(row["power_d"])) - Decimal(str(row["baseline_power_d"]))
    return ("+" if delta > 0 else "") + number(delta)


def _reason(route: Route):
    chosen = {
        "baseline": "При сравнении вариантов программа сохранила базовую силу",
        "public_family_support": "По правилу для семейства этой ИОЛ программа выбрала оптический расчёт",
        "low_side_disagreement": "Из-за расхождения прогнозов программа выбрала оптический расчёт",
        "high_side_disagreement": "Из-за расхождения прогнозов программа выбрала результат дополнительной модели",
        "strong_low_support": "По правилу согласованности прогнозов программа выбрала оптический расчёт",
        "anterior_boundary_override": "Для пограничного случая программа выбрала результат дополнительной модели",
    }
    text = f"{chosen[route.source]} ({number(route.stages[1])} дптр)."
    later = [number(b) for a, b in zip(route.stages[1:], route.stages[2:]) if b != a]
    if later:
        return text + " Последующие правила изменили силу до " + " → ".join(later) + " дптр."
    return text + " Последующие проверки сохранили это значение."


def _sensitivity(data: Sensitivity, origin):
    start = Decimal(str(origin))
    lines = [
        f"Исходная осевая длина — {number(origin)} мм. Гипотетически меняли только её "
        f"от {number(start - Decimal('0.5'))} до {number(start + Decimal('0.5'))} мм "
        "с шагом 0,05 мм. Интервалы смены силы уточняли с шагом 0,01 мм."
    ]
    for sign, label in ((-1, "Уменьшение"), (1, "Увеличение")):
        edge = data.boundaries[sign]
        if edge is None:
            lines.append(f"{label} — на проверенных точках переход не подтверждён.")
        else:
            a, b = edge
            lines.append(f"{label} — {number(a)} → {number(b)} мм, "
                         f"{number(data.points[a][2])} → {number(data.points[b][2])} дптр. "
                         "Обе точки проверены повторно.")
    if data.rejected:
        lines.append("Не удалось проверить точки (мм) — " + ", ".join(map(number, sorted(data.rejected))) + ".")
    lines.append("Между проверенными точками возможны другие переходы.")
    return "\n".join(lines)


def build_report(result: CoreResult, lens_id: str, origin: float,
                 answer: LensExplanation | None) -> LensReport:
    row = result.outputs["by_id"][lens_id]
    base, final = row["baseline_power_d"], row["power_d"]
    if answer and (answer.lens_id, answer.baseline_power_d, answer.power_d) != (lens_id, base, final):
        raise ValueError("Объяснение относится к другому результату")
    title = f"{row['lens_name']}  ·  {lens_id}  ·  {number(final)} дптр"
    summary = (f"Базовая сила {number(base)} дптр    Поправка {change(row)} дптр\n"
               f"Диапазон силы ИОЛ по каталогу от {number(row['minimum_legal_power_d'])} "
               f"до {number(row['maximum_legal_power_d'])} дптр.")
    level = {"low": "малый", "medium": "средний", "high": "большой"}[row["evidence_level"]]
    evidence = (f"Записей для этой ИОЛ в каталоге — {row['dataset_count']}. Объём данных — {level}. "
                "Эта категория не показывает вероятность успеха. Порядок ИОЛ не является рейтингом.")
    reason = "Объяснение недоступно. Исходный расчёт сохранён."
    ice = "Чувствительность к изменению осевой длины не удалось проверить."
    details = [f"Версия ядра {result.outputs['public']['model_version']}. "
               f"Объясняемый выход — {lens_id}.power_d (R714). База — baseline_power_d (R482).",
               f"dataset_count = {row['dataset_count']}, evidence_level = {row['evidence_level']}."]
    if answer and answer.route:
        route = answer.route
        if (route.stages[0], route.stages[-1]) != (base, final):
            raise ValueError("Трассировка расходится с результатом")
        reason = _reason(route)
        details.extend([" → ".join(f"{key} {number(p)}" for key, p in zip(STAGES, route.stages, strict=True))
                        + " дптр.", describe(route),
                        "Для расхождения R616 нужны минимум 3 из 5 голосов и отсутствие блокировки. "
                        "При оценке R667 от 0,5 выбирается ветвь HIGH, иначе LOW. "
                        "Ветвь не определяет знак суммарной поправки."])
    points = ""
    if answer and answer.ice:
        data = answer.ice
        if origin not in data.points or data.points[origin][2] != final:
            raise ValueError("Исходная точка ICE расходится с результатом")
        ice = _sensitivity(data, origin)
        points = "Осевая длина (мм) → итоговая сила (дптр)\n" + "\n".join(
            f"{number(x)} → {number(values[2])}" for x, values in sorted(data.points.items())
        )
    if answer:
        details.extend(answer.limitations)
        details.extend(f"{stage} — {error}" for stage, error in answer.errors.items())
    return LensReport(title, summary, reason, ice, evidence, "\n\n".join(details), points)
