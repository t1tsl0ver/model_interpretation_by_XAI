"""Диагностика одного запуска. В Markdown попадают только известные описания."""

import re
import warnings
from collections import Counter, defaultdict
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path


_ROUTINE = {
    "DataFrame is highly fragmented": "pandas — фрагментация таблицы при добавлении столбцов",
    "Skipping features without any observed values": "sklearn — пропуск полностью пустых признаков",
    "X does not have valid feature names": "sklearn — вход без имён признаков",
}
_REASONS = {
    **_ROUTINE,
    "invalid value encountered in": "Недопустимая операция",
    "divide by zero encountered in": "Деление на ноль",
    "overflow encountered in": "Переполнение",
    "All-NaN slice encountered": "Срез содержит только NaN",
    "All-NaN axis encountered": "Все значения по оси равны NaN",
    "Mean of empty slice": "Среднее по пустому набору",
    "Degrees of freedom <= 0": "Недостаточно данных для оценки дисперсии",
}
_MODULES = {"report", "trace", "iol", "experiments", "single", "xai", "explain",
            "r468_operational", "validation", "_base", "_nanfunctions_impl",
            "_methods", "nanops", "function_base", "_function_base_impl", "inference_backend",
            "model_disagreement", "late_specialist", "anomaly_distribution", "sklearn",
            "reference_routing", "decision", "decision_report"}
_ERRORS = {
    "Не восстановлен линейный прогноз R616", "Не восстановлена разность прогнозов R616",
    "Tree SHAP не восстановил raw_score", "Не совпали голоса или итоговый флаг R616",
    "Вероятность HIGH расходится с R667", "Разные стороны R667 и R665",
    "Выбранная сторона R667 расходится с трассой", "Некорректная матрица признаков",
    "Недопустимая вероятность HIGH", "Неконечное значение на обязательном этапе расчёта",
    "Некорректная сила кандидата R668", "Не совпал источник или кандидат R668",
    "Расхождение флага R616 или стороны R665", "Состав ИОЛ трассы отличается от predict",
    "Неверная версия или состав 18 ИОЛ", "SHA-256 не совпадает с аудитом. Загрузка ядра отменена.",
    "Нарушена аддитивность вкладов", "Не восстановлена непрерывная R433",
}


def _location(filename, line):
    module = Path(filename).stem
    if module not in _MODULES:
        match = re.match(r"r(\d{3})(?:_|$)", module)
        if match:
            return f"R{match[1]}:{line}"
    return f"{module if module in _MODULES else 'Внешний модуль'}:{line}"


def _reason(message):
    for prefix, description in _REASONS.items():
        if message.startswith(prefix):
            operation = message[len(prefix):].strip()
            if operation in {"divide", "multiply", "subtract", "add", "sqrt", "log",
                             "reduce", "exp", "cast", "scalar divide"}:
                return f"{description} ({operation})"
            return description
    return "Новое предупреждение, текст скрыт"


class Diagnostics:
    def __init__(self):
        self.stage = "Загрузка"
        self.call = ""
        self.counts = Counter()
        self.runtime_calls = defaultdict(set)
        self.missing = Counter()
        self.errors = []

    def warning(self, message, category, filename, lineno, file=None, line=None):
        kind = category.__name__
        if kind not in {"PerformanceWarning", "RuntimeWarning", "UserWarning", "FutureWarning",
                        "DeprecationWarning", "ResourceWarning", "ImportWarning"}:
            kind = "Warning"
        key = self.stage, kind, _location(filename, lineno), _reason(str(message))
        self.counts[key] += 1
        if issubclass(category, RuntimeWarning) and self.call:
            self.runtime_calls[key].add(self.call)

    def error(self, exc=None):
        detail = "Не пройдена контрольная проверка"
        if exc is not None:
            detail = type(exc).__name__ if type(exc).__module__ == "builtins" else "Exception"
            if str(exc) in _ERRORS:
                detail += f" — {exc}"
            tb = exc.__traceback__
            if tb:
                while tb.tb_next:
                    tb = tb.tb_next
                detail += " — " + _location(tb.tb_frame.f_code.co_filename, tb.tb_lineno)
        call = f" · {self.call}" if self.call else ""
        self.errors.append(f"- {datetime.now():%H:%M:%S} · {self.stage} · {detail}{call}")

    def lines(self):
        result = ["", "## Диагностика выполнения программы", "",
                  f"Предупреждений — {self.counts.total()}, групп — {len(self.counts)}, "
                  f"ошибок — {len(self.errors)}."]
        if self.counts:
            totals = Counter()
            for (_, category, _, _), count in self.counts.items():
                totals[category] += count
            result.append("")
            result.extend(f"- {category} — {n}" for category, n in totals.most_common())
            result.extend(["", "| Этап | Категория | Модуль и строка | Причина | Повторов | Вызовы |",
                           "|---|---|---|---|---:|---|"])
            for key, count in self.counts.most_common():
                calls = ", ".join(sorted(self.runtime_calls.get(key, ())))
                result.append("| " + " | ".join(key) + f" | {count} | {calls or '—'} |")
        if self.errors:
            result.extend(["", "### Ошибки", "", *self.errors])
        if self.missing:
            result.extend(["", "### Отсутствующие значения неактивных кандидатов", ""])
            result.extend(f"- {name} — {n}" for name, n in self.missing.items())
        return result


@contextmanager
def capture(log):
    with warnings.catch_warnings():
        if log is None:
            # Не скрываем незнакомые предупреждения и RuntimeWarning в консоли.
            for prefix in _ROUTINE:
                warnings.filterwarnings("ignore", message=prefix)
        else:
            # Учитываем и повторы из одной строки в пределах одного этапа.
            for category in (RuntimeWarning, UserWarning):
                warnings.simplefilter("always", category)
            warnings.filterwarnings("always", message="DataFrame is highly fragmented")
            warnings.showwarning = log.warning
        yield
