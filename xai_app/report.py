"""Воспроизводимый опыт на двух искусственных входах из поставки."""

import json
from math import isnan
from time import perf_counter

from .decision import DecisionAudit
from .decision_report import contrasts, decision_lines
from .experiments import combinations, hybrid, largest_step, profile, shapley
from .iol import AL, FIELDS, GROUPS, SHA256, VERSION, powers, validate_eye
from .profiling import stage, timed
from .trace import SOURCES, STAGES, trace

LENSES = ("IOL0020", "IOL0054", "IOL0058")
EXPECTED_SOURCES = {"A": ("baseline", "low_side_disagreement", "public_family_support"),
                    "B": ("baseline", "high_side_disagreement", "public_family_support")}


def numbers(seq, separator=" → "):
    return separator.join("нет кандидата" if isnan(v) else f"{v:g}" for v in seq)


def describe(route):
    chain = " → ".join(f"{s} ({p:g})" for s, p in route.choices)
    changed = ", ".join(route.changes) or "нет"
    return (
        f"R433 {route.continuous:.6f} → {route.snapped:g}, BASE31 {int(route.base31)}. "
        f"R616 получил {route.votes}/5 голосов, блокировка R507 {int(route.blocked)}, "
        f"поддержка R609 {int(route.support)}. HIGH {route.high:.6f} → {route.side}. "
        f"Кандидат R665 {numbers(route.depth)}. "
        f"Оптические варианты {numbers(route.optics, ', ')}. "
        f"Порядок выбора R668 — {chain}. Изменения силы после базы — {changed}."
    )


class Study:
    def __init__(self, package, core, path, diagnostic=trace, *, log=None, metrics=None, batch=None):
        self.package, self.core, self.path = package, core, path
        self.diagnostic = diagnostic
        self.log = log
        self.metrics = metrics
        self.batch = batch
        self.boundaries, self.contributions = {}, {}
        self.a, self.b = package.eyes["A"], package.eyes["B"]
        self.cache, self.traces = {}, {}
        self.audits = {}
        self.errors = []
        self.lines = ["# Объяснение расчёта силы ИОЛ", "",
                      f"{VERSION}, сборка 2026.12.08. SHA-256 `{SHA256}`.", "",
                      "A — biometry, B — long_eye. Оба входа искусственные. "
                      "b — база R482, c — поправка f − b, f — итог R714. Все силы в дптр. "
                      "Проверяется поведение программы. Клиническая точность не оценивалась."]

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        lines = self.lines + (self.log.lines() if self.log else [])
        self.path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def error(self, message, exc=None):
        self.errors.append(message if exc is None else f"{message} {type(exc).__name__} {exc}")
        if self.log:
            self.log.error(exc)
        self.lines.extend(["", f"**Ошибка** — {message}", ""])

    def check(self, name, actual, expected):
        if actual != expected:
            self.error(f"{name}. Несовпадение с эталоном.")
        else:
            self.lines.append(f"- {name}. Совпало с эталоном — {actual}.")

    def predict(self, eye):
        validate_eye(eye)
        key = tuple(eye[k] for k in FIELDS)
        if key not in self.cache:
            if len(self.cache) % 5 == 0:
                print(f"  Рассчитано разных входов — {len(self.cache)}", flush=True)
            self.cache[key] = self.calculate(eye)
        elif self.metrics:
            self.metrics.cache_hit(key)
        return self.cache[key]

    def prefetch(self, eyes):
        return self.batch.prefetch(self.cache, eyes)

    def calculate(self, eye, *, repeat=False):
        if self.log:
            self.log.call = f"predict {self.core.calls + 1}"
        try:
            return timed(self.metrics, "Повтор ICE" if repeat else "predict", self.core.predict, eye)
        finally:
            if self.log:
                self.log.call = ""

    def routes(self, eye, label, details=False):
        result = self.predict(eye)
        key = tuple(eye[k] for k in FIELDS)
        if key not in self.traces:
            self.traces[key] = {}
            if self.log:
                self.log.call = f"трасса {len(self.traces)}"
            try:
                rows, extra = timed(self.metrics, "Трассировка", self.diagnostic,
                                    self.core.model, eye, result, details=details)
            except Exception as exc:
                self.error(f"{label}. Трассировка недостоверна.", exc)
            else:
                self.traces[key] = rows
                if self.log:
                    for route in rows.values():
                        for group, values in (("R665", route.depth), ("Оптика", route.optics),
                                              ("R667", (route.ridge,))):
                            if any(v is not None and isnan(v) for v in values):
                                self.log.missing[f"{self.log.stage}, {self.log.call}, {group}"] += 1
                for text in extra:
                    if isinstance(text, DecisionAudit):
                        self.audits[label] = text
                    elif isinstance(text, tuple):
                        self.error(*text)
                    else:
                        self.lines.extend(["", text])
            finally:
                if self.log:
                    self.log.call = ""
        elif self.metrics:
            self.metrics.hits[self.metrics.current, "trace"] += 1
        return self.traces[key]

    def reference(self):
        for name, eye in self.package.eyes.items():
            raw = self.predict(eye).outputs["public"]
            actual = json.loads(json.dumps(raw, allow_nan=False))
            expected = self.package.expected[name]
            if actual != expected:
                diff = [k for k in actual.keys() | expected.keys() if actual.get(k) != expected.get(k)]
                for i, (a, e) in enumerate(zip(actual["recommendations"], expected["recommendations"])):
                    for k in a.keys() | e.keys():
                        if a.get(k) != e.get(k):
                            self.check(f"{name}, строка {i+1}, {k}", a.get(k), e.get(k))
                raise ValueError(f"{name}. Расхождение с эталоном в полях {diff}")
            self.lines.append(f"- {name}. Совпали все поля, порядок 18 ИОЛ и метаданные.")

    def controls(self):
        self.lines.append("Порог R616 — 3 из 5 при выключенной блокировке. Порог HIGH — 0,5. "
                          "HIGH описывает направление ветви. Для R665 показаны непрерывное "
                          "значение, ближайшая допустимая сила и кандидат после шага вниз.")
        for name, eye in self.package.eyes.items():
            self.lines.extend(["", f"### Пример {name}"])
            rows = self.routes(eye, name, True)
            if not rows:
                continue
            self.lines.extend(["", "R482 и R714 совпали с predict по всем 18 ИОЛ.", "",
                               "| ИОЛ | " + " | ".join(STAGES) + " |", "|---" * 9 + "|"])
            for lens in LENSES:
                self.lines.append(f"| {lens} | " + " | ".join(f"{v:g}" for v in rows[lens].stages) + " |")
            for lens, source in zip(LENSES, EXPECTED_SOURCES[name]):
                route = rows[lens]
                self.lines.extend(["", f"**{lens}**. {describe(route)}", ""])
                self.check("Источник R668", route.source, source)
            self.check("Голоса R616 для IOL0054", rows["IOL0054"].votes, 5)
            if name in self.audits:
                self.check("Направление IOL0054", rows["IOL0054"].side,
                           "LOW" if name == "A" else "HIGH")
                if name == "B":
                    r = rows["IOL0020"]
                    self.check("IOL0020, сохранение базы при HIGH",
                               (r.votes, r.side, r.source, r.stages[0], r.stages[1], r.stages[-1]),
                               (0, "HIGH", "baseline", 12, 12, 12))
                self.lines.extend(decision_lines(self.audits[name], rows, LENSES))
        if "A" in self.audits and "B" in self.audits:
            self.lines.extend(contrasts(self.audits["A"], self.audits["B"]))
        self.audits.clear()

    def compare(self, lens, before, after, label):
        r1 = self.routes(before, label + " до").get(lens)
        r2 = self.routes(after, label + " после").get(lens)
        if not (r1 and r2):
            return
        different = [s for s, x, y in zip(STAGES, r1.stages, r2.stages) if x != y]
        first = "R433 (сетка)" if r1.snapped != r2.snapped else next(iter(different), "нет")
        self.lines.extend(["", f"**{label}, {lens}**. Первое различие в дискретной силе "
                           f"среди проверенных этапов — {first}.",
                           f"- До. {describe(r1)}", f"- После. {describe(r2)}"])

    def ice(self):
        lenses = LENSES[:2]
        data = profile(self.a, lenses, self.predict, lambda eye: self.calculate(eye, repeat=True),
                       prefetch=self.prefetch if self.batch else None)
        self.boundaries = data.boundaries
        self.lines.extend(["A, осевая длина 22,73–23,73 мм. Шаг 0,05 мм, внутри ближайших "
                           "обнаруженных интервалов 0,01 мм. Узкие переходы между пробами "
                           "могут остаться незамеченными. Остальные поля постоянны.", "",
                           f"Отклонено проб — {len(data.rejected)}."])
        for x, exc in data.rejected.items():
            self.error(f"AL {x/100:g} мм. Проба отклонена.", exc)
        for lens in lenses:
            self.lines.extend(["", f"### {lens}", "", "| AL, мм | b | c | f | Δf от A |", "|---" * 5 + "|"])
            initial = powers(self.predict(self.a), lens)[2]
            for x, result in sorted(data.points.items()):
                b, c, f = powers(result, lens)
                self.lines.append(f"| {x/100:.2f} | {b:g} | {c:+g} | {f:g} | {f-initial:+g} |")
            for sign, side in ((-1, "Слева"), (1, "Справа")):
                edge = data.boundaries[lens, sign]
                if not edge:
                    self.lines.extend(["", f"{side} переход на проверенной сетке не подтверждён."])
                    continue
                x, y = edge
                fx, fy = (powers(data.points[p], lens)[2] for p in edge)
                label = (f"{side} {x/100:.2f} → {y/100:.2f} мм, {fx:g} → {fy:g} дптр, "
                         "обе точки повторно проверены")
                self.compare(lens, {**self.a, AL: float(x/100)}, {**self.a, AL: float(y/100)}, label)
        self.lines.append("")
        for x, expected in ((2323, 20.5), (2373, 18.5)):
            if x in data.points:
                self.check(f"IOL0020, AL {x/100} мм", powers(data.points[x], lenses[0])[2], expected)

    def geometry(self):
        for x, expected in ((30.5, 0), (31, 4), (33, -5)):
            eye = {**self.a, AL: x}
            label = f"A, AL {x} мм, IOL0020"
            self.check(label, powers(self.predict(eye), "IOL0020")[2], expected)
            row = self.routes(eye, label).get("IOL0020")
            if row:
                self.check("Флаг R681", row.gate681, x == 31)
                self.lines.append(f"- R668 → R681 → R714. {numbers((*row.stages[1:3], row.stages[-1]))}.")
                if x == 31:
                    self.check("Замена R681", row.stages[1:3], (-1, 4))

    def groups(self):
        self.lines.append("A → B. 16 комбинаций, среднее по 24 порядкам. Это сравнение двух "
                          "конкретных примеров. Смешанные входы служат программными пробами, "
                          "их физиологическая правдоподобность не установлена. "
                          "Биты маски справа налево соответствуют группам в порядке таблицы. "
                          "Единица означает замену группы A значениями B.")
        results = combinations(self.a, self.b, self.predict,
                               prefetch=self.prefetch if self.batch else None)
        identical = combinations(self.a, self.a, self.predict)
        for lens in ("IOL0054", "IOL0020"):
            phi, diff, err = shapley(results, lens)
            self.contributions[lens] = phi, diff
            zero = shapley(identical, lens)[0]
            self.lines.extend(["", f"### {lens}", "", "| Группа | b | c | f |", "|---" * 4 + "|"])
            for group, values in zip([*GROUPS, "Разница B − A"], [*phi, diff]):
                self.lines.append(f"| {group} | " + " | ".join(f"{v:+.6f}" for v in values) + " |")
            self.lines.extend(["", f"Максимальная невязка сумм {err:.3g} дптр. "
                               "Для каждой группы b + c = f в пределах 10⁻⁹ дптр.", ""])
            self.check("Максимальный модуль вклада A → A", max(abs(x) for row in zero for x in row), 0)
            if lens == "IOL0054":
                self.check("Разности b, c, f", diff, (-8.5, 5.5, -3))
            u, v, change = largest_step(results, lens)
            group = list(GROUPS)[(u ^ v).bit_length() - 1]
            self.compare(lens, hybrid(self.a, self.b, u), hybrid(self.a, self.b, v),
                         f"Максимальный скачок {u:04b} → {v:04b}, {group}, Δf {change:+g} дптр")

    def run(self):
        start = perf_counter()
        for step in (self.reference, self.controls, self.ice, self.geometry, self.groups):
            name = {"reference": "Проверка эталонов", "controls": "Маршруты A и B",
                    "ice": "Чувствительность ICE", "geometry": "Особая геометрия",
                    "groups": "Групповые значения Шепли"}[step.__name__]
            self.lines.extend(["", f"## {name}", ""])
            print(name, flush=True)
            if self.log:
                self.log.stage = name
            calls, count, t = self.core.calls, len(self.traces), perf_counter()
            try:
                with stage(self.metrics, name):
                    step()
            except Exception as exc:
                self.error(f"{name}. Этап не завершён.", exc)
                if step == self.reference:
                    break
            finally:
                self.lines.extend(["", f"Время {perf_counter()-t:.1f} с. Новых вызовов predict "
                                   f"{self.core.calls-calls}, трассировок {len(self.traces)-count}."])
                if self.metrics:
                    self.metrics.cache(name, self.cache, self.traces)
                timed(self.metrics, "Сборка и запись Markdown", self.save)

        routes = [r for rows in self.traces.values() for r in rows.values()]
        if routes:
            absent = sorted(set(SOURCES) - {r.source for r in routes})
            unchanged = sorted(set(STAGES[2:]) - {s for r in routes for s in r.changes})
            self.lines.extend(["", "## Покрытие по всем проверенным трассам", "",
                               "Не выбраны как итог R668 — " + (", ".join(absent) or "нет") + ".",
                               "Не изменили силу — " + (", ".join(unchanged) or "нет") + "."])
        self.lines.extend(["", f"**Завершено за {perf_counter()-start:.1f} с после загрузки. "
                           f"Вызовов predict {self.core.calls}, трассировок {len(self.traces)}, "
                           f"ошибок {len(self.errors)}.**"])
        timed(self.metrics, "Сборка и запись Markdown", self.save)
        return not self.errors
