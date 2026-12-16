"""Подробности решений в исследовательском отчёте на искусственных входах."""

from math import fsum, isfinite

from .decision import vote_result


_LABELS = {
    "al_mm": "Осевая длина", "acd": "Глубина передней камеры", "lt": "Толщина хрусталика",
    "wtw": "Диаметр роговицы WTW", "cct_mm": "Центральная толщина роговицы",
    "al_wtw": "Отношение AL/WTW", "acd_al": "Отношение ACD/AL", "lt_al": "Отношение LT/AL",
    "wtw_al": "Отношение WTW/AL", "cct_al": "Отношение CCT/AL",
    "Pc": "Оптический расчёт при E = CCT", "Pa": "Оптический расчёт при E = ACD",
    "Pp": "Оптический расчёт при E = ACD + LT",
    "gap_low": "Разность Pa − Pc", "gap_high": "Разность Pp − Pa",
    "G0_score": "Геометрический индекс G0", "Mpost": "Нормированная разность Pp − Pc",
    "n": "Число допустимых корней", "ant": "Число корней перед хрусталиком",
    "native": "Число корней в пределах хрусталика", "post": "Число корней за хрусталиком",
    "ant_frac": "Доля передних корней", "native_frac": "Доля корней внутри хрусталика",
    "post_frac": "Доля задних корней", "near0": "Расстояние до границы η = 0",
    "near1": "Расстояние до границы η = 1", "lattice_min_power_d": "Минимум сетки ИОЛ",
    "lattice_max_power_d": "Максимум сетки ИОЛ", "lattice_n": "Число сил в сетке ИОЛ",
    "lattice_span": "Ширина диапазона сил ИОЛ", "constant_value": "Константа ИОЛ",
    "refractive_index": "Показатель преломления ИОЛ", "optic_diameter_mm": "Диаметр оптики",
    "overall_diameter_mm": "Полный диаметр ИОЛ", "haptic_vault_mm": "Высота гаптики",
    "external_hoffer_pacd_mm": "Константа Hoffer pACD", "cylinder_d": "Цилиндр ИОЛ",
}
for prefix, surface in (("k", "передняя"), ("tk", "суммарная"), ("pk", "задняя")):
    _LABELS[prefix + "mean"] = f"Средняя кератометрия ({surface})"
    _LABELS[prefix + "ast"] = f"Модуль разности меридианов ({surface})"
    for angle in (0, 45):
        _LABELS[f"{prefix}_j{angle}"] = f"Компонента J{angle} ({surface})"
    for func in ("cos", "sin"):
        _LABELS[prefix + "rel_" + func] = f"{func} удвоенной разности осей {prefix.upper()} и K"


def feature(name):
    key = name.removeprefix("num__").removeprefix("cat__").removeprefix("registry__")
    key = key.removeprefix("top_")
    for field, title in (("iol_model_id", "Модель ИОЛ"), ("equation_id", "Уравнение"),
                         ("family", "Семейство"), ("placement", "Положение ИОЛ"),
                         ("material", "Материал"), ("is_toric", "Торическая ИОЛ")):
        if key.startswith(field + "_"):
            return f"{title} = {key[len(field)+1:]}"
    if key in ("Pc_q", "Pa_q", "Pp_q"):
        return f"{key[:2]} в шкале q"
    if key in ("q50", "q75", "q90", "q100"):
        return f"Квантиль η ({key[1:]}%)"
    return _LABELS.get(key, key).replace("|", "∣")


def _rank(terms, sign, limit=5):
    selected = sorted(((name, x) for name, x in terms.items() if sign*x > 0),
                      key=lambda pair: -abs(pair[1]))[:limit]
    return ", ".join(f"{feature(name)} {x:+.6g}" for name, x in selected) or "нет"


def _power(value):
    return f"{value:g}" if value is not None and isfinite(value) else "нет кандидата"


def _choice(route):
    active = route.votes >= 3 and not route.blocked
    names = {"baseline": "база R482", "public_family_support": "оптика по R609",
             "low_side_disagreement": "оптика по LOW", "high_side_disagreement": "R665 по HIGH",
             "strong_low_support": "оптика по правилу сильной поддержки LOW",
             "anterior_boundary_override": "Ridge R667 по граничному правилу"}
    chain = " → ".join(f"{names[source]} ({value:g})" for source, value in route.choices)
    if route.blocked:
        reason = "R507 блокирует применение R616 независимо от числа голосов."
    elif not active:
        reason = f"Голосов меньше трёх. Направление {route.side} не активирует замену по R616."
    else:
        reason = ("R507 не блокирует R616. Достаточно голосов. "
                  + ("HIGH даёт приоритет R665." if route.side == "HIGH" else
                     "LOW даёт приоритет оптической альтернативе."))
    base, selected = route.stages[:2]
    return (f"**R668.** {route.votes}/5, {route.side}. {reason} "
            f"Кандидаты, дптр — оптика {_power(route.optics[0])}, R665 {_power(route.depth[-1])}, "
            f"Ridge R667 {_power(route.ridge)}. Порядок применения правил — {chain}. "
            f"Выбрано {selected:g} дптр (Δ от базы {selected-base:+g}). "
            f"После последующих правил R714 — {route.stages[-1]:g} дптр.")


def _direction(direction):
    d = direction
    total = fsum(d.terms.values())
    return [f"**R667 · Tree SHAP.** База {d.base:+.8f}, сумма вкладов {total:+.8f}, "
            f"raw_score {d.raw:+.8f}. Невязка {abs(d.base+total-d.raw):.2g}. "
            f"P(HIGH) = {d.probability:.6f}. Запас к 0,5 равен {d.probability-0.5:+.6f}.",
            "", f"- В сторону HIGH — {_rank(d.terms, 1)}.",
            f"- В сторону LOW — {_rank(d.terms, -1)}.", "",
            "<details><summary>Все ненулевые вклады в raw_score</summary>", "",
            "| Признак | Столбец классификатора | Tree SHAP |", "|---|---|---:|",
            *[f"| {feature(name)} | `{name}` | {v:+.9g} |"
              for name, v in sorted(d.terms.items(), key=lambda item: -abs(item[1])) if v],
            "", "</details>"]


def _pair_details(index, pair):
    terms = sorted(pair.terms(), key=lambda row: -abs(row[-1]))
    delta = {term[0]: term[-1] for term in terms}
    base = pair.intercept - pair.tree_base
    total = fsum(delta.values())
    return [f"<details><summary>Пара {index} · L − T = {pair.gap:+.8f} q</summary>", "",
            f"Свободный член L {pair.intercept:+.9g}, база дерева {pair.tree_base:+.9g}. "
            f"Разность баз {base:+.9g}, сумма разностей признаков {total:+.9g}. "
            f"Невязка {abs(pair.gap-base-total):.2g} q.", "",
            f"- Увеличивают L − T — {_rank(delta, 1, 3)}.",
            f"- Уменьшают L − T — {_rank(delta, -1, 3)}.", "",
            "| Признак | z | β | βz линейной | SHAP дерева | βz − SHAP |",
            "|---|---:|---:|---:|---:|---:|",
            *[f"| {feature(name)} | {z:.6g} | {coef:+.6g} | {linear:+.8g} | {tree:+.8g} | {diff:+.8g} |"
              for name, z, coef, linear, tree, diff in terms if linear or tree], "", "</details>", ""]


def _groups(groups, route, deep):
    votes, flag = vote_result(groups, route.blocked)
    lines = [f"**R616.** Восстановлено {votes}/5. Блокировка R507 — {int(route.blocked)}. "
             f"Итоговый флаг — {int(flag)}. Совпало с ядром.", "",
             "| Группа (fold) | Минимальный запас q | Пары без превышения | Голос |",
             "|---|---:|---|---|"]
    for i, group in enumerate(groups, 1):
        failed = ", ".join(map(str, group.failed)) or "нет"
        lines.append(f"| {i} ({group.fold}) | {group.margin:+.8g} | {failed} | "
                     f"{'нет' if group.failed else 'да'} |")
    lines.extend(["", "<details><summary>Все 20 сравнений R616</summary>", "",
                  "| Группа.пара | L | T | Модуль L − T | Порог | Запас | Строго выше |",
                  "|---|---:|---:|---:|---:|---:|---|"])
    details = []
    for i, group in enumerate(groups, 1):
        for j, pair in enumerate(group.pairs, 1):
            index = f"{i}.{j}"
            lines.append(f"| {index} | {pair.linear:.9g} | {pair.tree:.9g} | {abs(pair.gap):.9g} "
                         f"| {pair.threshold:.9g} | {pair.margin:+.9g} | {'да' if pair.passed else 'нет'} |")
            if deep:
                details.extend(_pair_details(index, pair))
    lines.extend(["", "</details>", ""])
    if deep:
        lines.extend(["<details><summary>Почему расходятся прогнозы каждой пары</summary>", "",
                      *details, "</details>", ""])
    return lines


def decision_lines(audit, routes, focus):
    order = list(dict.fromkeys([*focus, *sorted(routes)]))
    lines = ["", "#### Как принято решение по каждой ИОЛ", "",
             "В столбце «Группы» 1 означает голос, 0 — отказ. «Пар» показывает число "
             "строгих превышений среди 20 сравнений. Для R616 важна группировка этих превышений.",
             "", "| ИОЛ | Группы | Пар | Голоса | R507 | P(HIGH) | Ветвь | Источник R668 | База | R668 | Δ | R714 |",
             "|---|---|---:|---:|---:|---:|---|---|---:|---:|---:|---:|"]
    for lens in order:
        r = routes[lens]
        base, selected = r.stages[:2]
        groups = audit.groups[lens] if audit.groups else ()
        bits = "".join("0" if g.failed else "1" for g in groups) or "н/д"
        count = sum(4-len(g.failed) for g in groups) if groups else "н/д"
        lines.append(f"| {lens} | `{bits}` | {count} | {r.votes}/5 | {int(r.blocked)} | "
                     f"{r.high:.6f} | {r.side} | {r.source} | {base:g} | {selected:g} | "
                     f"{selected-base:+g} | {r.stages[-1]:g} |")
    lines.extend(["", "Силы в дптр. Δ = R668 − база. Ниже для каждой линзы раскрываются "
             "детали решения. Для трёх контрольных ИОЛ доступны слагаемые всех пар.", "",
             "R616 сопоставляет линейный прогноз L и LightGBM T. Оба в шкале "
             "q = (сила − минимум сетки) / (максимум − минимум). "
             "Запас = модуль L − T минус порог конкретной пары из модели. "
             "Для голоса нужны четыре положительных запаса. Равенство не проходит. "
             "У каждой группы один голос, независимо от величины превышения.", "",
             "В разборе пары z — стандартизованный признак после заполнения пропусков "
             "или индикатор категории. L = свободный член + Σβz, T = база дерева + ΣTree SHAP. "
             "Базы разные. Разность слагаемых объясняет знаковую разность L − T. "
             "При L < T отрицательные слагаемые направлены в сторону наблюдаемого разрыва. "
             "Это не SHAP модуля разности и не причинный эффект измерения. "
             "Строки с двумя нулевыми вкладами опущены. η — положение оптического корня "
             "относительно хрусталика в единицах его толщины.", "",
             "R667 вычисляет P(HIGH) = 1 / (1 + exp(−raw_score)). При P ≥ 0,5 выбирается HIGH. "
             "Вклады относятся к raw_score классификатора. Вероятность характеризует направление "
             "и не измеряет уверенность в итоговой силе. Суммы проверяются до округления.", ""])
    for lens in order:
        route = routes[lens]
        lines.extend([f"<details><summary>{lens} · {route.votes}/5 · {route.side} · "
                      f"R668 {route.stages[1]:g} дптр</summary>", "", _choice(route), ""])
        if audit.directions:
            lines.extend(_direction(audit.directions[lens]))
        else:
            lines.append("**R667. Объяснение направления недостоверно.**")
        lines.append("")
        if audit.groups:
            lines.extend(_groups(audit.groups[lens], route, lens in focus))
        else:
            lines.append("**R616. Детализация голосов недостоверна.**")
        lines.extend(["", "</details>", ""])
    return lines


def _change(first, second):
    if first.keys() != second.keys():
        raise ValueError("Разные признаки сравниваемых моделей")
    return {name: second[name] - first[name] for name in first}


def _side_change(before, after):
    delta = _change(before.terms, after.terms)
    return [f"P(HIGH) {before.probability:.6f} → {after.probability:.6f}. "
            f"Изменение raw_score {after.raw-before.raw:+.8g}, из него изменение базы "
            f"{after.base-before.base:+.8g}, сумма изменений вкладов {fsum(delta.values()):+.8g}.",
            "", f"- Наибольший сдвиг к HIGH — {_rank(delta, 1)}.",
            f"- Наибольший сдвиг к LOW — {_rank(delta, -1)}.", ""]


def contrasts(a, b):
    lines = ["", "### Сравнение решений R616 и R667", ""]
    if a.directions and b.directions:
        lines.extend(["#### IOL0054 · переход от A к B", "",
                      *_side_change(a.directions["IOL0054"], b.directions["IOL0054"])])
    if b.directions:
        lines.extend(["#### B · от IOL0020 к IOL0054 при одинаковой биометрии", "",
                      *_side_change(b.directions["IOL0020"], b.directions["IOL0054"])])
    if b.groups:
        lines.extend(["**Почему различается голосование на B.** В каждой группе выбрана пара "
                      "с наименьшим запасом у IOL0020. Для IOL0054 взята эта же пара с тем же порогом. "
                      "Последний столбец показывает наибольшее изменение слагаемого βz − SHAP "
                      "в знаковой разности L − T. Остальные слагаемые тоже участвуют.", "",
                      "| Пара | Запас IOL0020 | Запас IOL0054 | Δ(L − T) | Наибольший сдвиг, q |",
                      "|---|---:|---:|---:|---|"])
        for i, (left, right) in enumerate(zip(b.groups["IOL0020"], b.groups["IOL0054"], strict=True), 1):
            j, first = min(enumerate(left.pairs), key=lambda item: item[1].margin)
            second = right.pairs[j]
            delta = _change({r[0]: r[-1] for r in first.terms()},
                            {r[0]: r[-1] for r in second.terms()})
            name, value = max(delta.items(), key=lambda item: abs(item[1]))
            largest = f"{feature(name)} {value:+.7g}" if value else "нет"
            lines.append(f"| {i}.{j+1} | {first.margin:+.7g} | {second.margin:+.7g} | "
                         f"{second.gap-first.gap:+.7g} | {largest} |")
        left, right = (sum(not group.failed for group in b.groups[lens])
                       for lens in ("IOL0020", "IOL0054"))
        lines.extend(["", f"На B у IOL0020 {left}/5 голосов, у IOL0054 {right}/5. "
                      "При HIGH для замены базы по правилу расхождения нужны ещё минимум три "
                      "голоса и отсутствие блокировки R507. Сам расчёт кандидата R665 "
                      "не означает, что R668 его выберет."])
    return lines
