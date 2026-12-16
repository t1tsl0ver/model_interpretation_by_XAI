"""Вычисления эксперимента на публичном интерфейсе ядра."""

from dataclasses import dataclass
from decimal import Decimal
from itertools import pairwise, permutations
from math import fsum

from .iol import AL, FIELDS, GROUPS, powers


@dataclass
class Profile:
    points: dict
    boundaries: dict
    rejected: dict


def profile(eye, lenses, predict, repeat, *, prefetch=None):
    """Поиск по сетке в сотых долях мм, без предположения о монотонности."""
    # Шаг задаётся в сотых мм, но само измерение может быть точнее.
    origin = Decimal(str(eye[AL])) * 100
    points, rejected = {}, {}

    def at(x):
        return {**eye, AL: float(x / 100)}

    def prepare(grid):
        if prefetch:
            inputs = {x: at(x) for x in grid if x not in points and x not in rejected}
            failed = prefetch(inputs.values())
            if failed:
                for x, probe in inputs.items():
                    key = tuple(probe[k] for k in FIELDS)
                    if key in failed:
                        rejected[x] = failed[key]

    def sample(x):
        if x not in points and x not in rejected:
            try:
                points[x] = predict(at(x))
            except Exception as exc:
                rejected[x] = exc.with_traceback(None)

    def nearest(grid, lens):
        for a, b in pairwise(grid):
            if a not in points or b not in points:
                continue
            if powers(points[a], lens)[2] != powers(points[b], lens)[2]:
                return a, b
        return None

    edges = {}
    checked = set()
    prepare(origin + delta for delta in range(-50, 51, 5))
    for sign in (-1, 1):
        coarse = [origin + sign * i for i in range(0, 51, 5)]
        for x in coarse:
            sample(x)
        for lens in lenses:
            bracket = nearest(coarse, lens)
            edge = None
            if bracket:
                width = int(abs(bracket[1] - bracket[0]))
                fine = [bracket[0] + sign * i for i in range(width + 1)]
                prepare(fine)
                for x in fine:
                    sample(x)
                edge = nearest(fine, lens)
                for x in edge or ():
                    if x not in checked:
                        again = repeat(at(x))
                        if again.outputs["by_id"] != points[x].outputs["by_id"]:
                            raise ValueError(f"Повторный ответ не совпал при AL {x/100}")
                        checked.add(x)
            edges[lens, sign] = edge
    return Profile(points, edges, rejected)


def hybrid(a, b, mask):
    eye = dict(a)
    for i, fields in enumerate(GROUPS.values()):
        if mask & (1 << i):
            eye.update({key: b[key] for key in fields})
    return eye


def combinations(a, b, predict, *, prefetch=None):
    results = {}
    if prefetch:
        failed = prefetch(hybrid(a, b, mask) for mask in range(1 << len(GROUPS)))
        if failed:
            raise next(iter(failed.values()))
    for mask in range(1 << len(GROUPS)):
        try:
            results[mask] = predict(hybrid(a, b, mask))
        except Exception as exc:
            raise ValueError(f"Комбинация {mask:04b} отклонена, разложение отменено. {exc}") from exc
    return results


def shapley(results, lens):
    """Точное среднее по всем порядкам ввода четырёх групп, отдельно для b, c, f."""
    n = len(GROUPS)
    if set(results) != set(range(1 << n)):
        raise ValueError("Для точного расчёта нужны все комбинации")
    values = {mask: powers(result, lens) for mask, result in results.items()}
    terms = [[] for _ in GROUPS]
    for order in permutations(range(n)):
        mask = 0
        for i in order:
            new = mask | (1 << i)
            terms[i].append(tuple(y - x for x, y in zip(values[mask], values[new])))
            mask = new
    phi = [tuple(fsum(col) / len(rows) for col in zip(*rows)) for rows in terms]
    delta = tuple(y - x for x, y in zip(values[0], values[(1 << n) - 1]))
    residual = max(abs(fsum(col) - d) for col, d in zip(zip(*phi), delta))
    if residual > 1e-9 or any(abs(b + c - f) > 1e-9 for b, c, f in phi):
        raise ValueError("Нарушена аддитивность вкладов")
    return phi, delta, residual


def largest_step(results, lens):
    """Максимальное изменение f при добавлении ровно одной группы."""
    def delta(edge):
        a, b = edge
        return powers(results[b], lens)[2] - powers(results[a], lens)[2]

    edges = ((m, m | (1 << i)) for m in results for i in range(len(GROUPS))
             if not m & (1 << i))
    edge = max(edges, key=lambda pair: abs(delta(pair)))
    return *edge, delta(edge)
