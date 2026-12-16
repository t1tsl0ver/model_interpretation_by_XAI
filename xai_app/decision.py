"""Проверка внутренних решений R616 и R667 для контрольных трасс A и B."""

from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class Pair:
    linear: float
    tree: float
    threshold: float
    intercept: float
    tree_base: float
    names: tuple
    values: tuple
    coefficients: tuple
    shap: tuple

    @property
    def gap(self):
        return self.linear - self.tree

    @property
    def margin(self):
        return abs(self.gap) - self.threshold

    @property
    def passed(self):
        return self.margin > 0

    def terms(self):
        """Разность двух разложений на одной матрице, со знаком L − T."""
        for name, z, beta, phi in zip(self.names, self.values, self.coefficients, self.shap, strict=True):
            yield name, z, beta, beta * z, phi, beta * z - phi


@dataclass(frozen=True)
class Group:
    fold: int
    pairs: tuple[Pair, ...]

    @property
    def failed(self):
        return tuple(i for i, pair in enumerate(self.pairs, 1) if not pair.passed)

    @property
    def margin(self):
        return min(pair.margin for pair in self.pairs)


@dataclass(frozen=True)
class Direction:
    base: float
    raw: float
    probability: float
    terms: dict[str, float]


@dataclass
class DecisionAudit:
    groups: dict[str, tuple[Group, ...]] | None = None
    directions: dict[str, Direction] | None = None


def vote_result(groups, blocked):
    if len(groups) != 5 or any(len(group.pairs) != 4 for group in groups):
        raise ValueError("Для R616 нужны пять групп по четыре пары")
    votes = sum(not group.failed for group in groups)
    return votes, votes >= 3 and not blocked


def _check(actual, expected, label):
    import numpy as np

    a, b = np.asarray(actual), np.asarray(expected)
    if (a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all()
            or not np.allclose(a, b, atol=1e-10, rtol=0)):
        raise ValueError(label)


def _matrix(preprocessor, data):
    import numpy as np

    # В каждой обученной паре свой набор индикаторов категорий и пропущенных столбцов.
    columns = list(preprocessor.feature_names_in_)
    matrix = preprocessor.transform(data[columns])
    if hasattr(matrix, "toarray"):
        matrix = matrix.toarray()
    names = tuple(map(str, preprocessor.get_feature_names_out()))
    if (matrix.shape != (len(data), len(names)) or len(set(names)) != len(names)
            or not np.isfinite(matrix).all()):
        raise ValueError("Некорректная матрица признаков")
    return matrix, names


def _tree(booster, matrix):
    import numpy as np

    raw = np.asarray(booster.predict(matrix, raw_score=True))
    phi = booster.predict(matrix, pred_contrib=True)
    phi = phi.toarray() if hasattr(phi, "toarray") else np.asarray(phi)
    if phi.shape != (len(matrix), matrix.shape[1] + 1):
        raise ValueError("Неверная размерность Tree SHAP")
    _check(phi.sum(axis=1), raw, "Tree SHAP не восстановил raw_score")
    return raw, phi


def explain_view(view, data):
    import numpy as np

    matrix, names = _matrix(view.preprocessor, data)
    reg = view.linear_model
    beta = np.asarray(reg.coef_)
    intercept = float(reg.intercept_)
    threshold = float(view.threshold)
    if beta.shape != (len(names),) or not isfinite(threshold) or threshold < 0:
        raise ValueError("Некорректные коэффициенты или порог R616")
    linear = np.asarray(reg.predict(matrix))
    terms = matrix * beta
    _check(intercept + terms.sum(axis=1), linear, "Не восстановлен линейный прогноз R616")
    booster = view.tree_model.booster_
    raw, phi = _tree(booster, matrix)
    tree = np.asarray(booster.predict(matrix))
    _check(raw, tree, "Разные шкалы Tree SHAP и прогноза R616")
    _check(intercept - phi[:, -1] + (terms - phi[:, :-1]).sum(axis=1), linear - tree,
           "Не восстановлена разность прогнозов R616")
    coefficients = tuple(map(float, beta))
    return [Pair(float(linear[i]), float(tree[i]), threshold, intercept, float(phi[i, -1]),
                 names, tuple(map(float, matrix[i])), coefficients, tuple(map(float, phi[i, :-1])))
            for i in range(len(data))]


def _lenses(data, routes):
    ids = list(data["iol_model_id"])
    if len(ids) != len(routes) or set(ids) != set(routes):
        raise ValueError("Состав ИОЛ в диагностике отличается от трассы")
    return ids


def explain_votes(backend, support, routes):
    data = backend._disagreement._prepare(support, include_target=False)
    ids = _lenses(data, routes)
    policies = backend._disagreement_artifact.policies
    if len(policies) != 5 or len({p.outer_fold for p in policies}) != 5:
        raise ValueError("Изменился состав групп R616")
    groups = {lens: [] for lens in ids}
    for policy in policies:
        pairs = [explain_view(view, data) for view in policy.views]
        for i, lens in enumerate(ids):
            groups[lens].append(Group(int(policy.outer_fold), tuple(pair[i] for pair in pairs)))
    for i, lens in enumerate(ids):
        route = routes[lens]
        row = data.iloc[i]
        blocked = bool(row["r507_final_flag"])
        votes, flag = vote_result(groups[lens], blocked)
        if (blocked != route.blocked or votes != route.votes or flag != bool(row["r616p_flag"])
                or flag != bool(row["r616"])):
            raise ValueError("Не совпали голоса или итоговый флаг R616")
    return {lens: tuple(items) for lens, items in groups.items()}


def explain_directions(backend, candidates, routes):
    from scipy.special import expit

    artifact = backend._late_specialist_artifact
    if list(artifact.side_model.classes_) != [0, 1]:
        raise ValueError("Неизвестный порядок классов R667")
    clean = candidates.drop(columns=["iol_power_d", "root_class", "outer_fold"], errors="ignore")
    data = backend._late_specialist._feature_frame(clean)
    ids = _lenses(data, routes)
    matrix, names = _matrix(artifact.side_preprocessor, data)
    raw, phi = _tree(artifact.side_model.booster_, matrix)
    probability = expit(raw)
    _check(probability, [routes[lens].high for lens in ids], "Вероятность HIGH расходится с R667")
    directions = {}
    for i, lens in enumerate(ids):
        if ("HIGH" if probability[i] >= 0.5 else "LOW") != routes[lens].side:
            raise ValueError("Выбранная сторона R667 расходится с трассой")
        directions[lens] = Direction(float(phi[i, -1]), float(raw[i]), float(probability[i]),
                                     dict(zip(names, map(float, phi[i, :-1]), strict=True)))
    return directions


def audit_decision(backend, candidates, support, routes):
    """Сбой одной диагностики не отменяет другую или уже сверенные силы."""
    audit = DecisionAudit()
    errors = []
    try:
        audit.groups = explain_votes(backend, support, routes)
    except Exception as exc:
        errors.append(("R616. Детализация голосов недостоверна.", exc))
    try:
        sides = support.set_index("iol_model_id", verify_integrity=True)["r667_side_operational"]
        if any(sides.at[lens] != route.side for lens, route in routes.items()):
            raise ValueError("Разные стороны R667 и R665")
        audit.directions = explain_directions(backend, candidates, routes)
    except Exception as exc:
        errors.append(("R667. Объяснение направления недостоверно.", exc))
    return [audit, *errors]
