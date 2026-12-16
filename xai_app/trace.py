"""Внутренние шаги только для проверенной сборки. Публичный расчёт независим."""

from dataclasses import dataclass
from math import isclose, isfinite, isinf

from .decision import audit_decision
from .iol import powers

STAGES = ("R482", "R668", "R681", "R684", "R701", "R703", "R704", "R714")
SOURCES = ("baseline", "public_family_support", "low_side_disagreement",
           "high_side_disagreement", "strong_low_support", "anterior_boundary_override")


@dataclass(frozen=True)
class Route:
    continuous: float
    snapped: float
    base31: bool
    votes: int
    blocked: bool
    support: bool
    high: float
    side: str
    depth: tuple
    optics: tuple
    choices: tuple
    stages: tuple
    gate681: bool
    ridge: float | None = None

    @property
    def source(self):
        return self.choices[-1][0]

    @property
    def changes(self):
        return [s for s, a, b in zip(STAGES[1:], self.stages, self.stages[1:]) if a != b]


def read_route(row, gate):
    """Проверить приоритеты R668 независимо от готового названия источника."""
    stages = tuple(float(row[s + "_power_d"]) for s in STAGES)
    optics = tuple(float(row[key + "_power_d"]) for key in
                   ("native_k_minimax", "hoffer_dual_k_tk", "absolute_minimax", "robust_lower"))
    depth = tuple(float(row["r665_globalq_lgbm_" + key + "_d"])
                  for key in ("continuous", "nearest", "one_step_lower"))
    votes, blocked = int(row["policy_votes"]), bool(row["r507_final_flag"])
    high = float(row["r667_side_prob_high_operational"])
    if not 0 <= high <= 1:
        raise ValueError("Недопустимая вероятность HIGH")
    if not all(isfinite(x) for x in (*stages, row["r433_continuous_d"], row["r433_power_d"])):
        raise ValueError("Неконечное значение на обязательном этапе расчёта")
    side = "HIGH" if high >= 0.5 else "LOW"
    disagree = votes >= 3 and not blocked
    if disagree != bool(row["r616"]) or side != row["r665_side_operational"]:
        raise ValueError("Расхождение флага R616 или стороны R665")
    support = bool(row["r609"])
    active = (True, support, disagree and side == "LOW", disagree and side == "HIGH",
              row["strong_low_support"], row["boundary_override"])
    candidates = (stages[0], optics[0], optics[0], depth[-1], optics[0],
                  float(row["r667_ridge_candidate_d_operational"]))
    choices = tuple((name, value) for name, value, used in zip(SOURCES, candidates, active) if used)
    # Неактивная ветвь может не предоставить кандидата. Бесконечность недопустима.
    if (any(map(isinf, (*depth, *optics, candidates[-1])))
            or any(not isfinite(x) for _, x in choices)
            or (active[3] and not all(map(isfinite, depth)))):
        raise ValueError("Некорректная сила кандидата R668")
    if choices[-1] != (row["combined_power_source"], stages[1]):
        raise ValueError("Не совпал источник или кандидат R668")
    return Route(float(row["r433_continuous_d"]), float(row["r433_power_d"]),
                 bool(row["base31"]), votes, blocked, support, high, side, depth,
                 optics, choices, stages, bool(gate), candidates[-1])


def trace(model, eye, public, *, details=False):
    from iol_recommendation import BiometryInput
    from iol_pipeline.r679 import rebuild_anchorfree_gate

    backend = model._model._model._backend
    rows = backend._candidate_rows(BiometryInput(**eye))
    state, _ = backend._estimate_baseline(rows)
    support = backend._evaluate_support(rows, state)
    votes = backend._disagreement.predict(backend._disagreement_artifact, support)
    combined = backend._combine_power_candidates(support.copy())
    gate = rebuild_anchorfree_gate(combined, prediction_column="r433_continuous_d")
    combined = combined.copy()
    combined["trace_gate681"] = gate["r681_gate_anchorfree"].to_numpy(bool)
    state = backend._apply_geometric_routes(combined)
    final = backend._final.predict(backend._final_artifact, state)
    for frame, field in ((final, "R714_power_d"), (votes, "policy_votes")):
        state = state.merge(frame[["cohort_case_uid", field]], on="cohort_case_uid",
                            validate="one_to_one")
    indexed = state.set_index("iol_model_id", verify_integrity=True)
    if set(indexed.index) != set(public.outputs["by_id"]):
        raise ValueError("Состав ИОЛ трассы отличается от predict")
    routes = {}
    for lens, row in indexed.iterrows():
        route = read_route(row, row["trace_gate681"])
        b, _, f = powers(public, lens)
        if (route.stages[0], route.stages[-1]) != (b, f):
            raise ValueError(f"{lens} R482/R714 расходятся с predict")
        routes[lens] = route
    extra = []
    if details:
        extra.extend(audit_decision(backend, rows, support, routes))
        for explain, frame in ((explain_base, rows), (explain_depth, support)):
            try:
                extra.extend(explain(backend, frame, routes))
            except Exception as exc:
                extra.append((f"Ошибка {explain.__name__}.", exc))
    return routes, extra


def explain_base(backend, rows, routes):
    from iol_pipeline.r433_operational_probe import documented_representation
    import numpy as np

    base = backend._base_artifact
    x, _, _, anchor = documented_representation(rows)
    i, = np.flatnonzero(rows.iol_model_id.eq("IOL0020"))
    values = base.specialist_preprocessor.transform(x.iloc[[i]])[0]
    reg = base.specialist_model
    k = 1336 / rows.al_mm.iloc[i]
    terms = (k * anchor[i], k * reg.intercept_, (k * values * reg.coef_).sum())
    if not isclose(sum(terms), routes["IOL0020"].continuous, abs_tol=1e-10, rel_tol=0):
        raise ValueError("Не восстановлена непрерывная R433")
    return [f"IOL0020, R433 в дптр. Опора {terms[0]:.8f}, свободный член {terms[1]:+.8f}, "
            f"признаки {terms[2]:+.8f}. Сумма {sum(terms):.8f} совпала с расчётом."]


def explain_depth(backend, support, routes):
    """Tree SHAP только для реально выбранного R665 HIGH на контрольной ИОЛ."""
    import numpy as np
    from iol_pipeline.r665_globalq import _REFERENCE

    lens = "IOL0054"
    if routes[lens].source != "high_side_disagreement":
        return ["IOL0054, R665 HIGH не выбран. Разложение его выхода пропущено."]
    art = backend._global_depth_artifact
    data, _ = backend._global_depth._prepare(
        support.drop(columns=["iol_power_d", "root_class", "outer_fold"], errors="ignore"))
    cols = [*art.numeric_columns, *_REFERENCE.CATS]
    matrix = art.preprocessor.transform(data[cols])
    i, = np.flatnonzero(data.iol_model_id.eq(lens))
    booster = art.high_model.booster_
    phi = booster.predict(matrix, pred_contrib=True)
    phi = phi.toarray() if hasattr(phi, "toarray") else np.asarray(phi)
    raw = booster.predict(matrix, raw_score=True)
    np.testing.assert_allclose(phi.sum(axis=1), raw, atol=1e-10, rtol=0)
    pmin = data.lattice_min_power_d.iloc[i]
    span = data.lattice_max_power_d.iloc[i] - pmin
    np.testing.assert_allclose(pmin + span * raw[i], routes[lens].depth[0], atol=1e-9, rtol=0)
    names = art.preprocessor.get_feature_names_out()
    top = np.argsort(-np.abs(phi[i, :-1]))[:5]
    factors = ", ".join(f"{names[j]} {phi[i,j]:+.6f}" for j in top)
    return [f"IOL0054, Tree SHAP для R665 HIGH. В шкале регрессора q базовый член "
            f"{phi[i,-1]:.6f}, все вклады {phi[i,:-1].sum():+.6f}, сумма {raw[i]:.6f}. "
            f"Проверены сумма и преобразование q в непрерывную силу до округления. "
            f"Пять наибольших по модулю вкладов в q — {factors}. Это производные "
            "признаки внутренней модели. К итоговой силе их напрямую прибавлять нельзя."]
