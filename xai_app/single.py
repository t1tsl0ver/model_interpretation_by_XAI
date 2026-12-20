"""Расчёт одного глаза и объяснение выбранного результата без привязки к окну."""

from dataclasses import dataclass, field
from functools import partial

from .contracts import CoreResult
from .experiments import combinations, profile, shapley
from .iol import FIELDS, GROUPS, IOLAdapter, powers, validate_eye
from .profiling import stage, timed
from .trace import Route, trace


@dataclass(frozen=True)
class Sensitivity:
    # Ключи и границы в мм. Значения — база, поправка и итог в дптр.
    points: dict[float, tuple[float, float, float]]
    boundaries: dict[int, tuple[float, float] | None]
    rejected: dict[float, str]


@dataclass(frozen=True)
class Comparison:
    contributions: dict[str, tuple[float, float, float]]
    difference: tuple[float, float, float]
    residual: float


@dataclass
class LensExplanation:
    lens_id: str
    baseline_power_d: float
    power_d: float
    route: Route | None = None
    ice: Sensitivity | None = None
    comparison: Comparison | None = None
    limitations: list[str] = field(default_factory=list)
    errors: dict[str, str] = field(default_factory=dict)


def _sensitivity(eye, lens_id, predict, repeat, log=None, prefetch=None):
    data = profile(eye, [lens_id], predict, repeat, prefetch=prefetch)
    if log:
        for exc in data.rejected.values():
            log.error(exc)
    boundaries = {}
    for sign in (-1, 1):
        edge = data.boundaries[lens_id, sign]
        boundaries[sign] = None if edge is None else (float(edge[0]/100), float(edge[1]/100))
    return Sensitivity(
        {float(x/100): powers(result, lens_id) for x, result in sorted(data.points.items())},
        boundaries,
        {float(x/100): f"{type(exc).__name__} {exc}" for x, exc in data.rejected.items()},
    )


def _compare(reference, eye, lens_id, predict, prefetch=None):
    validate_eye(reference)
    results = combinations(reference, eye, predict, prefetch=prefetch)
    phi, delta, residual = shapley(results, lens_id)
    return Comparison(dict(zip(GROUPS, phi)), delta, residual)


class EyeCalculation:
    """Снимок входа и ответ для всех ИОЛ. При смене глаза нужен новый расчёт."""

    def __init__(self, core: IOLAdapter, eye, *, log=None, metrics=None):
        self._core = core
        self._log = log
        self._metrics = metrics
        if log:
            log.stage = "Расчёт ИОЛ"
        self._eye = dict(eye)
        self._cache = {}
        self._routes = None
        with stage(metrics, "Расчёт ИОЛ"):
            self.result = self._predict(self._eye)
        if metrics:
            metrics.cache("Расчёт ИОЛ", self._cache, self._routes)

    def _predict(self, eye) -> CoreResult:
        validate_eye(eye)
        key = tuple(eye[k] for k in FIELDS)
        if key not in self._cache:
            self._cache[key] = timed(self._metrics, "predict", self._core.predict, eye)
        elif self._metrics:
            self._metrics.cache_hit(key)
        return self._cache[key]

    def _repeat(self, eye):
        return timed(self._metrics, "Повтор ICE", self._core.predict, eye)

    def explain(self, lens_id: str, *, comparison=None, ice=True, batch=None,
                progress=None) -> LensExplanation:
        baseline, _, power = powers(self.result, lens_id)
        answer = LensExplanation(lens_id, baseline, power)
        log = self._log
        metrics = self._metrics
        prepare = partial(batch.prefetch, self._cache) if batch else None
        if progress:
            progress("Проверка этапов решения")
        if log:
            log.stage = "Трассировка"
        try:
            with stage(metrics, "Трассировка"):
                if self._routes is None:
                    self._routes, _ = timed(metrics, "Трассировка", trace,
                                            self._core.model, self._eye, self.result)
                elif metrics:
                    metrics.hits[metrics.current, "trace"] += 1
                answer.route = self._routes[lens_id]
        except Exception as exc:
            if log:
                log.error(exc)
            answer.errors["Трассировка"] = f"{type(exc).__name__} {exc}"
        if metrics:
            metrics.cache("Трассировка", self._cache, self._routes)

        if ice:
            if progress:
                progress("Проверка чувствительности к осевой длине (ICE)")
            if log:
                log.stage = "Чувствительность ICE"
            try:
                with stage(metrics, "Чувствительность ICE"):
                    answer.ice = _sensitivity(self._eye, lens_id, self._predict, self._repeat, log, prepare)
                if answer.ice.rejected:
                    answer.errors["ICE"] = f"Отклонено проб — {len(answer.ice.rejected)}"
            except Exception as exc:
                if log:
                    log.error(exc)
                answer.errors["ICE"] = f"{type(exc).__name__} {exc}"
            if metrics:
                metrics.cache("Чувствительность ICE", self._cache, self._routes)
        else:
            answer.limitations.append("Проверка ICE отключена.")

        if comparison is None:
            answer.limitations.append("Значения Шепли не рассчитаны без примера сравнения.")
        else:
            if progress:
                progress("Расчёт вкладов Шепли")
            if log:
                log.stage = "Значения Шепли"
            try:
                with stage(metrics, "Значения Шепли"):
                    answer.comparison = _compare(comparison, self._eye, lens_id, self._predict, prepare)
            except Exception as exc:
                if log:
                    log.error(exc)
                answer.errors["Значения Шепли"] = f"{type(exc).__name__} {exc}"
            if metrics:
                metrics.cache("Значения Шепли", self._cache, self._routes)
        return answer
