"""Договоры между этапами. Смысл полей ядра уточняется по примеру автора."""

from dataclasses import dataclass, field
from typing import Mapping, Protocol, Sequence


InputCase = Mapping[str, object]


@dataclass(frozen=True)
class CoreResult:
    # Ключи и единицы измерения определит фактический контракт ядра.
    outputs: Mapping[str, object]
    # Заполняется лишь если ядро действительно возвращает промежуточные сведения.
    details: Mapping[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class Explanation:
    target_output: str
    method: str
    # Форма содержимого зависит от выбранного метода XAI.
    content: Mapping[str, object]


@dataclass(frozen=True)
class MetricResult:
    name: str
    value: float
    description: str
    reference: str | None = None


@dataclass(frozen=True)
class QualityReport:
    metrics: tuple[MetricResult, ...]
    notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class CaseResult:
    input_case: InputCase
    core: CoreResult
    explanation: Explanation


class CoreAdapter(Protocol):
    """Одна точка доступа к текущему внешнему ядру, включая пакетный расчёт."""

    def predict_batch(self, cases: Sequence[InputCase]) -> Sequence[CoreResult]: ...


class Explainer(Protocol):
    """Объясняет указанный выход полного ядра для одного случая."""

    def explain(
        self,
        case: InputCase,
        result: CoreResult,
        target_output: str,
        core: CoreAdapter,
    ) -> Explanation: ...


class QualityEvaluator(Protocol):
    """Запускается отдельно, когда пользователь просит проверить объяснение."""

    def evaluate(
        self,
        case_result: CaseResult,
        core: CoreAdapter,
        explainer: Explainer,
    ) -> QualityReport: ...
