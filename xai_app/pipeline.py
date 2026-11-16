"""Управление этапами без привязки к интерфейсу и конкретному файлу модели."""

from dataclasses import dataclass
from typing import Mapping

from .contracts import (
    CaseResult,
    CoreAdapter,
    Explainer,
    InputCase,
    QualityEvaluator,
    QualityReport,
)


class StageError(RuntimeError):
    """Ошибка с указанием этапа конвейера; исходная причина хранится в __cause__."""

    def __init__(self, stage: str, message: str) -> None:
        self.stage = stage
        super().__init__(f"{stage}: {message}")


@dataclass
class ExplanationPipeline:
    core: CoreAdapter
    explainer: Explainer
    evaluator: QualityEvaluator
    target_output: str

    def run(self, case: InputCase) -> CaseResult:
        if not isinstance(case, Mapping) or not case:
            raise StageError("input", "ожидается непустой набор входных полей")

        try:
            predictions = list(self.core.predict_batch([case]))
            if len(predictions) != 1:
                raise ValueError(f"ожидался один результат, получено {len(predictions)}")
            core_result = predictions[0]
            if self.target_output not in core_result.outputs:
                raise ValueError(f"в ответе нет поля {self.target_output!r}")
        except Exception as exc:
            raise StageError("core", str(exc)) from exc

        try:
            explanation = self.explainer.explain(
                case, core_result, self.target_output, self.core
            )
            if explanation.target_output != self.target_output:
                raise ValueError("объяснение относится к другому выходу ядра")
        except Exception as exc:
            raise StageError("explanation", str(exc)) from exc

        return CaseResult(case, core_result, explanation)

    def evaluate(self, case_result: CaseResult) -> QualityReport:
        try:
            return self.evaluator.evaluate(case_result, self.core, self.explainer)
        except Exception as exc:
            raise StageError("quality", str(exc)) from exc
