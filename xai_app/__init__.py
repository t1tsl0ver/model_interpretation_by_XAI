"""Каркас конвейера для объяснения результата внешнего ядра."""

from .contracts import CaseResult, CoreResult, Explanation, MetricResult, QualityReport
from .pipeline import ExplanationPipeline, StageError

__all__ = [
    "CaseResult",
    "CoreResult",
    "Explanation",
    "ExplanationPipeline",
    "MetricResult",
    "QualityReport",
    "StageError",
]
