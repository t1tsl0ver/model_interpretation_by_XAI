"""Искусственный пример связи этапов. Здесь нет медицинской модели или XAI."""

from xai_app import CoreResult, Explanation, ExplanationPipeline, QualityReport
from .synthetic_case import RAW_FIELD_NAMES, SYNTHETIC_CASE


class DemoCore:
    def predict_batch(self, cases):
        results = []
        for case in cases:
            if set(case) != RAW_FIELD_NAMES:
                raise ValueError("набор полей отличается от синтетического примера")
            results.append(CoreResult({"demo_field_count": len(case)}))
        return results


class DemoExplainer:
    def explain(self, case, result, target_output, core):
        return Explanation(target_output, "demo_only", {"message": "Связь этапов работает"})


class DemoEvaluator:
    def evaluate(self, case_result, core, explainer):
        return QualityReport((), ("Метрики ещё не выбраны и не рассчитаны",))


def main():
    pipeline = ExplanationPipeline(
        DemoCore(), DemoExplainer(), DemoEvaluator(), "demo_field_count"
    )
    result = pipeline.run(SYNTHETIC_CASE)
    print("Ответ:", result.core.outputs)
    print("Объяснение:", result.explanation.content)
    print("Проверка по запросу:", pipeline.evaluate(result).notes)


if __name__ == "__main__":
    main()
