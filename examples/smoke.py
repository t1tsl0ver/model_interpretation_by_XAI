"""Искусственный пример связи этапов. Здесь нет медицинской модели или XAI."""

from xai_app import CoreResult, Explanation, ExplanationPipeline, QualityReport


class DemoCore:
    def predict_batch(self, cases):
        return [CoreResult({"demo_output": float(case["demo_input"]) * 2}) for case in cases]


class DemoExplainer:
    def explain(self, case, result, target_output, core):
        return Explanation(target_output, "demo_only", {"message": "Связь этапов работает"})


class DemoEvaluator:
    def evaluate(self, case_result, core, explainer):
        return QualityReport((), ("Метрики ещё не выбраны и не рассчитаны",))


def main():
    pipeline = ExplanationPipeline(DemoCore(), DemoExplainer(), DemoEvaluator(), "demo_output")
    result = pipeline.run({"demo_input": 2.0})
    print("Ответ:", result.core.outputs)
    print("Объяснение:", result.explanation.content)
    print("Проверка по запросу:", pipeline.evaluate(result).notes)


if __name__ == "__main__":
    main()
