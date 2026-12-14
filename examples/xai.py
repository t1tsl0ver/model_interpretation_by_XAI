"""Запуск из корня проекта через python -m examples.xai."""

import os
import sys
import warnings
from collections import Counter
from pathlib import Path

from xai_app.iol import Package
from xai_app.report import Study


def main():
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    path = Path("reports/xai.md")
    print("Проверка SHA-256 и загрузка ядра…", flush=True)
    counts = Counter()

    def count_warning(message, category, *args, **kwargs):
        counts[category.__name__] += 1

    with warnings.catch_warnings():
        warnings.showwarning = count_warning
        package = Package.read()
        study = Study(package, package.connect(), path)
        ok = study.run()
    if counts:
        study.lines.extend(["", "Предупреждения библиотек за время запуска по типам"])
        study.lines.extend(f"- {name} — {n}" for name, n in counts.items())
        study.save()
    print(f"Отчёт — {path.resolve()}")
    for error in study.errors:
        print(error, file=sys.stderr)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
