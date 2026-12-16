"""Сравнение параллельных расчётов на контрольных входах A и B."""

import argparse
import hashlib
import json
import os
import sys
from contextlib import nullcontext
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from examples.xai import reserve_report
from xai_app.diagnostics import Diagnostics, capture
from xai_app.iol import Package, powers
from xai_app.parallel import ParallelBatch, limit_cpus
from xai_app.profiling import Profiler
from xai_app.report import Study


MODES = {"serial": "Последовательно", "native": "Библиотеки",
         "threads": "Потоки", "processes": "Процессы"}
CONFIGS = [("serial", 1)] + [(mode, n) for n in (2, 3, 4)
                            for mode in ("native", "threads", "processes")]


def checks(study):
    """Сравниваем исходные числа до округления для Markdown."""
    def digest(value):
        data = json.dumps(value, sort_keys=True, allow_nan=False).encode()
        return hashlib.sha256(data).hexdigest()

    return {
        "силы": digest([(key, [(lens, powers(result, lens)) for lens in sorted(study.package.grids)])
                         for key, result in sorted(study.cache.items())]),
        "маршруты": digest([(key, {lens: (route.stages, route.source) for lens, route in rows.items()})
                             for key, rows in sorted(study.traces.items())]),
        "границы ICE": digest([(key, list(map(str, edge)) if edge else None)
                               for key, edge in sorted(study.boundaries.items())]),
        "вклады Шепли": digest(study.contributions),
        "predict": study.core.calls,
        "трассы": len(study.traces),
    }


def measure(mode, n, directory, load=Package.read, **study_options):
    cpus = limit_cpus()
    if len(cpus) < n:
        raise ValueError("Недостаточно доступных логических процессоров")
    threads = str(n if mode == "native" else 1)
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = threads
    log = Diagnostics()
    with capture(log), Profiler() as metrics:
        package = load()
        core = package.connect()
        pool = ParallelBatch(core, mode, n, load) if mode in ("threads", "processes") else nullcontext()
        with pool as batch:
            study = Study(package, core, directory / "study.md", metrics=metrics, batch=batch,
                          **study_options)
            if not study.run():
                for error in study.errors:
                    print(error, file=sys.stderr)
                raise ValueError("Не пройдены проверки контрольного эксперимента")
    stages = {name: timing.wall for name, timing, *_ in metrics.stages}
    usage = batch.usage if batch else {}
    from threadpoolctl import threadpool_info
    limits = sorted({f"{item['internal_api']}={item['num_threads']}"
                     for item in threadpool_info()})
    return dict(cpus=cpus, checks=checks(study), wall=metrics.total.wall,
                limits=limits,
                cpu=metrics.total.cpu + sum(cpu for cpu, _ in usage.values()),
                memory=(metrics.final[1] + sum(peak for _, peak in usage.values())) / 2**20,
                ice=stages["Чувствительность ICE"], groups=stages["Групповые значения Шепли"],
                runtime=sum(v for (_, kind, _, _), v in log.counts.items() if kind == "RuntimeWarning"))


def _child(mode, n, directory, options):
    try:
        result = measure(mode, n, directory, **options)
    except Exception as exc:
        print(f"{type(exc).__name__} {exc}", file=sys.stderr, flush=True)
        result = {"error": "Ошибка расчёта"}
    (directory / "result.json").write_text(json.dumps(result), encoding="utf-8")


def isolated(mode, n, **options):
    # Чистый интерпретатор для установки лимитов до загрузки численных библиотек.
    with TemporaryDirectory() as tmp:
        directory = Path(tmp)
        child = get_context("spawn").Process(target=_child, args=(mode, n, directory, options))
        child.start()
        child.join()
        if child.exitcode:
            return {"error": f"Код завершения {child.exitcode}"}
        return json.loads((directory / "result.json").read_text(encoding="utf-8"))


def report(rows, finished):
    base = rows[0][1]
    lines = ["# Сравнение параллельных расчётов", "",
             f"Python {sys.version.split()[0]}. Логические процессоры {base.get('cpus', [])}. "
             "Входы A и B, все 18 ИОЛ, ICE ±0,5 мм с шагом 0,05 и уточнением 0,01 мм. "
             "Контрольные повторы и трассировки сохранены.",
             "", "Время включает загрузку модели, запуск и остановку пула. "
             "Память — сумма пиков рабочих наборов процессов, включая общие страницы. "
             "Это верхняя оценка. CPU дочерних процессов измерен до последнего ответа.",
             "RW — RuntimeWarning в основном процессе.",
             "", "| Режим | N | Всего, с | ICE, с | Шепли, с | CPU / время | МиБ | predict | Трассы | RW | Ускорение | Проверки |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    valid = []
    for (mode, n), r in rows:
        label = MODES[mode]
        if "error" in r:
            lines.append(f"| {label} | {n} | — | — | — | — | — | — | — | — | — | {r['error']} |")
            continue
        different = [k for k, v in base["checks"].items() if r["checks"].get(k) != v]
        if r["cpus"] != base["cpus"]:
            different.append("маска CPU")
        status = "Расхождение — " + ", ".join(different) if different else "ОК"
        speed = "—" if different else f"{base['wall']/r['wall']:.2f}×"
        lines.append(f"| {label} | {n} | {r['wall']:.2f} | {r['ice']:.2f} | {r['groups']:.2f} | "
                     f"{r['cpu']/r['wall']:.2f} | {r['memory']:.1f} | {r['checks']['predict']} | "
                     f"{r['checks']['трассы']} | {r['runtime']} | {speed} | {status} |")
        if not different:
            valid.append((r["wall"], r["memory"], label, n))
    lines.extend(["", "ОК означает совпадение обеих сил, этапов и источников решений, "
                  "границ ICE, вкладов Шепли и числа вызовов с последовательным запуском."])
    lines.extend(["", "### Лимиты библиотек в основном процессе", "",
                  "Снимок после расчёта. Фактическая загрузка показана в столбце CPU / время.", ""])
    for (mode, n), r in rows:
        if "limits" in r:
            lines.append(f"- {MODES[mode]}, N={n} — {', '.join(r['limits']) or 'нет данных'}")
    if "error" in base:
        lines.extend(["", "Остановлено. Последовательная проверка не пройдена."])
    elif not finished:
        lines.extend(["", "Сравнение ещё не завершено."])
    elif valid:
        wall, memory, label, n = min(valid)
        lines.extend(["", f"Минимальное время среди прошедших проверку — **{label}, N={n}**, "
                      f"{wall:.2f} с, {memory:.1f} МиБ. Один замер на режим."])
    return "\n".join(lines) + "\n"


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    path = reserve_report(False, benchmark=True)
    print(f"Отчёт — {path.resolve()}", flush=True)
    rows = []
    start = perf_counter()
    for i, (mode, n) in enumerate(CONFIGS, 1):
        print(f"\n[{i}/{len(CONFIGS)}] {MODES[mode]}, N={n}", flush=True)
        result = isolated(mode, n)
        rows.append(((mode, n), result))
        text = report(rows, i == len(CONFIGS))
        path.write_text(text, encoding="utf-8")
        if "error" in result:
            print(result["error"], file=sys.stderr)
            if mode == "serial":
                return 2
        else:
            print(f"Время {result['wall']:.1f} с, память до {result['memory']:.1f} МиБ, "
                  f"RuntimeWarning в основном процессе — {result['runtime']}", flush=True)
    print(f"Завершено за {perf_counter()-start:.1f} с. {text.splitlines()[-1]}")
    return int(any("error" in row or row["checks"] != rows[0][1]["checks"]
                   or row["cpus"] != rows[0][1]["cpus"] for _, row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
