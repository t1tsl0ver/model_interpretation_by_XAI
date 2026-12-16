"""Запуск из корня проекта через python -m examples.xai."""

import argparse
import sys
from contextlib import nullcontext
from datetime import datetime
from itertools import count
from pathlib import Path

from xai_app.diagnostics import Diagnostics, capture
from xai_app.iol import Package
from xai_app.parallel import add_workers, calculation_pool, configure
from xai_app.profiling import Profiler, stage
from xai_app.report import Study


def reserve_report(logs, directory=Path("reports"), *, profile=False, single=False, benchmark=False):
    directory.mkdir(parents=True, exist_ok=True)
    stem = datetime.now().strftime("xai_%H%M_%d_%m_%Y")
    stem += ("_single" if single else "") + ("_logs" if logs else "") + ("_profile" if profile else "")
    if benchmark:
        stem += "_benchmark"
    for n in count(1):
        path = directory / (stem + (f"_{n}" if n > 1 else "") + ".md")
        try:
            path.touch(exist_ok=False)
        except FileExistsError:
            continue
        return path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs", action="store_true", help="добавить диагностику в отчёт")
    parser.add_argument("--profile", action="store_true", help="измерить время, CPU, память и кеш")
    add_workers(parser)
    args = parser.parse_args(argv)
    workers = configure(args.workers)
    log = Diagnostics() if args.logs else None
    metrics = Profiler() if args.profile else None
    try:
        path = reserve_report(args.logs, profile=args.profile)
    except OSError as exc:
        print(f"Не удалось создать отчёт. {exc}", file=sys.stderr)
        return 2
    print("Проверка SHA-256 и загрузка ядра…", flush=True)
    study = None
    try:
        with capture(log), metrics or nullcontext():
            with stage(metrics, "Чтение и проверка пакета"):
                package = Package.read()
            with stage(metrics, "Загрузка модели"):
                core = package.connect()
            with calculation_pool(core, workers, log, metrics) as batch:
                study = Study(package, core, path, log=log, metrics=metrics, batch=batch)
                ok = study.run()
        if metrics:
            with path.open("a", encoding="utf-8") as file:
                print("\n".join(metrics.lines()), file=file)
    except (Exception, KeyboardInterrupt) as exc:
        print(f"Расчёт прерван. {type(exc).__name__} {exc}", file=sys.stderr)
        if log:
            log.error(exc)
        try:
            if study:
                study.lines.extend(["", "**Расчёт прерван. Отчёт неполный.**"])
                if metrics:
                    study.lines.extend(metrics.lines())
                study.save()
            else:
                lines = ["# Не удалось загрузить ядро", *(log.lines() if log else [])]
                if metrics:
                    lines.extend(metrics.lines())
                path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        except OSError as error:
            print(f"Не удалось сохранить отчёт. {error}", file=sys.stderr)
            return 2
        print(f"Неполный отчёт — {path.resolve()}")
        return 2
    print(f"Отчёт — {path.resolve()}")
    for error in study.errors:
        print(error, file=sys.stderr)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
