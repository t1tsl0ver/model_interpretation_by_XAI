"""Объяснение для выбранной ИОЛ. Запуск через python -m examples.explain."""

import argparse
import json
import sys
from contextlib import nullcontext
from pathlib import Path

from examples.xai import reserve_report
from xai_app.diagnostics import Diagnostics, capture
from xai_app.iol import AL, Package, powers, validate_eye
from xai_app.parallel import add_workers, calculation_pool, configure
from xai_app.profiling import Profiler, stage
from xai_app.report import describe
from xai_app.single import EyeCalculation
from xai_app.trace import STAGES


def read_eye(source, package):
    if source in package.eyes:
        return package.eyes[source]
    data = json.loads(Path(source).read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict):
        raise ValueError("Ожидается объект JSON с 20 полями одного глаза")
    return data


def render(answer, eye):
    lines = [
        f"{answer.lens_id} — итог {answer.power_d:g} дптр, база {answer.baseline_power_d:g} дптр, "
        f"поправка {answer.power_d - answer.baseline_power_d:+g} дптр.",
        "Техническая проверка поведения программы на гипотетических примерах.",
    ]
    if answer.route is not None:
        lines.extend(["", "Трассировка, дптр", " → ".join(
            f"{s} {v:g}" for s, v in zip(STAGES, answer.route.stages)
        ), describe(answer.route)])
    if answer.ice is not None:
        data = answer.ice
        lines.extend(["", f"ICE по осевой длине от исходных {eye[AL]} мм в обе стороны "
                      "на 0,5 мм с шагом 0,05 мм и уточнением до 0,01 мм.",
                      "Между пробами возможны пропущенные переходы."])
        for sign, side in ((-1, "Уменьшение"), (1, "Увеличение")):
            edge = data.boundaries[sign]
            if edge is None:
                lines.append(f"{side} — на проверенных точках переход не подтверждён.")
            else:
                x, y = edge
                lines.append(f"{side} — {x} → {y} мм, {data.points[x][2]:g} → "
                             f"{data.points[y][2]:g} дптр. Обе точки проверены повторно.")
        for x, reason in data.rejected.items():
            lines.append(f"Проба {x} мм отклонена. {reason}")
    if answer.comparison is not None:
        comp = answer.comparison
        lines.extend(["", "Значения Шепли от примера сравнения к выбранному входу.",
                      "Группа | база | поправка | итог, дптр"])
        for group, values in [*comp.contributions.items(), ("Разница", comp.difference)]:
            lines.append(group + " | " + " | ".join(f"{n:+.6f}" for n in values))
    lines.extend(answer.limitations)
    lines.extend(f"Ошибка. {stage} — {error}" for stage, error in answer.errors.items())
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("eye", help="A, B или путь к JSON с 20 полями")
    parser.add_argument("lens_id", help="идентификатор ИОЛ из каталога")
    parser.add_argument("--compare", help="точка отсчёта Шепли, A, B или путь к JSON")
    parser.add_argument("--no-ice", action="store_true", help="пропустить поиск переходов ICE")
    parser.add_argument("--logs", action="store_true", help="вывести диагностику в терминал")
    parser.add_argument("--profile", action="store_true", help="сохранить профиль в reports/")
    add_workers(parser)
    args = parser.parse_args(argv)
    workers = configure(args.workers)
    log = Diagnostics() if args.logs else None
    metrics = Profiler() if args.profile else None
    try:
        with capture(log), metrics or nullcontext():
            with stage(metrics, "Чтение и проверка пакета"):
                package = Package.read()
            if log:
                log.stage = "Проверка входа"
            if args.lens_id not in package.grids:
                raise ValueError(f"Неизвестная ИОЛ {args.lens_id}")
            eye = read_eye(args.eye, package)
            validate_eye(eye)
            reference = read_eye(args.compare, package) if args.compare is not None else None
            print("Загрузка ядра и расчёт…", file=sys.stderr, flush=True)
            if log:
                log.stage = "Загрузка ядра"
            with stage(metrics, "Загрузка модели"):
                core = package.connect()
            case = EyeCalculation(core, eye, log=log, metrics=metrics)
            if not args.no_ice or reference is not None:
                power = powers(case.result, args.lens_id)[2]
                print(f"{args.lens_id} — {power:g} дптр. Проверяю объяснение, "
                      "это может занять несколько минут…", file=sys.stderr, flush=True)
            with calculation_pool(core, workers, log, metrics) as batch:
                answer = case.explain(args.lens_id, comparison=reference, ice=not args.no_ice,
                                      batch=batch)
            with stage(metrics, "Формирование отчёта"):
                result = render(answer, eye)
        print(result)
        if metrics:
            path = reserve_report(args.logs, profile=True, single=True)
            lines = ["# Объяснение одной ИОЛ",
                     f"ICE — {'нет' if args.no_ice else 'да'}, "
                     f"сравнение — {'да' if reference is not None else 'нет'}. "
                     f"Ошибок объяснения — {len(answer.errors)}.", *metrics.lines()]
            if log:
                lines.extend(log.lines())
            path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            print(f"Профиль — {path.resolve()}", file=sys.stderr)
    except Exception as exc:
        if log:
            log.error(exc)
        print(f"Расчёт не выполнен. {type(exc).__name__} {exc}", file=sys.stderr)
        return 2
    finally:
        if log:
            print("\n".join(log.lines()), file=sys.stderr)
    return 1 if answer.errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
