"""Замеры одного запуска. В профиль не записываются входы или результаты."""

import os
import sys
from collections import Counter
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, is_dataclass
from threading import Event, Thread
from time import perf_counter, process_time


def _memory_reader():
    """Рабочий набор, его максимум за жизнь процесса и частная память Windows."""
    if sys.platform != "win32":
        return lambda: (0, 0, 0)
    import ctypes as c
    from ctypes.wintypes import DWORD, HANDLE, BOOL

    class Counters(c.Structure):
        _fields_ = [("cb", DWORD), ("faults", DWORD)] + [
            (field, c.c_size_t) for field in
            ("peak", "rss", "peak_paged", "paged", "peak_nonpaged", "nonpaged",
             "pagefile", "peak_pagefile", "private")]

    kernel = c.WinDLL("kernel32")
    kernel.GetCurrentProcess.restype = HANDLE
    handle = kernel.GetCurrentProcess()
    query = kernel.K32GetProcessMemoryInfo
    query.argtypes = [HANDLE, c.POINTER(Counters), DWORD]
    query.restype = BOOL

    def read():
        data = Counters(cb=c.sizeof(Counters))
        if not query(handle, c.byref(data), data.cb):
            return 0, 0, 0
        return data.rss, data.peak, data.private

    return read


def cache_bytes(*roots, seen=None):
    """Размер достижимых Python-объектов. Общие ссылки учитываем один раз."""
    if seen is None:
        seen = set()

    def size(obj):
        if id(obj) in seen:
            return 0
        seen.add(id(obj))
        total = sys.getsizeof(obj)
        if isinstance(obj, dict):
            total += sum(size(k) + size(v) for k, v in obj.items())
        elif isinstance(obj, (tuple, list, set, frozenset)):
            total += sum(map(size, obj))
        elif is_dataclass(obj) and hasattr(obj, "__dict__"):
            total += size(vars(obj))
        return total

    return sum(map(size, roots))


@dataclass
class Timing:
    count: int = 0
    wall: float = 0
    cpu: float = 0

    def add(self, start, cpu):
        self.wall += perf_counter() - start
        self.cpu += process_time() - cpu
        self.count += 1


def timed(metrics, label, fn, *args, **kwargs):
    if metrics is None:
        return fn(*args, **kwargs)
    key = metrics.current, label
    timing = metrics.operations.setdefault(key, Timing())
    start, cpu = perf_counter(), process_time()
    try:
        return fn(*args, **kwargs)
    finally:
        timing.add(start, cpu)


def stage(metrics, name):
    return metrics.stage(name) if metrics else nullcontext()


def _mib(value):
    return f"{value / 2**20:.2f}" if value else "н/д"


class Profiler:
    def __init__(self):
        self.read = _memory_reader()
        self.current = "Вне этапов"
        self.stages = []
        self.operations = {}
        self.hits = Counter()
        self.prefetched = set()
        self.parallel_calls = 0
        self.workers = {}
        self.caches = []
        self.stop = Event()
        self.peak = 0

    def __enter__(self):
        self.initial = self.read()
        self.start, self.cpu = perf_counter(), process_time()
        self.sampler = Thread(target=self._sample, daemon=True)
        self.sampler.start()
        return self

    def _sample(self):
        while not self.stop.wait(0.1):
            rss = self.read()[0]
            self.peak = max(self.peak, rss)

    def __exit__(self, *exc):
        self.stop.set()
        self.sampler.join()
        self.total = Timing()
        self.total.add(self.start, self.cpu)
        self.final = self.read()

    @contextmanager
    def stage(self, name):
        self.current = name
        before = self.peak = self.read()[0]
        start, cpu = perf_counter(), process_time()
        try:
            yield
        finally:
            timing = Timing()
            timing.add(start, cpu)
            after, _, private = self.read()
            self.stages.append((name, timing, before, max(after, self.peak), after, private))
            self.prefetched.clear()
            self.current = "Вне этапов"

    def cache(self, name, results, routes):
        seen = set()
        answers = cache_bytes(results, seen=seen)
        traces = cache_bytes(routes, seen=seen) if routes else 0
        self.caches.append((name, len(results), answers, traces,
                            self.hits[name, "predict"], self.hits[name, "trace"]))

    def cache_hit(self, key):
        # Первое чтение только что рассчитанной точки не сэкономило вызов.
        if key in self.prefetched:
            self.prefetched.remove(key)
        else:
            self.hits[self.current, "predict"] += 1

    def lines(self):
        lines = ["", "## Профиль производительности", "",
                 f"Python {sys.version.split()[0]}, логических процессоров {os.cpu_count()}. "
                 f"OMP_NUM_THREADS={os.getenv('OMP_NUM_THREADS')}, "
                 f"OPENBLAS_NUM_THREADS={os.getenv('OPENBLAS_NUM_THREADS')}.",
                 f"Весь запуск до вывода профиля — {self.total.wall:.3f} с, "
                 f"время CPU — {self.total.cpu:.3f} с.",
                 f"ОЗУ процесса (МиБ) до загрузки {_mib(self.initial[0])}, "
                 f"в конце {_mib(self.final[0])}, пик за жизнь процесса {_mib(self.final[1])}.",
                 "", "CPU / время — среднее число занятых логических процессоров. "
                 "ОЗУ — рабочий набор процесса. Пик этапа по замерам раз в 100 мс и на границах. "
                 "Частная память включает выделенные процессу страницы вне ОЗУ. Все объёмы в МиБ.",
                 "", "| Этап | Время, с | CPU, с | CPU / время | ОЗУ до | Пик этапа | ОЗУ после | Частная после |",
                 "|---|---:|---:|---:|---:|---:|---:|---:|"]
        if self.workers:
            cpu = self.total.cpu + sum(item[0] for item in self.workers.values())
            memory = self.final[1] + sum(item[1] for item in self.workers.values())
            lines[2:2] = [f"Процессов с ответами — {1+len(self.workers)}. "
                          f"CPU с дочерними процессами до их последних ответов — {cpu:.3f} с. "
                          f"Сумма пиков ОЗУ — {_mib(memory)} МиБ, общие страницы могут повторяться.",
                          "В таблицах ниже CPU и память относятся к основному процессу. "
                          f"В пакетах рассчитано {self.parallel_calls} вызовов predict.", ""]
        for name, t, *memory in self.stages:
            ratio = f"{t.cpu/t.wall:.2f}" if t.wall >= 0.1 else "—"
            lines.append(f"| {name} | {t.wall:.3f} | {t.cpu:.3f} | {ratio} | "
                         + " | ".join(map(_mib, memory)) + " |")
        lines.extend(["", "### Операции внутри этапов", "",
                      "Повторы ICE идут в обход кеша и считаются отдельно от обычных predict. "
                      "Замеры операций входят во время соответствующих этапов.",
                      "", "| Этап | Операция | Вызовы | Всего, с | CPU, с | Среднее, мс |",
                      "|---|---|---:|---:|---:|---:|"])
        for (name, op), t in self.operations.items():
            lines.append(f"| {name} | {op} | {t.count} | {t.wall:.4f} | {t.cpu:.4f} | "
                         f"{1000*t.wall/t.count:.2f} |")
        totals = Counter()
        for (_, op), t in self.operations.items():
            totals[op] += t.count
        lines.extend(["", f"Всего predict — {totals['predict'] + totals['Повтор ICE'] + self.parallel_calls}, "
                      f"из них проверок ICE — {totals['Повтор ICE']}. "
                      f"Трассировок — {totals['Трассировка']}.",
                      "", "### Кеш текущего расчёта", "",
                      "Оценка Python-объектов ответов и трасс без повторного учёта общих ссылок. "
                      "Один вход содержит результат сразу для всех 18 ИОЛ. "
                      "Попадания указаны за этап, размеры — на конец этапа.",
                      "", "| После этапа | Входов | Ответы, МиБ | Трассы, МиБ | Попадания predict | Попадания трасс |",
                      "|---|---:|---:|---:|---:|---:|"])
        for name, count, answers, traces, hits, reused in self.caches:
            lines.append(f"| {name} | {count} | {answers / 2**20:.3f} | "
                         f"{traces / 2**20:.3f} | {hits} | {reused} |")
        return lines
