"""Независимые пробы ICE и Шепли. Кеш остаётся в основном процессе."""

import ctypes
import os
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import nullcontext
from multiprocessing import get_context
from time import process_time

from .diagnostics import Diagnostics, capture, _ROUTINE
from .iol import FIELDS, IOLAdapter, Package
from .profiling import _memory_reader, timed


def add_workers(parser):
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=4,
                        help="всего процессов для ICE и Шепли (по умолчанию 4, 1 — последовательно)")


def configure(workers):
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"
    return min(workers, len(limit_cpus()))


def calculation_pool(core, workers, log=None, metrics=None):
    if workers == 1:
        return nullcontext()
    return ParallelBatch(core, "processes", workers, log=log, metrics=metrics)


def limit_cpus():
    """Ограничить текущий процесс четырьмя логическими процессорами."""
    if sys.platform == "win32":
        from ctypes.wintypes import BOOL, HANDLE
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = HANDLE
        handle = kernel.GetCurrentProcess()
        mask_type = ctypes.c_size_t
        query = kernel.GetProcessAffinityMask
        query.argtypes = [HANDLE, ctypes.POINTER(mask_type), ctypes.POINTER(mask_type)]
        query.restype = BOOL
        assign = kernel.SetProcessAffinityMask
        assign.argtypes = [HANDLE, mask_type]
        assign.restype = BOOL
        current, system = mask_type(), mask_type()
        if not query(handle, ctypes.byref(current), ctypes.byref(system)):
            raise ctypes.WinError(ctypes.get_last_error())
        allowed = [i for i in range(current.value.bit_length()) if current.value & (1 << i)]
    else:
        allowed = sorted(os.sched_getaffinity(0))
    # Одинаковая маска для всех вариантов и их дочерних процессов.
    selected = allowed[::max(1, len(allowed) // 4)][:4]
    if sys.platform == "win32":
        if not assign(handle, sum(1 << i for i in selected)):
            raise ctypes.WinError(ctypes.get_last_error())
    else:
        os.sched_setaffinity(0, selected)
    return selected


def _init_worker(load):
    import warnings
    global _adapter, _memory
    limit_cpus()
    for prefix in _ROUTINE:
        warnings.filterwarnings("ignore", message=prefix)
    _memory = _memory_reader()
    _adapter = load().connect()


def _predict_point(adapter, eye):
    try:
        return adapter.predict(eye)
    except Exception as exc:
        # Ошибка одной пробы ICE не отменяет остальные точки. Не передаём traceback в пул.
        return RuntimeError(f"{type(exc).__name__} {exc}")


def _process_predict(eye, stage, number):
    log = Diagnostics() if stage else None
    if log:
        log.stage, log.call = stage, f"predict {number}"
    with capture(log) if log else nullcontext():
        result = _predict_point(_adapter, eye)
    return result, os.getpid(), process_time(), _memory()[1], log


class ParallelBatch:
    """Модель общая у потоков, своя у каждого процесса. Один пул на весь опыт."""

    def __init__(self, core, mode, workers, load=Package.read, *, log=None, metrics=None):
        if mode not in ("threads", "processes") or workers not in (2, 3, 4):
            raise ValueError("Ожидаются 2–4 потока или процесса")
        self.core, self.mode, self.workers = core, mode, workers
        self.usage = {}
        self.load = load
        self.log, self.metrics = log, metrics

    def __enter__(self):
        if self.mode == "threads":
            self.pool = ThreadPoolExecutor(max_workers=self.workers)
        else:
            # Основной процесс тоже считает, поэтому для N исполнителей нужно N−1 копий.
            self.pool = ProcessPoolExecutor(max_workers=self.workers - 1,
                                            mp_context=get_context("spawn"),
                                            initializer=_init_worker, initargs=(self.load,))
        return self

    def __exit__(self, *exc):
        self.pool.shutdown(wait=True, cancel_futures=True)

    def _local(self, eye):
        # Отдельный счётчик адаптера на вызов. Сама модель у потоков общая.
        return _predict_point(IOLAdapter(self.core.model, self.core.grids), eye)

    def prefetch(self, cache, eyes):
        pending = {}
        for eye in eyes:
            key = tuple(eye[k] for k in FIELDS)
            if key not in cache:
                pending[key] = eye
        if not pending:
            return {}
        results = timed(self.metrics, "Пакет predict", self, list(pending.values()))
        failed = {}
        for key, result in zip(pending, results, strict=True):
            if isinstance(result, Exception):
                failed[key] = result
            else:
                cache[key] = result
        if self.metrics:
            self.metrics.prefetched.update(pending.keys() - failed.keys())
            self.metrics.parallel_calls += len(pending)
            self.metrics.workers.update(self.usage)
        return failed

    def _local_numbered(self, eye, number):
        if not self.log:
            return self._local(eye)
        previous = self.log.call
        self.log.call = f"predict {number}"
        try:
            return self._local(eye)
        finally:
            self.log.call = previous

    def __call__(self, eyes):
        if self.mode == "threads":
            results = list(self.pool.map(self._local, eyes))
        else:
            start = self.core.calls + 1
            stage = self.log.stage if self.log else None
            futures = {i: self.pool.submit(_process_predict, eye, stage, start + i)
                       for i, eye in enumerate(eyes) if i % self.workers}
            results = [None if i in futures else self._local_numbered(eye, start + i)
                       for i, eye in enumerate(eyes)]
            for i, future in futures.items():
                result, pid, cpu, peak, log = future.result()
                if log:
                    self.log.counts.update(log.counts)
                    for key, calls in log.runtime_calls.items():
                        self.log.runtime_calls[key].update(calls)
                results[i] = result
                prev = self.usage.get(pid, (0, 0))
                self.usage[pid] = max(cpu, prev[0]), max(peak, prev[1])
        self.core.calls += len(results)
        return results
