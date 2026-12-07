"""Monitoring engine: CPU and RAM sampled in a background thread.

CPU is the system-wide CPU load (all cores, 0-100).  RAM is the sum of the
resident memory (RSS) of this process and of every child process (the worker
processes), so it covers the whole experiment.  RSS counts memory shared between
processes once per process, so the multi-core and distributed numbers are an
upper bound.  Samples are taken every ``interval`` seconds, so a peak shorter
than one interval can be missed.
"""
from __future__ import annotations

import threading
import time

import psutil


class ResourceMonitor:
    def __init__(self, t0: float, interval: float = 0.25):
        self.t0, self.interval = t0, interval
        self.samples: list[dict] = []
        self._me = psutil.Process()
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def _ram_mb(self) -> float:
        total = 0
        try:
            procs = [self._me] + self._me.children(recursive=True)
        except psutil.Error:
            procs = [self._me]
        for pr in procs:
            try:
                total += pr.memory_info().rss
            except psutil.Error:  # process ended between listing and reading
                pass
        return total / 2**20

    def _sample(self, cpu) -> None:
        s = {"t": time.time() - self.t0, "cpu": cpu, "ram_mb": self._ram_mb()}
        with self._lock:
            self.samples.append(s)

    def _loop(self) -> None:
        while not self._stop.wait(self.interval):
            self._sample(psutil.cpu_percent(interval=None))

    def start(self) -> "ResourceMonitor":
        psutil.cpu_percent(interval=None)  # the first call only sets the reference
        self._sample(None)
        self._thread.start()
        return self

    def latest(self) -> dict:
        with self._lock:
            last = self.samples[-1] if self.samples else {}
            cpus = [s["cpu"] for s in reversed(self.samples) if s["cpu"] is not None]
        return {"cpu": cpus[0] if cpus else None, "ram_mb": last.get("ram_mb")}

    def stop(self) -> dict:
        self._stop.set()
        self._thread.join(timeout=2)
        self._sample(psutil.cpu_percent(interval=None))
        with self._lock:
            samples = list(self.samples)
        cpu = [s["cpu"] for s in samples if s["cpu"] is not None]
        return {
            "samples": samples,
            "cpu_avg": sum(cpu) / len(cpu) if cpu else None,
            "cpu_peak": max(cpu) if cpu else None,
            "ram_peak_mb": max(s["ram_mb"] for s in samples),
        }
