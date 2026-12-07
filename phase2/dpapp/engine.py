"""Computational engine: one entry point, three execution modes."""
from __future__ import annotations

import time

from .analysis import worker_stats
from .modes import iter_distributed, iter_multicore, iter_sequential
from .monitor import ResourceMonitor
from .montecarlo import Accumulator, Portfolio, make_plan, tail_sizes

MODES = {
    "sequential": iter_sequential,
    "multicore": iter_multicore,
    "distributed": iter_distributed,
}


def run(mode: str, n_sims: int, n_workers: int = 1, chunk_size: int = 100_000,
        scheduling: str = "dynamic", seed: int = 12345,
        portfolio: Portfolio | None = None, progress_cb=None, stop_event=None,
        dask_client=None, plan_style: str = "uniform", balancing: str = "none",
        inject_failure: float | None = None, status_cb=None,
        monitor_interval: float = 0.25) -> dict:
    """Run one Monte Carlo experiment and return a result dictionary.

    scheduling      "static" (assign chunks to workers first) or
                    "dynamic" (a free worker takes the next chunk)
    balancing       "none" or "lpt" (largest chunks first / greedy assignment)
    plan_style      "uniform" chunks or "skewed" (very different sizes)
    inject_failure  None, or a fraction (e.g. 0.3): kill one worker process after
                    that fraction of the chunks finished (fault-tolerance demo;
                    distributed + dynamic, or multicore + static)
    progress_cb(done, total)   after every finished chunk
    status_cb(snapshot)        about every 0.2 s: the data of the Live Monitor
                               (elapsed, completed, failed, total, workers, cpu,
                               ram_mb, events, ...) and once more when finished
    stop_event                 threading/multiprocessing Event; set it to stop

    Result keys
        status        "ok" | "stopped" | "failed"
        stats         the statistics (None unless status == "ok")
        total_time    seconds, everything included (pool/cluster start-up too)
        startup_time  seconds spent creating the workers
        merge_time    seconds spent combining the partial results
        tasks         one record per chunk: task_id, worker, n, start, end,
                      duration (seconds since the run started)
        events        what happened: failure_injected, worker_lost, recovered ...
        worker_stats  per-worker busy time and the load-balance summary
        resources     CPU/RAM samples, cpu_avg, cpu_peak, ram_peak_mb
        returned_mb   data sent back by the workers (communication volume)
        completed / failed   number of chunks
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {sorted(MODES)}")
    if n_workers < 1:
        raise ValueError("n_workers must be >= 1")
    if scheduling not in ("static", "dynamic"):
        raise ValueError("scheduling must be 'static' or 'dynamic'")
    if inject_failure is not None and not 0 < inject_failure < 1:
        raise ValueError("inject_failure must be a fraction between 0 and 1")
    if inject_failure and mode == "sequential":
        raise ValueError("there is no worker to kill in sequential mode")
    p = portfolio or Portfolio()
    plan = make_plan(n_sims, chunk_size, plan_style)
    acc = Accumulator(p, n_sims, len(plan))
    k_tail = tail_sizes(p, n_sims)[2]

    t0 = time.time()
    monitor = ResourceMonitor(t0, monitor_interval).start()
    t_ready = t0
    raw_tasks, errors, events, status = [], [], [], "ok"
    workers_alive = 1 if mode == "sequential" else 0
    returned_bytes, last_status = 0, 0.0

    def snapshot(final: bool = False) -> dict:
        now = monitor.latest()
        return {
            "mode": mode, "scheduling": scheduling, "final": final,
            "elapsed": time.time() - t0, "completed": len(raw_tasks),
            "failed": len(errors), "total": len(plan),
            "progress": len(raw_tasks) / len(plan), "workers": workers_alive,
            "cpu": now["cpu"], "ram_mb": now["ram_mb"], "events": list(events),
        }

    events_iter = MODES[mode](p, plan, seed, k_tail, n_workers=n_workers,
                              scheduling=scheduling, balancing=balancing,
                              inject=inject_failure, dask_client=dask_client)
    try:
        for ev in events_iter:
            if stop_event is not None and stop_event.is_set():
                status = "stopped"
                break
            kind = ev["kind"]
            if kind == "ready":
                t_ready = time.time()
                workers_alive = 1 if mode == "sequential" else n_workers
            elif kind == "result":
                r = ev["result"]
                acc.add(r)
                raw_tasks.append(r)
                returned_bytes += r["tail"].nbytes + 64
                if progress_cb:
                    progress_cb(len(raw_tasks), len(plan))
            elif kind == "error":
                errors.append(ev)
            elif kind == "tick":
                workers_alive = ev["workers"]
            elif kind == "event":
                events.append({"t": time.time() - t0, "type": ev["type"],
                               "detail": ev["detail"]})
            if status_cb and time.time() - last_status >= 0.2:
                last_status = time.time()
                status_cb(snapshot())
    finally:
        events_iter.close()  # shuts the workers down, also after Stop or an error
        resources = monitor.stop()

    if status == "ok" and errors:
        status = "failed"
    stats, t_merge = None, time.time()
    if status == "ok":
        stats = acc.finalize()
    t_end = time.time()
    tasks = _task_records(raw_tasks, t0)

    result = {
        "mode": mode, "n_sims": n_sims, "n_workers": n_workers,
        "chunk_size": chunk_size, "n_chunks": len(plan),
        "scheduling": scheduling, "balancing": balancing,
        "plan_style": plan_style, "n_steps": p.n_steps, "seed": seed,
        "status": status, "stats": stats, "errors": errors, "events": events,
        "total_time": t_end - t0,
        "startup_time": t_ready - t0,
        "merge_time": t_end - t_merge,
        "tasks": tasks,
        "completed": len(raw_tasks), "failed": len(errors),
        "duplicates": acc.duplicates,
        "resources": resources,
        "peak_ram_mb": resources["ram_peak_mb"],
        "returned_mb": returned_bytes / 2**20,
    }
    result["worker_stats"] = worker_stats(result)
    if status_cb:
        status_cb(snapshot(final=True) | {"status": status})
    return result


def _task_records(raw: list[dict], t0: float) -> list[dict]:
    """Give workers short stable names (W1, W2, ...) ordered by first activity
    and make all times relative to the start of the run."""
    first: dict[str, float] = {}
    for r in sorted(raw, key=lambda r: r["start"]):
        first.setdefault(r["worker"], r["start"])
    label = {w: f"W{i + 1}" for i, w in enumerate(sorted(first, key=first.get))}
    return [
        {"task_id": r["chunk_id"], "worker": label[r["worker"]], "n": r["n"],
         "start": r["start"] - t0, "end": r["end"] - t0,
         "duration": r["end"] - r["start"], "raw_worker": r["worker"]}
        for r in sorted(raw, key=lambda r: r["chunk_id"])
    ]
