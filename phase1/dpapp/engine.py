from __future__ import annotations

import time

from .modes import iter_distributed, iter_multicore, iter_sequential
from .montecarlo import Accumulator, Portfolio, make_plan, tail_sizes

MODES = {
    "sequential": iter_sequential,
    "multicore": iter_multicore,
    "distributed": iter_distributed,
}


def run(mode: str, n_sims: int, n_workers: int = 1, chunk_size: int = 100_000,
        scheduling: str = "dynamic", seed: int = 12345,
        portfolio: Portfolio | None = None, progress_cb=None, stop_event=None,
        dask_client=None) -> dict:
    """Run one Monte Carlo experiment and return a result dictionary.

    progress_cb(done, total)  called after every finished chunk
    stop_event                threading/multiprocessing Event; set it to stop

    Result keys
        status        "ok" | "stopped" | "failed"
        stats         the statistics (None unless status == "ok")
        total_time    seconds, everything included (pool/cluster start-up too)
        startup_time  seconds spent creating the workers
        merge_time    seconds spent combining the partial results
        tasks         one record per chunk: task_id, worker, start, end,
                      duration, n   (times in seconds since the run started)
        completed / failed   number of chunks
        peak_ram_mb   filled by the monitoring engine (None here)
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {sorted(MODES)}")
    if n_workers < 1:
        raise ValueError("n_workers must be >= 1")
    if scheduling not in ("static", "dynamic"):
        raise ValueError("scheduling must be 'static' or 'dynamic'")
    p = portfolio or Portfolio()
    plan = make_plan(n_sims, chunk_size)
    acc = Accumulator(p, n_sims, len(plan))
    k_tail = tail_sizes(p, n_sims)[2]

    t0 = time.time()
    t_ready = t0
    raw_tasks, errors, status = [], [], "ok"
    events = MODES[mode](p, plan, seed, k_tail, n_workers=n_workers,
                         scheduling=scheduling, dask_client=dask_client)
    try:
        for ev in events:
            if stop_event is not None and stop_event.is_set():
                status = "stopped"
                break
            kind = ev["kind"]
            if kind == "ready":
                t_ready = time.time()
            elif kind == "result":
                r = ev["result"]
                acc.add(r)
                raw_tasks.append(r)
                if progress_cb:
                    progress_cb(len(raw_tasks), len(plan))
            elif kind == "error":
                errors.append(ev)
    finally:
        events.close()  

    if status == "ok" and errors:
        status = "failed"
    stats, t_merge = None, time.time()
    if status == "ok":
        stats = acc.finalize()
    t_end = time.time()

    return {
        "mode": mode, "n_sims": n_sims, "n_workers": n_workers,
        "chunk_size": chunk_size, "n_chunks": len(plan),
        "scheduling": scheduling, "seed": seed,
        "status": status, "stats": stats, "errors": errors,
        "total_time": t_end - t0,
        "startup_time": t_ready - t0,
        "merge_time": t_end - t_merge,
        "tasks": _task_records(raw_tasks, t0),
        "completed": len(raw_tasks), "failed": len(errors),
        "duplicates": acc.duplicates,
        "peak_ram_mb": None,
    }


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
         "duration": r["end"] - r["start"]}
        for r in sorted(raw, key=lambda r: r["chunk_id"])
    ]
