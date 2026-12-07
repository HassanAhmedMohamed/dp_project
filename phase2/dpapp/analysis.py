"""Load-balance and overhead measures computed from one run's task records.

These feed the worker-timeline chart, the load-balancing study (statement 6.2)
and the "communication overhead" estimate of section 7.
"""
from __future__ import annotations


def worker_stats(res: dict) -> dict:
    """Per-worker busy time and the summary of how balanced the work was.

    makespan     time from the first task start to the last task end
    busy         sum of the task durations of that worker
    idle         makespan - busy: time the worker had nothing to do
    imbalance    max(busy) / mean(busy)   (1.0 = perfectly balanced)
    utilization  sum(busy) / (workers * makespan)   (1.0 = nobody ever idle)
    """
    tasks = res["tasks"]
    if not tasks:
        return {"workers": {}, "makespan": 0.0, "imbalance": None, "utilization": None}
    t_first = min(t["start"] for t in tasks)
    t_last = max(t["end"] for t in tasks)
    makespan = t_last - t_first
    per: dict[str, dict] = {}
    for t in tasks:
        w = per.setdefault(t["worker"], {"tasks": 0, "sims": 0, "busy": 0.0,
                                         "first_start": t["start"], "last_end": t["end"]})
        w["tasks"] += 1
        w["sims"] += t["n"]
        w["busy"] += t["duration"]
        w["first_start"] = min(w["first_start"], t["start"])
        w["last_end"] = max(w["last_end"], t["end"])
    for w in per.values():
        w["idle"] = makespan - w["busy"]
    busy = [w["busy"] for w in per.values()]
    mean = sum(busy) / len(busy)
    return {
        "workers": per,
        "makespan": makespan,
        "imbalance": max(busy) / mean if mean > 0 else None,
        "utilization": sum(busy) / (len(busy) * makespan) if makespan > 0 else None,
    }


def overhead_estimate(res: dict) -> dict:
    """Split the total time into useful computing and everything else.

    ideal_time   what the run would take if all computing were spread perfectly
                 over the workers (sum of task times / workers) and nothing else cost time
    startup      creating the pool / cluster
    other        total - startup - ideal: scheduling, sending tasks and results,
                 merging, plus any idle time caused by load imbalance
    The share of ``other`` is the overhead the report discusses.  It is an
    estimate: tasks are not timed while they travel, only while they compute.
    """
    tasks = res["tasks"]
    if not tasks:
        return {}
    n_workers = len({t["worker"] for t in tasks})
    compute = sum(t["duration"] for t in tasks)
    ideal = compute / n_workers
    other = res["total_time"] - res["startup_time"] - ideal
    return {
        "compute_total": compute, "ideal_time": ideal,
        "startup": res["startup_time"], "other": other,
        "other_share": other / res["total_time"] if res["total_time"] > 0 else None,
        "merge_time": res["merge_time"], "returned_mb": res.get("returned_mb"),
    }
