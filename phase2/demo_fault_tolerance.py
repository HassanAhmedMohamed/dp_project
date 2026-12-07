"""Fault-tolerance scenario (statement 6.4), the six steps in one script.

    python demo_fault_tolerance.py                  # Dask: the worker is killed and recovered
    python demo_fault_tolerance.py --mode multicore # contrast: multiprocessing cannot recover

1. start a distributed computation          4. the unfinished tasks are rescheduled
2. kill one worker while it is running      5. the computation finishes, the result is checked
3. the failure is detected                  6. all of it is visible in the Live Monitor
                                               (the same snapshots are printed here)
"""
import argparse

from dpapp import Portfolio, run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="distributed", choices=["distributed", "multicore"])
    ap.add_argument("--sims", type=int, default=3_000_000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--chunk", type=int, default=50_000)
    ap.add_argument("--steps", type=int, default=63)
    ap.add_argument("--kill-at", type=float, default=0.3,
                    help="kill a worker after this fraction of the chunks is done")
    a = ap.parse_args()

    pf = Portfolio(n_steps=a.steps)
    scheduling = "dynamic" if a.mode == "distributed" else "static"
    seen = []

    def live(s):  # what the Live Monitor screen receives
        for e in s["events"][len(seen):]:
            seen.append(e)
            print(f"  [{e['t']:6.2f}s] EVENT {e['type']}: {e['detail']}")
        if not s["final"]:
            print(f"  [{s['elapsed']:6.2f}s] {s['completed']:3d}/{s['total']} done, "
                  f"{s['failed']} failed, {s['workers']} workers alive, "
                  f"CPU {s['cpu'] if s['cpu'] is not None else '-'}%, "
                  f"RAM {s['ram_mb']:.0f} MB")

    print("Reference run (sequential) ...")
    ref = run("sequential", a.sims, chunk_size=a.chunk, seed=7, portfolio=pf)
    print(f"  done in {ref['total_time']:.1f}s\n")
    print(f"1. Starting {a.mode} run with {a.workers} workers, "
          f"killing one at {a.kill_at:.0%} ...")
    r = run(a.mode, a.sims, a.workers, a.chunk, scheduling, 7, portfolio=pf,
            inject_failure=a.kill_at, status_cb=live)

    print(f"\nStatus: {r['status']}   completed {r['completed']}/{r['n_chunks']}   "
          f"failed {r['failed']}   time {r['total_time']:.1f}s")
    inj = next((e for e in r["events"] if e["type"] == "failure_injected"), None)
    if inj:
        print(f"2. Killed worker {inj['detail']['worker']} (pid {inj['detail']['pid']}) while it "
              f"had {len(inj['detail']['in_flight'])} unfinished tasks")
    for e in r["events"]:
        if e["type"] == "worker_lost":
            print(f"3. Failure detected at {e['t']:.2f}s")
    if r["status"] == "ok":
        by_task = {t["task_id"]: t["raw_worker"] for t in r["tasks"]}
        moved = [c for c in inj["detail"]["in_flight"] if by_task[c] != inj["detail"]["worker"]]
        print(f"4. {len(moved)} of those tasks were rescheduled on other workers")
        same = r["stats"] == ref["stats"]
        print(f"5. Result identical to the sequential reference: {same}")
        print(f"   VaR {r['stats']['var']:.6f}  vs  {ref['stats']['var']:.6f}")
    else:
        print(f"4. NOT recovered: {r['failed']} chunk(s) were lost "
              f"({r['errors'][0]['error'] if r['errors'] else ''})")
        print("5. No result: statistics need every chunk")


if __name__ == "__main__":
    main()
