"""Task scheduling and load balancing study (statement 6.1 and 6.2).

Compares four strategies on two kinds of work, repeating every run and averaging:

    static  / none   contiguous blocks, assigned before the run   (naive)
    static  / lpt    largest chunks first, each to the least loaded worker
    dynamic / none   a free worker takes the next chunk, in plan order
    dynamic / lpt    a free worker takes the next chunk, largest chunks first

    uniform  chunks of equal size       (little to balance)
    skewed   chunks of very different sizes (what load balancing is for)

Run (from the project folder; the guard is required on Windows/macOS):

    python experiments/scheduling_study.py --sims 2000000 --workers 4 --chunk 50000 \
        --steps 21 --repeats 3

Writes results/scheduling_study.csv and prints the averages.  The numbers in your
report must come from running this on your own machine.
"""
import argparse
import csv
import os
import statistics
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from dpapp import Portfolio, run  # noqa: E402

STRATEGIES = [("static", "none"), ("static", "lpt"), ("dynamic", "none"), ("dynamic", "lpt")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="multicore", choices=["multicore", "distributed"])
    ap.add_argument("--sims", type=int, default=2_000_000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--chunk", type=int, default=50_000)
    ap.add_argument("--steps", type=int, default=21, help="steps per scenario (work per simulation)")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", default=os.path.join("results", "scheduling_study.csv"))
    a = ap.parse_args()

    pf = Portfolio(n_steps=a.steps)
    rows = []
    for style in ("uniform", "skewed"):
        for scheduling, balancing in STRATEGIES:
            for rep in range(1, a.repeats + 1):
                r = run(a.mode, a.sims, a.workers, a.chunk, scheduling, seed=1000 + rep,
                        portfolio=pf, plan_style=style, balancing=balancing)
                if r["status"] != "ok":
                    raise SystemExit(f"run failed: {r['errors'][:1]}")
                ws = r["worker_stats"]
                sims = [w["sims"] for w in ws["workers"].values()]
                rows.append({
                    "mode": a.mode, "plan": style, "scheduling": scheduling,
                    "balancing": balancing, "repeat": rep, "workers": a.workers,
                    "chunks": r["n_chunks"], "total_time": r["total_time"],
                    "makespan": ws["makespan"],
                    "time_imbalance": ws["imbalance"], "utilization": ws["utilization"],
                    "sims_imbalance": max(sims) / (sum(sims) / len(sims)),
                })
                print(f"  {style:8s} {scheduling:8s} {balancing:5s} rep {rep}: "
                      f"{r['total_time']:.2f}s", flush=True)

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print(f"\n{a.mode}, {a.sims:,} sims, {a.workers} workers, chunk {a.chunk:,}, "
          f"{a.steps} steps, mean of {a.repeats} runs\n")
    head = f"{'plan':8s} {'scheduling':10s} {'balancing':9s} {'time (s)':>9s} " \
           f"{'imbalance (time)':>17s} {'imbalance (sims)':>17s} {'utilization':>12s}"
    print(head + "\n" + "-" * len(head))
    for style in ("uniform", "skewed"):
        for scheduling, balancing in STRATEGIES:
            sel = [r for r in rows if (r["plan"], r["scheduling"], r["balancing"])
                   == (style, scheduling, balancing)]
            m = lambda k: statistics.mean(r[k] for r in sel)  # noqa: E731
            print(f"{style:8s} {scheduling:10s} {balancing:9s} {m('total_time'):9.3f} "
                  f"{m('time_imbalance'):17.3f} {m('sims_imbalance'):17.3f} {m('utilization'):12.3f}")
    print(f"\nsaved {a.out}")


if __name__ == "__main__":
    main()
