"""Quick command-line run, e.g.

    python run_cli.py --mode multicore --sims 1000000 --workers 4 --chunk 50000
"""
import argparse

from dpapp import run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="sequential",
                    choices=["sequential", "multicore", "distributed"])
    ap.add_argument("--sims", type=int, default=1_000_000)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--chunk", type=int, default=100_000)
    ap.add_argument("--scheduling", default="dynamic", choices=["static", "dynamic"])
    ap.add_argument("--seed", type=int, default=12345)
    a = ap.parse_args()

    res = run(a.mode, a.sims, a.workers, a.chunk, a.scheduling, a.seed)
    print(f"status={res['status']}  total={res['total_time']:.3f}s  "
          f"startup={res['startup_time']:.3f}s  chunks={res['completed']}/{res['n_chunks']}")
    for k, v in (res["stats"] or {}).items():
        print(f"  {k:15s} {v}")


if __name__ == "__main__":  # required on Windows/macOS (spawn)
    main()
