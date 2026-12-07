# Distributed Processing Final Project: Monte Carlo portfolio risk

Problem 3 of the project statement: up to 10,000,000 independent simulations of an
investment portfolio, run in three modes (sequential, multi-core, Dask) with identical results.

**Status: phase 1 (computational engine + correctness tests).**
Not built yet: monitoring engine (CPU/RAM), fault-tolerance demo, results engine (charts, CSV),
GUI, experiment runner, report.

## Install and run

```bash
pip install -r requirements.txt
python run_cli.py --mode sequential  --sims 1000000
python run_cli.py --mode multicore   --sims 1000000 --workers 4 --chunk 50000
python run_cli.py --mode multicore   --sims 1000000 --workers 4 --scheduling static
python run_cli.py --mode distributed --sims 1000000 --workers 4   # needs Dask
pytest -v            # fast tests
pytest -v -m slow    # 10,000,000 simulations
```

Windows / macOS: any script that starts multi-core or distributed runs must be guarded with
`if __name__ == "__main__":` (see `run_cli.py`). This is already handled in the engine.

## Using the engine from code (the interface the GUI will use)

```python
from dpapp import run
res = run("multicore", n_sims=1_000_000, n_workers=4, chunk_size=50_000,
          scheduling="dynamic", seed=1, progress_cb=lambda done, total: ..., stop_event=ev)
res["stats"]        # mean_return, std_return, std_error, prob_loss, var, cvar, ...
res["total_time"], res["startup_time"], res["merge_time"]
res["tasks"]        # [{task_id, worker, start, end, duration, n}, ...]  -> worker timeline chart
res["status"]       # "ok" | "stopped" | "failed"
```

## Files

| File | Role |
|---|---|
| `dpapp/montecarlo.py` | The problem: portfolio model, work on one chunk, merging of partial results |
| `dpapp/modes.py` | The three execution modes (sequential, multiprocessing, Dask) |
| `dpapp/engine.py` | `run()`: one entry point, progress, Stop, timing, task records |
| `tests/test_montecarlo.py` | Correctness tests (statement section 8) |

## Design (answers the two "points to handle")

* **Random seeds.** Chunk `i` uses `SeedSequence(entropy=seed, spawn_key=(i,))`, which is exactly
  the i-th child of `SeedSequence(seed).spawn(n_chunks)`. Streams belong to chunks, not workers,
  so all modes and all numbers of workers give bit-identical statistics.
  Changing the **chunk size** changes the partition into streams, so results then differ
  slightly (within the statistical error), which is expected in the chunk-size study.
* **Combining results.** Mean, variance and loss probability are merged from per-chunk sums
  (`math.fsum`). VaR and the worst-1% average need a percentile of *all* results, so each chunk
  returns its `min(chunk_size, k)` worst returns (`k` = size of the 5% tail) and the main
  process keeps the overall worst `k`. This is exact: the global worst `k` values are always
  inside the union of the per-chunk worst `k`.
* **Scheduling.** *Static*: chunks are split into one contiguous block per worker before the run
  (own processes / tasks pinned to workers). *Dynamic*: a free worker takes the next chunk
  (`Pool.imap_unordered` / Dask scheduler).

## Known limits

* Dask mode is written but **was not executed** in the environment used to build phase 1 (Dask
  could not be installed there). `pytest` skips the Dask tests when Dask is missing; on your
  machine they run automatically. Please run them first.
* In static Dask mode a task pinned to a worker cannot move if that worker dies; use dynamic
  mode for the fault-tolerance scenario.
* A crashed worker inside `multiprocessing.Pool` loses its task and the pool can wait forever
  (Stop still works). This is a real weakness of multi-core compared with Dask and belongs in
  the fault-tolerance part of the report.
