# Distributed Processing Final Project: Monte Carlo portfolio risk

Problem 3 of the project statement: up to 10,000,000 independent simulations of an
investment portfolio, run in three modes (sequential, multi-core, Dask) with identical results.

**Status: phases 1 and 2** (computational engine, monitoring, scheduling / load balancing,
fault tolerance, tests).
Not built yet: results engine (four charts, CSV, history), GUI, full experiment runner
(worker counts, chunk-size study, speedup), report.

## Install and run

```bash
pip install -r requirements.txt
python run_cli.py --mode sequential  --sims 1000000
python run_cli.py --mode multicore   --sims 1000000 --workers 4 --chunk 50000
python run_cli.py --mode multicore   --sims 1000000 --workers 4 --scheduling static
python run_cli.py --mode distributed --sims 1000000 --workers 4   # needs Dask
pytest -v            # fast tests
pytest -v -m slow    # 10,000,000 simulations

python experiments/scheduling_study.py --sims 2000000 --workers 4 --chunk 50000   # 6.1 and 6.2
python demo_fault_tolerance.py                    # 6.4 with Dask: kill a worker, recover
python demo_fault_tolerance.py --mode multicore   # contrast: multiprocessing cannot recover
```

Windows / macOS: any script that starts multi-core or distributed runs must be guarded with
`if __name__ == "__main__":` (see `run_cli.py`). This is already handled in the engine.

## Using the engine from code (the interface the GUI will use)

```python
from dpapp import run
res = run("multicore", n_sims=1_000_000, n_workers=4, chunk_size=50_000,
          scheduling="dynamic",          # or "static"
          balancing="none",              # or "lpt"
          plan_style="uniform",          # or "skewed" (chunks of very different sizes)
          portfolio=Portfolio(n_steps=63),   # work per simulation (price-path steps)
          seed=1, progress_cb=lambda done, total: ..., stop_event=ev,
          status_cb=live_monitor_update, # Live Monitor snapshots, see the run() docstring
          inject_failure=None)           # e.g. 0.3: kill a worker after 30% of the chunks
res["stats"]        # mean_return, std_return, std_error, prob_loss, var, cvar, mean_max_drawdown ...
res["total_time"], res["startup_time"], res["merge_time"]
res["tasks"]        # [{task_id, worker, start, end, duration, n}, ...]  -> worker timeline chart
res["worker_stats"] # per-worker busy/idle, imbalance, utilization      (analysis.py)
res["resources"]    # CPU / RAM samples, cpu_avg, cpu_peak, ram_peak_mb  (also res["peak_ram_mb"])
res["events"]       # failure_injected, worker_lost, worker_joined, recovered
res["returned_mb"]  # data the workers sent back (communication volume)
res["status"]       # "ok" | "stopped" | "failed"
```

## Files

| File | Role |
|---|---|
| `dpapp/montecarlo.py` | The problem: portfolio model, work on one chunk, merging of partial results |
| `dpapp/modes.py` | The three execution modes (sequential, multiprocessing, Dask) |
| `dpapp/engine.py` | `run()`: one entry point, progress, Stop, timing, task records, Live Monitor snapshots |
| `dpapp/monitor.py` | Monitoring engine: CPU and RAM sampled every 0.25 s |
| `dpapp/analysis.py` | Load-balance measures and the overhead estimate |
| `experiments/scheduling_study.py` | Static vs dynamic, with and without LPT, on uniform and skewed chunks |
| `demo_fault_tolerance.py` | The six steps of the fault-tolerance scenario |
| `tests/test_montecarlo.py` | Correctness tests (statement section 8) |
| `tests/test_phase2.py` | Price paths, scheduling, monitoring, fault injection |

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
* **Work per simulation.** `Portfolio(n_steps=...)`: 1 jumps straight to the horizon (very cheap:
  10,000,000 simulations take about a second on one core, so parallel speedup is mostly
  overhead). With `n_steps=63` or `252` every scenario is a daily price path, the work grows
  by that factor, and the maximum drawdown is measured as well. Pick it so the sequential run
  takes long enough (tens of seconds) to show a speedup.
* **Scheduling.** *Static*: chunks are split into one contiguous block per worker before the run
  (own processes / tasks pinned to workers). *Dynamic*: a free worker takes the next chunk
  (`Pool.imap_unordered` / Dask scheduler).
* **Load balancing.** `balancing="lpt"` (longest processing time first): static mode places the
  largest chunks first, each on the least loaded worker; dynamic mode serves the largest chunks
  first. It matters when chunks have different costs, so use `plan_style="skewed"` to study it.
  Predicted imbalance of the shipped skewed plan (40 chunks): 8 workers -> 1.40 with blocks,
  1.02 with LPT.
* **Fault tolerance.** `inject_failure=0.3` kills one worker process (SIGKILL) after 30% of the
  chunks finished. Dask (dynamic): the scheduler notices the lost worker and runs its unfinished
  tasks elsewhere, the result stays identical. Multi-core (static): the worker's chunks are lost,
  the run ends with `status="failed"` and the events say exactly which chunks.
  Dask's `Nanny` may start a replacement worker (event `worker_joined`).

## Known limits

* Resource monitoring: RAM is the RSS of the main process plus all child processes (shared pages
  are counted once per process, so it is an upper bound); a peak shorter than the 0.25 s sampling
  interval can be missed.
* On the 2-core machine used to build this, timing noise is about +-15% for runs shorter than a
  second, so the scheduling study must be run on your own machine with enough work (several
  seconds per run). The tests therefore check the exact load in simulations, not wall-clock balance.
* Dask mode (including the fault-tolerance scenario) is written but **was not executed** in the environment used to build it (Dask
  could not be installed there). `pytest` skips the Dask tests when Dask is missing; on your
  machine they run automatically. Please run them first.
* In static Dask mode a task pinned to a worker cannot move if that worker dies; use dynamic
  mode for the fault-tolerance scenario.
* A crashed worker inside `multiprocessing.Pool` loses its task and the pool can wait forever
  (Stop still works). This is a real weakness of multi-core compared with Dask and belongs in
  the fault-tolerance part of the report.
