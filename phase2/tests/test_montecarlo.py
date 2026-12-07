"""Correctness tests (project statement, section 8).

Run:  pytest -v            (fast tests)
      pytest -v -m slow    (10,000,000 simulations)
Dask tests are skipped automatically when Dask is not installed.
"""
import math
import multiprocessing as mp
import threading
import time

import numpy as np
import pytest

from dpapp import Portfolio, run
from dpapp.montecarlo import (expected_mean_return, make_plan, simulate_returns,
                              tail_sizes)

SEED = 2024
P = Portfolio()


def dask_available():
    try:
        import distributed  # noqa: F401
        return True
    except ImportError:
        return False


needs_dask = pytest.mark.skipif(not dask_available(), reason="Dask not installed")


# ---------------------------------------------------------------- seeds

def test_chunk_stream_is_the_spawned_child_stream():
    children = np.random.SeedSequence(SEED).spawn(5)
    for i, child in enumerate(children):
        expected = np.random.Generator(np.random.PCG64(child)).standard_normal(4)
        from dpapp.montecarlo import chunk_rng
        assert np.array_equal(chunk_rng(SEED, i).standard_normal(4), expected)


def test_chunks_use_different_random_numbers():
    a = simulate_returns(P, SEED, 0, 1000)
    b = simulate_returns(P, SEED, 1, 1000)
    assert not np.array_equal(a, b)
    assert abs(np.corrcoef(a, b)[0, 1]) < 0.15  # independent, not a copy


# ---------------------------------------------------------------- plan

@pytest.mark.parametrize("n,c", [(1, 1), (100, 7), (1000, 1000), (1000, 5000),
                                 (100_003, 10_000), (10, 1)])
def test_plan_covers_every_simulation_exactly_once(n, c):
    plan = make_plan(n, c)
    assert [i for i, _ in plan] == list(range(len(plan)))
    assert sum(s for _, s in plan) == n
    assert all(1 <= s <= c for _, s in plan)


# ------------------------------------------- statistics are exactly right

@pytest.mark.parametrize("n,chunk", [(50_000, 7_001), (50_000, 50_000), (999, 100)])
def test_var_and_worst_case_match_brute_force(n, chunk):
    """The merged tails give the exact VaR / CVaR of ALL results."""
    allr = np.sort(np.concatenate(
        [simulate_returns(P, SEED, i, s) for i, s in make_plan(n, chunk)]))
    k_var, k_worst, _ = tail_sizes(P, n)
    res = run("sequential", n, chunk_size=chunk, seed=SEED)["stats"]
    assert res["var"] == -allr[k_var - 1]
    assert res["cvar"] == pytest.approx(-allr[:k_worst].mean(), rel=1e-12)
    assert res["mean_return"] == pytest.approx(allr.mean(), rel=1e-10)
    assert res["std_return"] == pytest.approx(allr.std(ddof=1), rel=1e-10)
    assert res["prob_loss"] == (allr < 0).mean()
    assert res["cvar"] >= res["var"]


def test_mean_return_matches_theory():
    res = run("sequential", 2_000_000, chunk_size=100_000, seed=SEED)["stats"]
    assert abs(res["mean_return"] - expected_mean_return(P)) < 4 * res["std_error"]


def test_more_simulations_give_a_smaller_error():
    errs = [run("sequential", n, chunk_size=50_000, seed=SEED)["stats"]["std_error"]
            for n in (10_000, 100_000, 1_000_000)]
    assert errs[0] > errs[1] > errs[2]


# --------------------------- the three modes give the same results

def _same(a, b):
    assert a["status"] == b["status"] == "ok"
    assert a["stats"] == b["stats"]  # bit-for-bit identical


@pytest.mark.parametrize("scheduling", ["dynamic", "static"])
def test_multicore_equals_sequential(scheduling):
    n, chunk = 200_003, 10_000  # does not divide evenly
    ref = run("sequential", n, chunk_size=chunk, seed=SEED)
    mc = run("multicore", n, 3, chunk, scheduling, SEED)
    _same(ref, mc)
    assert mc["completed"] == mc["n_chunks"] == 21 and mc["failed"] == 0
    assert sum(t["n"] for t in mc["tasks"]) == n  # nothing lost or counted twice


@needs_dask
@pytest.mark.parametrize("scheduling", ["dynamic", "static"])
def test_distributed_equals_sequential(scheduling):
    n, chunk = 200_003, 10_000
    ref = run("sequential", n, chunk_size=chunk, seed=SEED)
    dk = run("distributed", n, 3, chunk, scheduling, SEED)
    _same(ref, dk)
    assert sum(t["n"] for t in dk["tasks"]) == n


def test_result_does_not_depend_on_number_of_workers():
    base = run("multicore", 60_000, 1, 5_000, "dynamic", SEED)
    for w in (2, 4):
        _same(base, run("multicore", 60_000, w, 5_000, "dynamic", SEED))


# ------------------------------------------------------------ edge cases

@pytest.mark.parametrize("mode", ["sequential", "multicore"])
def test_one_worker(mode):
    _same(run("sequential", 30_000, chunk_size=4_000, seed=SEED),
          run(mode, 30_000, 1, 4_000, "dynamic", SEED))


@pytest.mark.parametrize("scheduling", ["dynamic", "static"])
def test_more_workers_than_chunks(scheduling):
    ref = run("sequential", 5_000, chunk_size=2_000, seed=SEED)  # 3 chunks
    mc = run("multicore", 5_000, 8, 2_000, scheduling, SEED)
    _same(ref, mc)
    assert len({t["worker"] for t in mc["tasks"]}) <= 3


@pytest.mark.parametrize("n", [1, 2, 99, 100])
def test_very_small_sizes(n):
    ref = run("sequential", n, chunk_size=10, seed=SEED)
    mc = run("multicore", n, 2, 10, "dynamic", SEED)
    _same(ref, mc)
    assert ref["stats"]["n_sims"] == n


def test_chunk_larger_than_dataset():
    r = run("multicore", 1_000, 4, 1_000_000, "static", SEED)
    assert r["status"] == "ok" and r["n_chunks"] == 1


@pytest.mark.slow
def test_largest_size_10_million():
    ref = run("sequential", 10_000_000, chunk_size=100_000, seed=SEED)
    mc = run("multicore", 10_000_000, 2, 100_000, "dynamic", SEED)
    _same(ref, mc)
    assert ref["stats"]["n_sims"] == 10_000_000


# ------------------------------------------- stop button / bad input

@pytest.mark.parametrize("mode,scheduling", [("sequential", "dynamic"),
                                             ("multicore", "dynamic"),
                                             ("multicore", "static")])
def test_stop_midway_returns_quickly_and_cleans_up(mode, scheduling):
    ev = threading.Event()
    seen = []

    def progress(done, total):
        seen.append(done)
        if done >= 2:
            ev.set()

    t = time.time()
    r = run(mode, 5_000_000, 2, 20_000, scheduling, SEED, progress_cb=progress,
            stop_event=ev)
    assert r["status"] == "stopped" and r["stats"] is None
    assert r["completed"] < r["n_chunks"]
    assert time.time() - t < 30
    time.sleep(0.5)
    assert mp.active_children() == []  # no orphan worker processes


def test_progress_reaches_total():
    seen = []
    run("multicore", 50_000, 2, 5_000, "dynamic", SEED,
        progress_cb=lambda d, t: seen.append((d, t)))
    assert seen[-1] == (10, 10) and [d for d, _ in seen] == list(range(1, 11))


def test_task_records_are_consistent():
    r = run("multicore", 80_000, 2, 10_000, "dynamic", SEED)
    assert [t["task_id"] for t in r["tasks"]] == list(range(8))
    for t in r["tasks"]:
        assert 0 <= t["start"] < t["end"] <= r["total_time"] + 1e-6
        assert t["worker"] in ("W1", "W2")


def test_invalid_input_is_rejected():
    with pytest.raises(ValueError):
        run("multicore", 0)
    with pytest.raises(ValueError):
        run("multicore", 100, chunk_size=0)
    with pytest.raises(ValueError):
        run("banana", 100)
    with pytest.raises(ValueError):
        Portfolio(names=("a", "b"), weights=(0.5, 0.5), mu=(0, 0), sigma=(1, 1),
                  corr=((1, 0), (0, 1)))  # fewer than three assets
