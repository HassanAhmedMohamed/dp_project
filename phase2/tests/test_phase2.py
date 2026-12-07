"""Phase 2 tests: price paths, scheduling and load balancing, monitoring, failures."""
import multiprocessing as mp
import time

import numpy as np
import pytest

from dpapp import Portfolio, run
from dpapp import montecarlo
from dpapp.analysis import overhead_estimate, worker_stats
from dpapp.montecarlo import (assign_static, expected_mean_return, make_plan,
                              simulate_paths)

SEED = 99


def dask_available():
    try:
        import distributed  # noqa: F401
        return True
    except ImportError:
        return False


needs_dask = pytest.mark.skipif(not dask_available(), reason="Dask not installed")
P21 = Portfolio(n_steps=21)


# ----------------------------------------------------------- price paths

def test_batching_never_changes_the_numbers(monkeypatch):
    a = simulate_paths(P21, SEED, 3, 5_000)
    monkeypatch.setattr(montecarlo, "_BATCH_ELEMS", 500)  # many tiny batches
    b = simulate_paths(P21, SEED, 3, 5_000)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])


def test_path_model_keeps_the_theoretical_mean():
    s = run("sequential", 400_000, chunk_size=50_000, seed=SEED, portfolio=P21)["stats"]
    assert abs(s["mean_return"] - expected_mean_return(P21)) < 4 * s["std_error"]


def test_drawdown_is_sane():
    one = run("sequential", 100_000, chunk_size=50_000, seed=SEED)["stats"]
    many = run("sequential", 100_000, chunk_size=50_000, seed=SEED, portfolio=P21)["stats"]
    assert 0 <= one["mean_max_drawdown"] < many["mean_max_drawdown"] < 1
    ret, dd = simulate_paths(P21, SEED, 0, 20_000)
    assert (dd >= 0).all() and (dd < 1).all()
    assert (dd >= np.maximum(0.0, -ret) - 1e-12).all()  # worst dip >= final loss


def test_modes_agree_with_price_paths():
    ref = run("sequential", 60_000, chunk_size=7_000, seed=SEED, portfolio=P21)
    mc = run("multicore", 60_000, 2, 7_000, "dynamic", SEED, portfolio=P21)
    assert ref["stats"] == mc["stats"] and "mean_max_drawdown" in mc["stats"]


# ----------------------------------------------- plans and static assignment

def test_skewed_plan_is_valid_and_really_skewed():
    plan = make_plan(1_000_000, 50_000, "skewed")
    sizes = [s for _, s in plan]
    assert len(plan) == 20 and sum(sizes) == 1_000_000 and min(sizes) >= 1
    assert max(sizes) / min(sizes) > 5
    assert plan == make_plan(1_000_000, 50_000, "skewed")  # same plan every time
    assert make_plan(3, 1, "skewed") and sum(s for _, s in make_plan(3, 1, "skewed")) == 3


@pytest.mark.parametrize("balancing", ["none", "lpt"])
@pytest.mark.parametrize("workers", [1, 3, 7, 50])
def test_assignment_covers_every_chunk_exactly_once(balancing, workers):
    plan = make_plan(100_000, 4_000, "skewed")
    blocks = assign_static(plan, workers, balancing)
    flat = sorted(j for b in blocks for j in b)
    assert flat == sorted(plan) and len(blocks) == workers


def test_lpt_balances_better_than_blocks():
    plan = make_plan(1_000_000, 20_000, "skewed")

    def worst_load(blocks):
        return max(sum(n for _, n in b) for b in blocks)

    assert worst_load(assign_static(plan, 4, "lpt")) < worst_load(assign_static(plan, 4, "none"))
    lower_bound = sum(n for _, n in plan) / 4
    assert worst_load(assign_static(plan, 4, "lpt")) <= 1.34 * lower_bound  # LPT guarantee


@pytest.mark.parametrize("scheduling,balancing", [("static", "none"), ("static", "lpt"),
                                                  ("dynamic", "none"), ("dynamic", "lpt")])
def test_every_strategy_gives_the_same_answer_on_uneven_chunks(scheduling, balancing):
    ref = run("sequential", 120_000, chunk_size=6_000, seed=SEED, plan_style="skewed")
    mc = run("multicore", 120_000, 3, 6_000, scheduling, SEED, plan_style="skewed",
             balancing=balancing)
    assert ref["status"] == mc["status"] == "ok" and ref["stats"] == mc["stats"]
    assert sum(t["n"] for t in mc["tasks"]) == 120_000


# ------------------------------------------------------------ monitoring

def test_monitor_collects_cpu_and_ram():
    r = run("multicore", 300_000, 2, 20_000, "dynamic", SEED, portfolio=P21)
    res = r["resources"]
    assert len(res["samples"]) >= 2 and res["ram_peak_mb"] > 10
    assert r["peak_ram_mb"] == res["ram_peak_mb"]
    assert res["cpu_peak"] is not None and 0 <= res["cpu_peak"] <= 100
    assert r["returned_mb"] > 0


def test_status_callback_feeds_the_live_monitor():
    snaps = []
    r = run("multicore", 400_000, 2, 10_000, "dynamic", SEED, portfolio=P21,
            status_cb=snaps.append)
    assert snaps[-1]["final"] and snaps[-1]["status"] == "ok"
    assert snaps[-1]["completed"] == snaps[-1]["total"] == r["n_chunks"]
    done = [s["completed"] for s in snaps]
    assert done == sorted(done)
    assert max(s["workers"] for s in snaps) == 2
    assert all({"elapsed", "failed", "cpu", "ram_mb", "events"} <= set(s) for s in snaps)


def test_status_callback_in_sequential_mode():
    snaps = []
    run("sequential", 50_000, chunk_size=10_000, seed=SEED, status_cb=snaps.append)
    assert snaps[-1]["final"] and snaps[-1]["workers"] >= 0
    assert any(s["workers"] == 1 for s in snaps)


# -------------------------------------------------- load balance measures

def test_worker_stats_and_overhead_are_consistent():
    r = run("multicore", 200_000, 2, 10_000, "static", SEED, portfolio=P21)
    ws = r["worker_stats"]
    assert ws == worker_stats(r)
    assert sum(w["busy"] for w in ws["workers"].values()) == pytest.approx(
        sum(t["duration"] for t in r["tasks"]))
    assert sum(w["sims"] for w in ws["workers"].values()) == 200_000
    assert ws["imbalance"] >= 1.0 and 0 < ws["utilization"] <= 1.0 + 1e-9
    oh = overhead_estimate(r)
    assert oh["compute_total"] > 0 and oh["ideal_time"] <= oh["compute_total"]


@pytest.mark.parametrize("balancing", ["none", "lpt"])
def test_engine_really_runs_the_static_assignment(balancing):
    """Each worker runs exactly the chunks the assignment gave it.  (Measured
    times are too noisy on a small machine to test balance; the load in
    simulations is exact.)"""
    plan = make_plan(300_000, 15_000, "skewed")
    expected = sorted(sum(n for _, n in b) for b in assign_static(plan, 2, balancing))
    r = run("multicore", 300_000, 2, 15_000, "static", SEED, plan_style="skewed",
            balancing=balancing)
    got = sorted(w["sims"] for w in r["worker_stats"]["workers"].values())
    assert got == expected


# --------------------------------------------------------- fault tolerance

def test_multicore_cannot_recover_from_a_killed_worker():
    snaps = []
    r = run("multicore", 600_000, 3, 20_000, "static", SEED, portfolio=Portfolio(n_steps=63),
            inject_failure=0.25, status_cb=snaps.append)
    types = [e["type"] for e in r["events"]]
    assert "failure_injected" in types and "worker_lost" in types
    assert r["status"] == "failed" and r["stats"] is None
    assert 0 < r["failed"] < r["n_chunks"]
    assert r["completed"] + r["failed"] == r["n_chunks"]
    assert snaps[-1]["final"] and snaps[-1]["failed"] == r["failed"]
    assert max(s["workers"] for s in snaps) == 3 and min(s["workers"] for s in snaps) <= 2
    lost = next(e for e in r["events"] if e["type"] == "worker_lost")["detail"]["lost_chunks"]
    assert sorted(lost) == sorted(e["chunk_id"] for e in r["errors"])
    time.sleep(0.5)
    assert mp.active_children() == []


def test_failure_injection_is_rejected_where_it_makes_no_sense():
    with pytest.raises(ValueError):
        run("sequential", 1000, inject_failure=0.5)
    with pytest.raises(ValueError):
        run("multicore", 1000, 2, 100, "dynamic", inject_failure=0.5)
    with pytest.raises(ValueError):
        run("multicore", 1000, 2, 100, "static", inject_failure=1.5)


@needs_dask
def test_dask_recovers_from_a_killed_worker():
    pf = Portfolio(n_steps=63)
    ref = run("sequential", 600_000, chunk_size=20_000, seed=SEED, portfolio=pf)
    r = run("distributed", 600_000, 3, 20_000, "dynamic", SEED, portfolio=pf,
            inject_failure=0.25)
    types = [e["type"] for e in r["events"]]
    assert "failure_injected" in types and "worker_lost" in types
    assert r["status"] == "ok" and r["completed"] == r["n_chunks"]
    assert r["stats"] == ref["stats"]  # the result is still exactly correct
    injected = next(e for e in r["events"] if e["type"] == "failure_injected")["detail"]
    by_task = {t["task_id"]: t["raw_worker"] for t in r["tasks"]}
    moved = [c for c in injected["in_flight"] if by_task[c] != injected["worker"]]
    assert moved  # unfinished tasks were run again on another worker


@needs_dask
def test_dask_static_cannot_be_combined_with_failure_injection():
    with pytest.raises(ValueError):
        run("distributed", 10_000, 2, 1_000, "static", inject_failure=0.5)
