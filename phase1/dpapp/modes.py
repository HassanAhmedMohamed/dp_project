"""The three execution modes.

Each mode is a *generator* that yields events to the engine:

    {"kind": "ready"}                  workers are up, computation starts
    {"kind": "result", "result": r}    one finished chunk (see montecarlo.run_chunk)
    {"kind": "error", "chunk_id": i, "error": "..."}   one chunk failed
    {"kind": "tick"}                   nothing finished, lets the engine check Stop

The engine consumes the events, so progress reporting, the Stop button and the
merging of partial results are written once and are identical for all modes.
When the engine stops early it closes the generator, and the ``finally``
blocks below shut the workers down.
"""
from __future__ import annotations

import multiprocessing as mp
import queue
import uuid

from .montecarlo import Portfolio, run_chunk

TICK = {"kind": "tick"}


def split_blocks(plan: list, n_workers: int) -> list[list]:
    """Static scheduling: contiguous blocks of chunks, one block per worker
    (sizes differ by at most one chunk)."""
    base, extra = divmod(len(plan), n_workers)
    blocks, pos = [], 0
    for w in range(n_workers):
        size = base + (1 if w < extra else 0)
        blocks.append(plan[pos : pos + size])
        pos += size
    return blocks


# --------------------------------------------------------------------------
# Mode 1: sequential (reference)
# --------------------------------------------------------------------------


def iter_sequential(p: Portfolio, plan, seed, k_tail, **_):
    yield {"kind": "ready"}
    for cid, n in plan:
        r = run_chunk(p, seed, cid, n, k_tail)
        r["worker"] = "main"
        yield {"kind": "result", "result": r}


# --------------------------------------------------------------------------
# Mode 2: multi-core (multiprocessing)
# --------------------------------------------------------------------------
# "spawn" is used on every OS so behaviour is the same on Windows, macOS and
# Linux (and so the GUI's threads are never forked).

_G: dict = {}  # per-process globals set by the pool initializer


def _pool_init(p, seed, k_tail):
    _G.update(p=p, seed=seed, k_tail=k_tail)


def _pool_task(job):
    cid, n = job
    try:
        r = run_chunk(_G["p"], _G["seed"], cid, n, _G["k_tail"])
        r["worker"] = mp.current_process().name
        return r
    except Exception as exc:  # reported, not raised, so the run can continue
        return {"error": repr(exc), "chunk_id": cid}


def _static_worker(wid, p, seed, k_tail, jobs, out_q):
    name = f"static-{wid}"
    for cid, n in jobs:
        try:
            r = run_chunk(p, seed, cid, n, k_tail)
            r["worker"] = name
            out_q.put(r)
        except Exception as exc:
            out_q.put({"error": repr(exc), "chunk_id": cid})


def _as_event(r: dict) -> dict:
    if "error" in r:
        return {"kind": "error", "chunk_id": r["chunk_id"], "error": r["error"]}
    return {"kind": "result", "result": r}


def iter_multicore(p: Portfolio, plan, seed, k_tail, n_workers, scheduling, **_):
    ctx = mp.get_context("spawn")
    if scheduling == "dynamic":
        yield from _multicore_dynamic(ctx, p, plan, seed, k_tail, n_workers)
    elif scheduling == "static":
        yield from _multicore_static(ctx, p, plan, seed, k_tail, n_workers)
    else:
        raise ValueError(f"unknown scheduling {scheduling!r}")


def _multicore_dynamic(ctx, p, plan, seed, k_tail, n_workers):
    """Dynamic: a free worker takes the next chunk from a shared queue."""
    pool = ctx.Pool(n_workers, initializer=_pool_init, initargs=(p, seed, k_tail))
    try:
        yield {"kind": "ready"}
        it = pool.imap_unordered(_pool_task, plan, chunksize=1)
        for _ in plan:
            while True:
                try:
                    r = it.next(timeout=0.2)
                    break
                except mp.TimeoutError:
                    yield TICK
            yield _as_event(r)
        pool.close()
        pool.join()
    finally:
        pool.terminate()


def _multicore_static(ctx, p, plan, seed, k_tail, n_workers):
    """Static: every chunk is assigned to a worker before execution starts."""
    out_q = ctx.Queue()
    procs = []
    try:
        for wid, jobs in enumerate(split_blocks(plan, n_workers)):
            if jobs:  # more workers than chunks -> the extra workers get nothing
                pr = ctx.Process(
                    target=_static_worker,
                    args=(wid, p, seed, k_tail, jobs, out_q),
                    daemon=True,
                )
                pr.start()
                procs.append(pr)
        yield {"kind": "ready"}
        received = 0
        while received < len(plan):
            try:
                r = out_q.get(timeout=0.2)
            except queue.Empty:
                if not any(pr.is_alive() for pr in procs):
                    try:  # a result may have arrived just before the last exit
                        r = out_q.get(timeout=0.5)
                    except queue.Empty:
                        yield {"kind": "error", "chunk_id": None,
                               "error": "worker process(es) died before finishing"}
                        return
                else:
                    yield TICK
                    continue
            received += 1
            yield _as_event(r)
        for pr in procs:
            pr.join()
    finally:
        for pr in procs:
            if pr.is_alive():
                pr.terminate()
            pr.join(timeout=5)
        out_q.close()


# --------------------------------------------------------------------------
# Mode 3: distributed (Dask Distributed)
# --------------------------------------------------------------------------


def _dask_task(p, seed, cid, n, k_tail):
    r = run_chunk(p, seed, cid, n, k_tail)
    try:
        from distributed import get_worker

        r["worker"] = str(get_worker().name)
    except Exception:
        r["worker"] = "dask"
    return r


def iter_distributed(p: Portfolio, plan, seed, k_tail, n_workers, scheduling,
                     dask_client=None, **_):
    """Run the chunks on Dask workers.

    With ``dask_client=None`` a LocalCluster of ``n_workers`` single-threaded
    worker *processes* is created (and closed afterwards).  Pass an existing
    Client to use your own cluster.

    dynamic: Dask's scheduler hands each task to the next free worker.
    static : every task is pinned to one worker up front
             (``workers=[...], allow_other_workers=False``).  A pinned task can
             NOT move if its worker dies, so use dynamic for fault tolerance.
    """
    try:
        from dask.distributed import Client, LocalCluster
    except ImportError as exc:
        raise RuntimeError(
            "Distributed mode needs Dask: pip install 'dask[distributed]'"
        ) from exc

    own = dask_client is None
    cluster = None
    if own:
        cluster = LocalCluster(n_workers=n_workers, threads_per_worker=1,
                               processes=True, dashboard_address=None)
        client = Client(cluster)
    else:
        client = dask_client
    futures = []
    try:
        client.wait_for_workers(1)
        yield {"kind": "ready"}
        done_q: queue.Queue = queue.Queue()
        addrs = sorted(client.scheduler_info()["workers"])
        owner = {}  # chunk_id -> worker address (static only)
        if scheduling == "static":
            for wid, jobs in enumerate(split_blocks(plan, len(addrs))):
                for cid, _n in jobs:
                    owner[cid] = addrs[wid]
        elif scheduling != "dynamic":
            raise ValueError(f"unknown scheduling {scheduling!r}")

        run_id = uuid.uuid4().hex[:8]
        for cid, n in plan:
            kw = {"key": f"mc-{run_id}-{cid}", "pure": False}
            if cid in owner:
                kw.update(workers=[owner[cid]], allow_other_workers=False)
            fut = client.submit(_dask_task, p, seed, cid, n, k_tail, **kw)
            futures.append(fut)
            # callbacks run on the client's IO thread; the queue hands them over
            fut.add_done_callback(done_q.put)

        received = 0
        while received < len(plan):
            try:
                fut = done_q.get(timeout=0.2)
            except queue.Empty:
                yield TICK
                continue
            received += 1
            if fut.status == "error":
                cid = int(fut.key.rsplit("-", 1)[1])
                yield {"kind": "error", "chunk_id": cid,
                       "error": repr(fut.exception())}
            else:
                yield {"kind": "result", "result": fut.result()}
            fut.release()
    finally:
        try:
            client.cancel(futures)
        except Exception:
            pass
        if own:
            client.close()
            cluster.close()
