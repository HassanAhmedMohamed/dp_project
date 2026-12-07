"""The three execution modes.

Each mode is a *generator* that yields events to the engine:

    {"kind": "ready"}                      workers are up, computation starts
    {"kind": "result", "result": r}        one finished chunk (montecarlo.run_chunk)
    {"kind": "error", "chunk_id": i, "error": "..."}   one chunk could not be computed
    {"kind": "tick", "workers": n}         nothing finished; lets the engine check
                                           Stop and refresh the Live Monitor
    {"kind": "event", "type": t, "detail": {...}}
                                           something worth showing: failure_injected,
                                           worker_lost, worker_joined, recovered

The engine consumes the events, so progress, the Stop button, monitoring and the
merging of partial results are written once and are identical for all modes.
When the engine stops early it closes the generator and the ``finally`` blocks
below shut the workers down.

``inject`` (None or a fraction in (0, 1)) kills one worker process after that
fraction of the chunks has finished.  It is used for the fault-tolerance
scenario (statement 6.4).
"""
from __future__ import annotations

import multiprocessing as mp
import os
import queue
import time
import uuid
from multiprocessing.connection import wait as conn_wait

import psutil

from .montecarlo import Portfolio, assign_static, run_chunk


def _tick(workers) -> dict:
    return {"kind": "tick", "workers": workers}


def _event(kind: str, **detail) -> dict:
    return {"kind": "event", "type": kind, "detail": detail}


def _order(plan: list, balancing: str) -> list:
    """Dynamic scheduling queue order.  LPT = largest chunks first, which keeps
    the small chunks for the end where they fill the gaps."""
    return sorted(plan, key=lambda j: (-j[1], j[0])) if balancing == "lpt" else list(plan)


# --------------------------------------------------------------------------
# Mode 1: sequential (reference)
# --------------------------------------------------------------------------


def iter_sequential(p: Portfolio, plan, seed, k_tail, **_):
    yield {"kind": "ready"}
    for cid, n in plan:
        r = run_chunk(p, seed, cid, n, k_tail)
        r["worker"] = "main"
        yield {"kind": "result", "result": r}
        yield _tick(1)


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


def _static_worker(wid, p, seed, k_tail, jobs, conn):
    name = f"static-{wid}"
    try:
        for cid, n in jobs:
            try:
                r = run_chunk(p, seed, cid, n, k_tail)
                r["worker"] = name
                conn.send(r)
            except Exception as exc:
                conn.send({"error": repr(exc), "chunk_id": cid})
    finally:
        conn.close()


def _as_event(r: dict) -> dict:
    if "error" in r:
        return {"kind": "error", "chunk_id": r["chunk_id"], "error": r["error"]}
    return {"kind": "result", "result": r}


def iter_multicore(p: Portfolio, plan, seed, k_tail, n_workers, scheduling,
                   balancing="none", inject=None, **_):
    ctx = mp.get_context("spawn")
    if scheduling == "dynamic":
        if inject:
            raise ValueError(
                "failure injection in multi-core mode needs scheduling='static': "
                "a crashed multiprocessing.Pool worker loses its task and the "
                "pool waits for it forever")
        yield from _multicore_dynamic(ctx, p, plan, seed, k_tail, n_workers, balancing)
    elif scheduling == "static":
        yield from _multicore_static(ctx, p, plan, seed, k_tail, n_workers, balancing, inject)
    else:
        raise ValueError(f"unknown scheduling {scheduling!r}")


def _multicore_dynamic(ctx, p, plan, seed, k_tail, n_workers, balancing):
    """Dynamic: a free worker takes the next chunk from a shared queue."""
    pool = ctx.Pool(n_workers, initializer=_pool_init, initargs=(p, seed, k_tail))
    try:
        yield {"kind": "ready"}
        it = pool.imap_unordered(_pool_task, _order(plan, balancing), chunksize=1)
        for _ in plan:
            while True:
                try:
                    r = it.next(timeout=0.2)
                    break
                except mp.TimeoutError:
                    try:
                        alive = sum(pr.is_alive() for pr in pool._pool)
                    except Exception:
                        alive = n_workers
                    yield _tick(alive)
            yield _as_event(r)
        pool.close()
        pool.join()
    finally:
        pool.terminate()


def _multicore_static(ctx, p, plan, seed, k_tail, n_workers, balancing, inject):
    """Static: every chunk is assigned to a worker before execution starts.
    Each worker has its own pipe, so one crashed worker cannot block the others."""
    blocks = assign_static(plan, n_workers, balancing)
    procs: dict[int, mp.Process] = {}
    conns: dict = {}  # reader connection -> worker id
    try:
        for wid, jobs in enumerate(blocks):
            if not jobs:  # more workers than chunks: the extra workers get nothing
                continue
            rd, wr = ctx.Pipe(duplex=False)
            pr = ctx.Process(target=_static_worker,
                             args=(wid, p, seed, k_tail, jobs, wr), daemon=True)
            pr.start()
            wr.close()  # the parent must drop its copy so a dead worker gives EOF
            procs[wid], conns[rd] = pr, wid
        yield {"kind": "ready"}

        done_ids: set[int] = set()
        reported: set[int] = set()
        injected = False
        kill_after = max(1, int(inject * len(plan))) if inject else None
        while conns:
            ready = conn_wait(list(conns), timeout=0.2)
            yield _tick(sum(pr.is_alive() for pr in procs.values()))
            for conn in ready:
                wid = conns[conn]
                try:
                    r = conn.recv()
                except Exception:  # EOF: the worker finished, or died
                    del conns[conn]
                    conn.close()
                    procs[wid].join(timeout=2)
                    if procs[wid].exitcode not in (0, None) and wid not in reported:
                        reported.add(wid)
                        lost = [c for c, _n in blocks[wid] if c not in done_ids]
                        yield _event("worker_lost", worker=f"static-{wid}",
                                     exitcode=procs[wid].exitcode, lost_chunks=lost)
                    continue
                if "chunk_id" in r:
                    done_ids.add(r["chunk_id"])
                yield _as_event(r)
                if kill_after and not injected and len(done_ids) >= kill_after:
                    injected = True
                    pending = {w: [c for c, _n in blocks[w] if c not in done_ids]
                               for w in procs if procs[w].is_alive()}
                    victim = max(pending, key=lambda w: len(pending[w]), default=None)
                    if victim is not None and pending[victim]:
                        pid = procs[victim].pid
                        procs[victim].kill()
                        yield _event("failure_injected", worker=f"static-{victim}",
                                     pid=pid, in_flight=pending[victim])
        # Everything that was assigned but never arrived is lost: static
        # scheduling has no way to give it to another worker.
        for cid, _n in plan:
            if cid not in done_ids:
                yield {"kind": "error", "chunk_id": cid,
                       "error": "its worker died and static scheduling cannot reassign it"}
        for pr in procs.values():
            pr.join(timeout=5)
    finally:
        for pr in procs.values():
            if pr.is_alive():
                pr.terminate()
            pr.join(timeout=5)
        for conn in conns:
            conn.close()


# --------------------------------------------------------------------------
# Mode 3: distributed (Dask Distributed)
# --------------------------------------------------------------------------


def _dask_task(p, seed, cid, n, k_tail):
    r = run_chunk(p, seed, cid, n, k_tail)
    try:
        from distributed import get_worker

        # the address (not the name) tells a crashed worker from its replacement
        r["worker"] = str(get_worker().address)
    except Exception:
        r["worker"] = "dask"
    return r


def iter_distributed(p: Portfolio, plan, seed, k_tail, n_workers, scheduling,
                     balancing="none", inject=None, dask_client=None, **_):
    """Run the chunks on Dask workers.

    With ``dask_client=None`` a LocalCluster of ``n_workers`` single-threaded
    worker *processes* is created (and closed afterwards).  Pass an existing
    Client to use your own cluster.

    dynamic: Dask's scheduler hands each task to the next free worker.
    static : every task is pinned to one worker up front
             (``workers=[...], allow_other_workers=False``).  A pinned task can
             NOT move if its worker dies, so failure injection needs dynamic.
    """
    try:
        from dask.distributed import Client, LocalCluster
    except ImportError as exc:
        raise RuntimeError(
            "Distributed mode needs Dask: pip install 'dask[distributed]'"
        ) from exc
    if scheduling not in ("static", "dynamic"):
        raise ValueError(f"unknown scheduling {scheduling!r}")
    if inject and scheduling != "dynamic":
        raise ValueError("failure injection needs scheduling='dynamic' "
                         "(pinned tasks cannot move to another worker)")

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
        known = set(client.scheduler_info()["workers"])
        owner = {}  # chunk_id -> worker address (static only)
        if scheduling == "static":
            addrs = sorted(known)
            for wid, jobs in enumerate(assign_static(plan, len(addrs), balancing)):
                for cid, _n in jobs:
                    owner[cid] = addrs[wid]

        run_id = uuid.uuid4().hex[:8]
        for cid, n in _order(plan, balancing):
            kw = {"key": f"mc-{run_id}-{cid}", "pure": False}
            if cid in owner:
                kw.update(workers=[owner[cid]], allow_other_workers=False)
            fut = client.submit(_dask_task, p, seed, cid, n, k_tail, **kw)
            futures.append(fut)
            # callbacks run on the client's IO thread; the queue hands them over
            fut.add_done_callback(done_q.put)

        received, last_poll = 0, 0.0
        kill_after = max(1, int(inject * len(plan))) if inject else None
        victim, pending_rescue, rescued = None, set(), {}
        while received < len(plan):
            try:
                fut = done_q.get(timeout=0.2)
            except queue.Empty:
                fut = None
            if time.time() - last_poll > 0.5:  # watch the cluster membership
                last_poll = time.time()
                now = set(client.scheduler_info()["workers"])
                for addr in sorted(known - now):
                    yield _event("worker_lost", worker=addr)
                for addr in sorted(now - known):
                    yield _event("worker_joined", worker=addr)
                known = now
                yield _tick(len(now))
            if fut is None:
                continue
            received += 1
            if fut.status == "error":
                cid = int(fut.key.rsplit("-", 1)[1])
                yield {"kind": "error", "chunk_id": cid, "error": repr(fut.exception())}
            else:
                r = fut.result()
                yield {"kind": "result", "result": r}
                cid = r["chunk_id"]
                if cid in pending_rescue:
                    pending_rescue.discard(cid)
                    if r["worker"] != victim:
                        rescued[cid] = r["worker"]
                        if not pending_rescue and rescued:
                            yield _event("recovered", tasks=sorted(rescued),
                                         workers=sorted(set(rescued.values())))
            fut.release()

            if kill_after and victim is None and received >= kill_after:
                busy = client.processing()  # {worker address: [task keys]}
                busy = {a: ks for a, ks in busy.items() if ks}
                if busy:
                    victim = max(busy, key=lambda a: len(busy[a]))
                    in_flight = [int(k.rsplit("-", 1)[1]) for k in busy[victim]]
                    try:
                        pid = client.run(os.getpid, workers=[victim])[victim]
                        psutil.Process(pid).kill()  # a real crash (SIGKILL)
                    except Exception as exc:
                        yield _event("injection_failed", error=repr(exc))
                    else:
                        pending_rescue = set(in_flight)
                        yield _event("failure_injected", worker=victim, pid=pid,
                                     in_flight=sorted(in_flight))
    finally:
        try:
            client.cancel(futures)
        except Exception:
            pass
        if own:
            client.close()
            cluster.close()
