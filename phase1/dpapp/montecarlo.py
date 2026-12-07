"""Problem: Monte Carlo risk simulation of an investment portfolio.

Everything that is *the problem* lives here and nothing here knows about
processes or Dask, so the three execution modes can share it unchanged.

Design decisions (these are the answers to the two "points to handle" in the
project statement, section 5):

1. Random seeds
   Scenario chunk ``i`` always uses the stream
   ``SeedSequence(entropy=seed, spawn_key=(i,))``.  This is exactly the i-th
   child of ``SeedSequence(seed).spawn(n_chunks)`` (a test checks it), but it
   can be rebuilt anywhere from ``(seed, i)`` alone, so we never ship
   generator objects between processes.  Streams are tied to *chunks*, not to
   workers, so the result does not depend on how chunks are assigned to
   workers: sequential, multi-core and distributed modes are bit-identical.

2. Combining results
   * mean / std / loss probability: each chunk returns (count, sum, M2,
     losses) and the main process merges them with ``math.fsum`` (exact,
     order independent).
   * VaR and the average of the worst 1%: these need a percentile of *all*
     results.  The global worst ``k`` values are always contained in the union
     of every chunk's own worst ``k`` values, so each chunk returns its
     ``min(chunk_size, k)`` worst portfolio returns and the main process keeps
     the overall worst ``k``.  The answer is exact, not an approximation, and
     the data sent back is much smaller than all the results.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

# --------------------------------------------------------------------------
# Problem definition
# --------------------------------------------------------------------------

_DEFAULT_CORR = (
    (1.00, 0.20, 0.10, 0.60),
    (0.20, 1.00, 0.30, 0.20),
    (0.10, 0.30, 1.00, 0.10),
    (0.60, 0.20, 0.10, 1.00),
)


@dataclass(frozen=True)
class Portfolio:
    """Portfolio of correlated assets following geometric Brownian motion."""

    names: tuple = ("Stocks", "Bonds", "Gold", "Real estate")
    weights: tuple = (0.40, 0.30, 0.15, 0.15)
    mu: tuple = (0.08, 0.03, 0.04, 0.06)  # expected annual return
    sigma: tuple = (0.20, 0.06, 0.15, 0.12)  # annual volatility
    corr: tuple = _DEFAULT_CORR
    horizon_years: float = 1.0
    initial_value: float = 1_000_000.0
    confidence: float = 0.95  # VaR level
    worst_fraction: float = 0.01  # "average of the worst 1% of scenarios"

    def __post_init__(self):
        d = len(self.weights)
        if d < 3:
            raise ValueError("the portfolio needs at least three assets")
        if not (len(self.names) == len(self.mu) == len(self.sigma) == d):
            raise ValueError("names, weights, mu and sigma must have the same length")
        if len(self.corr) != d or any(len(row) != d for row in self.corr):
            raise ValueError("corr must be a d x d matrix")
        if not math.isclose(sum(self.weights), 1.0, abs_tol=1e-9):
            raise ValueError("weights must sum to 1")
        if not 0 < self.confidence < 1 or not 0 < self.worst_fraction < 1:
            raise ValueError("confidence and worst_fraction must be in (0, 1)")
        _model(self)  # raises if the correlation matrix is not positive definite


@lru_cache(maxsize=32)
def _model(p: Portfolio):
    c = np.array(p.corr, dtype=float)
    if not np.allclose(c, c.T) or not np.allclose(np.diag(c), 1.0):
        raise ValueError("corr must be symmetric with ones on the diagonal")
    chol = np.linalg.cholesky(c)  # LinAlgError if not positive definite
    w = np.array(p.weights, dtype=float)
    mu = np.array(p.mu, dtype=float)
    sg = np.array(p.sigma, dtype=float)
    drift = (mu - 0.5 * sg**2) * p.horizon_years
    vol = sg * math.sqrt(p.horizon_years)
    return chol, w, drift, vol


def expected_mean_return(p: Portfolio) -> float:
    """Analytic mean of the portfolio return (used to validate the simulation)."""
    w = np.array(p.weights, dtype=float)
    mu = np.array(p.mu, dtype=float)
    return float(w @ np.expm1(mu * p.horizon_years))


# --------------------------------------------------------------------------
# Work division
# --------------------------------------------------------------------------


def make_plan(n_sims: int, chunk_size: int) -> list[tuple[int, int]]:
    """Split ``n_sims`` into ``(chunk_id, size)`` pairs.  The last chunk may be
    smaller; the sizes always add up to exactly ``n_sims``."""
    if n_sims < 1:
        raise ValueError("n_sims must be >= 1")
    if chunk_size < 1:
        raise ValueError("chunk_size must be >= 1")
    full, rest = divmod(n_sims, chunk_size)
    sizes = [chunk_size] * full + ([rest] if rest else [])
    return list(enumerate(sizes))


def _ceil_count(fraction: float, n: int) -> int:
    return max(1, math.ceil(round(fraction * n, 9)))


def tail_sizes(p: Portfolio, n_sims: int) -> tuple[int, int, int]:
    """(k_var, k_worst, k_tail): how many of the worst scenarios define the VaR,
    the worst-case average, and how many each chunk must return."""
    k_var = min(n_sims, _ceil_count(1.0 - p.confidence, n_sims))
    k_worst = min(n_sims, _ceil_count(p.worst_fraction, n_sims))
    return k_var, k_worst, max(k_var, k_worst)


# --------------------------------------------------------------------------
# The work done on one chunk (runs inside workers)
# --------------------------------------------------------------------------


def chunk_rng(seed: int, chunk_id: int) -> np.random.Generator:
    return np.random.Generator(
        np.random.PCG64(np.random.SeedSequence(entropy=seed, spawn_key=(chunk_id,)))
    )


def simulate_returns(p: Portfolio, seed: int, chunk_id: int, n: int) -> np.ndarray:
    """Portfolio return of ``n`` random market scenarios (steps 1 and 2)."""
    chol, w, drift, vol = _model(p)
    z = chunk_rng(seed, chunk_id).standard_normal((n, len(w)))
    log_ret = drift + vol * (z @ chol.T)  # correlated log returns
    return np.expm1(log_ret) @ w  # asset returns -> portfolio return


def _worst(values: np.ndarray, k: int) -> np.ndarray:
    return values if values.size <= k else np.partition(values, k - 1)[:k]


def run_chunk(p: Portfolio, seed: int, chunk_id: int, n: int, k_tail: int) -> dict:
    """Simulate one chunk and return the small partial result described in the
    module docstring.  Timing is recorded here so every mode reports the same
    thing."""
    start = time.time()
    port = simulate_returns(p, seed, chunk_id, n)
    mean = float(port.mean())
    out = {
        "chunk_id": chunk_id,
        "n": int(n),
        "sum": float(port.sum()),
        "m2": float(((port - mean) ** 2).sum()),
        "n_loss": int((port < 0.0).sum()),
        "tail": _worst(port, k_tail),
    }
    out["start"], out["end"] = start, time.time()
    return out


# --------------------------------------------------------------------------
# Merging partial results (runs in the main process)
# --------------------------------------------------------------------------


class Accumulator:
    """Collects chunk results (in any order) and produces the final statistics."""

    def __init__(self, p: Portfolio, n_sims: int, n_chunks: int):
        self.p, self.n_sims, self.n_chunks = p, n_sims, n_chunks
        self.k_var, self.k_worst, self.k_tail = tail_sizes(p, n_sims)
        self._scalars: dict[int, tuple] = {}
        self._tails: list[np.ndarray] = []
        self._tail_len = 0
        self.duplicates = 0

    def add(self, r: dict) -> None:
        cid = r["chunk_id"]
        if cid in self._scalars:  # e.g. a task that was re-run after a failure
            self.duplicates += 1
            return
        self._scalars[cid] = (r["n"], r["sum"], r["m2"], r["n_loss"])
        self._tails.append(r["tail"])
        self._tail_len += r["tail"].size
        if self._tail_len > 2 * self.k_tail:  # keep memory bounded
            self._prune()

    def _prune(self) -> None:
        merged = _worst(np.concatenate(self._tails), self.k_tail)
        self._tails, self._tail_len = [merged], merged.size

    def finalize(self) -> dict:
        if sorted(self._scalars) != list(range(self.n_chunks)):
            missing = set(range(self.n_chunks)) - set(self._scalars)
            raise ValueError(f"missing results for {len(missing)} chunk(s)")
        rows = [self._scalars[i] for i in range(self.n_chunks)]
        n = sum(r[0] for r in rows)
        if n != self.n_sims:
            raise ValueError(f"simulated {n} scenarios, expected {self.n_sims}")

        mean = math.fsum(r[1] for r in rows) / n
        m2 = math.fsum(r[2] for r in rows) + math.fsum(
            r[0] * (r[1] / r[0] - mean) ** 2 for r in rows
        )  # Chan et al. parallel variance
        std = math.sqrt(m2 / (n - 1)) if n > 1 else 0.0

        worst = np.sort(_worst(np.concatenate(self._tails), self.k_tail))
        var = -float(worst[self.k_var - 1])
        cvar = -float(worst[: self.k_worst].mean())
        v0 = self.p.initial_value
        return {
            "n_sims": n,
            "mean_return": mean,
            "std_return": std,
            "std_error": std / math.sqrt(n),
            "prob_loss": sum(r[3] for r in rows) / n,
            "var": var,
            "cvar": cvar,
            "var_value": var * v0,
            "cvar_value": cvar * v0,
            "confidence": self.p.confidence,
            "worst_fraction": self.p.worst_fraction,
        }
