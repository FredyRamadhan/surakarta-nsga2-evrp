"""Glass-box tracing utilities for NSGA-II.

This module is the *teaching* counterpart of :mod:`core.optimizer`.  It contains

* transparent dataclasses that capture every generational mechanic
  (:class:`ReproductionTrace`, :class:`EnvironmentalSelectionSnapshot`),
* pure-Python/NumPy reference implementations of the two mathematical
  cornerstones of NSGA-II --- *fast non-dominated sorting* (Deb et al., 2002)
  and *crowding distance* --- that are cross-checked against ``pymoo`` in the
  test-suite and the notebook,
* a deterministic SBX + polynomial-mutation reference step that lets a reader
  inspect every gene delta, and
* the *knee point* selector used for the balanced driver strategy.

Nothing in this module changes the optimisation itself; the callback in
``core/optimizer.py`` simply records what already happened.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class ReproductionTrace:
    """One recorded parent pair and the offspring it produced.

    All ``X`` arrays have length ``N + 3`` (order priorities + three policy
    genes).  ``*_F`` arrays store the bi-objective values ``[kWh, -IDR]``.
    """

    gen: int
    parent1_idx: int
    parent2_idx: int
    parent1_X: np.ndarray
    parent2_X: np.ndarray
    parent1_F: np.ndarray
    parent2_F: np.ndarray
    child1_crossover_X: np.ndarray   # after SBX, before PM
    child2_crossover_X: np.ndarray
    child1_mutated_X: np.ndarray     # after PM
    child2_mutated_X: np.ndarray
    child1_F: np.ndarray
    child2_F: np.ndarray
    sbx_changed_mask: np.ndarray     # True where SBX altered a gene
    pm_changed_mask: np.ndarray      # True where PM altered a gene


@dataclass
class EnvironmentalSelectionSnapshot:
    """The complete ``R_t = P_t u Q_t`` -> ``P_{t+1}`` selection event."""

    gen: int
    P_X: np.ndarray                  # parent population (pop_size, N + 3)
    P_F: np.ndarray                  # parent objectives (pop_size, 2)
    Q_X: np.ndarray                  # offspring population (pop_size, N + 3)
    Q_F: np.ndarray                  # offspring objectives (pop_size, 2)
    R_X: np.ndarray                  # combined pool (2 * pop_size, N + 3)
    R_F: np.ndarray                  # combined objectives (2 * pop_size, 2)
    R_origin: np.ndarray             # "Parent (P_t)" / "Offspring (Q_t)"
    R_ranks: np.ndarray              # 0 = F1, 1 = F2, ...
    R_crowding: np.ndarray           # crowding distance in R_t
    survived_mask: np.ndarray        # True if the point entered P_{t+1}
    boundary_front_rank: int         # front where the crowding cut happens
    hypervolume: float               # HV of the first front in R_t


# ---------------------------------------------------------------------------
# 1. Fast non-dominated sorting (Deb et al., 2002)
# ---------------------------------------------------------------------------


def fast_non_dominated_sort(F: np.ndarray) -> list[list[int]]:
    """Partition ``F`` into Pareto fronts ``F_1, F_2, ...`` (both objectives min).

    The implementation follows the classic ``O(M N^2)`` scheme:

    * ``n_p`` counts how many solutions dominate solution ``p``,
    * ``S_p`` stores the solutions dominated by ``p``.

    All solutions with ``n_p == 0`` form the first front.  Removing them
    decreases ``n_p`` of every solution they dominated; new zeros form the next
    front, and so on.

    Parameters
    ----------
    F:
        Objective matrix of shape ``(n_solutions, n_objectives)``.  The problem
        itself is bi-objective, but the routine is generic.

    Returns
    -------
    list[list[int]]
        A list of fronts, each front a list of row indices (ascending order).
    """
    F = np.asarray(F, dtype=float)
    n = len(F)
    if n == 0:
        return []

    # Domination matrix: D[i, j] is True when i strictly Pareto-dominates j.
    # The vectorised comparison is the same O(M N^2) definition as the loops
    # n_p and S_p in the paper, just expressed with NumPy for speed.
    no_worse = np.all(F[:, None, :] <= F[None, :, :], axis=2)
    strictly_better = np.any(F[:, None, :] < F[None, :, :], axis=2)
    dominates = no_worse & strictly_better

    n_p = dominates.sum(axis=0)               # how many dominate each point
    S_p = [np.flatnonzero(dominates[i]).tolist() for i in range(n)]

    fronts: list[list[int]] = []
    current = [i for i in range(n) if n_p[i] == 0]
    while current:
        fronts.append(current)
        next_front: list[int] = []
        for p in current:
            for q in S_p[p]:
                n_p[q] -= 1
                if n_p[q] == 0:
                    next_front.append(q)
        current = next_front
    return fronts


# ---------------------------------------------------------------------------
# 2. Crowding distance
# ---------------------------------------------------------------------------


def calculate_crowding_distance(F_front: np.ndarray) -> np.ndarray:
    """Crowding distance of one front (larger = less crowded = preferred).

    For every objective the front is sorted.  Boundary solutions receive an
    infinite distance.  Every interior solution receives the normalised gap
    between its two neighbours::

        d_i = sum_m (f_m(i+1) - f_m(i-1)) / (f_m^max - f_m^min)

    To stay numerically identical to ``pymoo`` the sum is divided by the number
    of objectives ``M`` (pymoo uses the mean instead of the sum).  When an
    objective is constant its contribution is zero, which is exactly what
    pymoo's ``NaN -> 0`` normalisation does.
    """
    F = np.asarray(F_front, dtype=float)
    n, m = F.shape
    if n == 0:
        return np.empty(0, dtype=float)

    distance = np.zeros(n, dtype=float)
    for k in range(m):
        order = np.argsort(F[:, k], kind="mergesort")
        values = F[order, k]
        span = float(values[-1] - values[0])
        if span <= 0.0:
            continue  # constant objective -> no diversity contribution
        contribution = np.zeros(n, dtype=float)
        if n > 1:
            contribution[0] = np.inf
            contribution[-1] = np.inf
        if n > 2:
            contribution[1:-1] = (values[2:] - values[:-2]) / span
        distance[order] += contribution
    return distance / max(m, 1)


# ---------------------------------------------------------------------------
# 3. SBX + polynomial mutation reference trace
# ---------------------------------------------------------------------------


def _clamp(value: float, lo: float, hi: float) -> float:
    return float(min(hi, max(lo, value)))


def _sbx_pair(
    p1: np.ndarray,
    p2: np.ndarray,
    xl: np.ndarray,
    xu: np.ndarray,
    eta: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulated Binary Crossover for one parent pair (canonical Deb formula).

    Each gene is recombined independently with probability 0.5.  The spread
    factor ``beta_q`` is sampled from the polynomial distribution governed by
    the distribution index ``eta``: values close to 1 create offspring near the
    parents, larger ``eta`` keeps them even closer.
    """
    n = len(p1)
    c1 = p1.copy()
    c2 = p2.copy()
    candidate = (rng.random(n) < 0.5) & (np.abs(p1 - p2) > 1e-14)
    candidate &= xu > xl

    for j in np.flatnonzero(candidate):
        y1 = float(min(p1[j], p2[j]))
        y2 = float(max(p1[j], p2[j]))
        span = y2 - y1
        lo, hi = float(xl[j]), float(xu[j])
        u = float(rng.random())

        # Lower child -----------------------------------------------------
        beta = 1.0 + 2.0 * (y1 - lo) / span
        alpha = 2.0 - beta ** (-(eta + 1.0))
        if u <= 1.0 / alpha:
            beta_q = (u * alpha) ** (1.0 / (eta + 1.0))
        else:
            beta_q = (1.0 / (2.0 - u * alpha)) ** (1.0 / (eta + 1.0))
        child_low = 0.5 * ((y1 + y2) - beta_q * span)

        # Upper child -----------------------------------------------------
        beta = 1.0 + 2.0 * (hi - y2) / span
        alpha = 2.0 - beta ** (-(eta + 1.0))
        if u <= 1.0 / alpha:
            beta_q = (u * alpha) ** (1.0 / (eta + 1.0))
        else:
            beta_q = (1.0 / (2.0 - u * alpha)) ** (1.0 / (eta + 1.0))
        child_high = 0.5 * ((y1 + y2) + beta_q * span)

        # Copy the smaller child to the parent that carried the smaller gene.
        if p1[j] <= p2[j]:
            c1[j] = _clamp(child_low, lo, hi)
            c2[j] = _clamp(child_high, lo, hi)
        else:
            c1[j] = _clamp(child_high, lo, hi)
            c2[j] = _clamp(child_low, lo, hi)
    return c1, c2


def _polynomial_mutation(
    x: np.ndarray,
    xl: np.ndarray,
    xu: np.ndarray,
    eta: float,
    prob: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Polynomial Mutation (PM) for one chromosome.

    Each gene mutates with probability ``prob`` (``1 / n_genes`` by default,
    matching pymoo).  The perturbation ``delta_q`` is drawn from the polynomial
    distribution and scaled by the gene's bound width.
    """
    n = len(x)
    y = x.copy()
    exponent = 1.0 / (eta + 1.0)
    for j in range(n):
        if xu[j] <= xl[j] or rng.random() >= prob:
            continue
        width = float(xu[j] - xl[j])
        delta1 = (x[j] - xl[j]) / width
        delta2 = (xu[j] - x[j]) / width
        u = float(rng.random())
        if u <= 0.5:
            value = 2.0 * u + (1.0 - 2.0 * u) * (1.0 - delta1) ** (eta + 1.0)
            delta_q = value**exponent - 1.0
        else:
            value = 2.0 * (1.0 - u) + 2.0 * (u - 0.5) * (1.0 - delta2) ** (eta + 1.0)
            delta_q = 1.0 - value**exponent
        y[j] = _clamp(x[j] + delta_q * width, float(xl[j]), float(xu[j]))
    return y


def trace_sbx_and_pm(
    p1: np.ndarray,
    p2: np.ndarray,
    xl: np.ndarray,
    xu: np.ndarray,
    eta_c: float,
    eta_m: float,
    seed: int,
    *,
    gen: int = 0,
    parent1_idx: int = 0,
    parent2_idx: int = 1,
    prob_var: float = 0.5,
    prob_mut: float | None = None,
) -> ReproductionTrace:
    """Execute one deterministic SBX + PM step and return every intermediate.

    The function is deliberately free of any dependency on the optimiser state
    (except the gene bounds).  Passing the same ``seed`` always yields the same
    parents -> crossover children -> mutated children trace.
    """
    p1 = np.asarray(p1, dtype=float).ravel()
    p2 = np.asarray(p2, dtype=float).ravel()
    xl = np.asarray(xl, dtype=float).ravel()
    xu = np.asarray(xu, dtype=float).ravel()
    n = len(p1)
    if prob_mut is None:
        prob_mut = 1.0 / max(n, 1)

    rng = np.random.default_rng(int(seed))
    c1, c2 = _sbx_pair(p1, p2, xl, xu, float(eta_c), rng)

    # Draw a second independent stream for PM so that the crossover trace is
    # not disturbed by the mutation random numbers.
    rng_m = np.random.default_rng(int(seed) + 1)
    m1 = _polynomial_mutation(c1, xl, xu, float(eta_m), float(prob_mut), rng_m)
    m2 = _polynomial_mutation(c2, xl, xu, float(eta_m), float(prob_mut), rng_m)

    return ReproductionTrace(
        gen=int(gen),
        parent1_idx=int(parent1_idx),
        parent2_idx=int(parent2_idx),
        parent1_X=p1.copy(),
        parent2_X=p2.copy(),
        parent1_F=np.full(2, np.nan),
        parent2_F=np.full(2, np.nan),
        child1_crossover_X=c1,
        child2_crossover_X=c2,
        child1_mutated_X=m1,
        child2_mutated_X=m2,
        child1_F=np.full(2, np.nan),
        child2_F=np.full(2, np.nan),
        sbx_changed_mask=(c1 != p1) | (c2 != p2),
        pm_changed_mask=(m1 != c1) | (m2 != c2),
    )


# ---------------------------------------------------------------------------
# 4. Knee point
# ---------------------------------------------------------------------------


def select_knee_point(pareto_F: np.ndarray) -> int:
    """Return the balanced knee point of a bi-objective Pareto front.

    ``pareto_F`` stores ``[energy_kWh, -net_income_IDR]`` (both minimised).
    Energy and negated income are min-max normalised to ``[0, 1]`` and the
    solution closest to the Utopia point ``(0, 0)`` is selected.
    """
    F = np.asarray(pareto_F, dtype=float)
    if len(F) == 0:
        return 0
    energy = F[:, 0]
    neg_income = F[:, 1]

    def _normalise(values: np.ndarray) -> np.ndarray:
        span = float(np.ptp(values))
        if span <= 1e-12:
            return np.zeros_like(values)
        return (values - values.min()) / span

    e = _normalise(energy)
    i = _normalise(neg_income)
    return int(np.argmin(np.sqrt(e**2 + i**2)))


# ---------------------------------------------------------------------------
# 5. Snapshot construction helpers
# ---------------------------------------------------------------------------


def penalty_mask(F: np.ndarray) -> np.ndarray:
    """True for objective rows that are not real (the ``(999, 999999)`` penalty)."""
    F = np.asarray(F, dtype=float)
    return (F[:, 0] >= 900.0) | (F[:, 1] >= 900_000.0)


def compute_hypervolume(F_front: np.ndarray, ref_point: np.ndarray) -> float:
    """Hypervolume of a bi-objective minimisation front (penalty rows removed)."""
    F = np.asarray(F_front, dtype=float)
    if len(F) == 0:
        return 0.0
    valid = F[~penalty_mask(F)]
    if len(valid) == 0:
        return 0.0
    from pymoo.indicators.hv import HV

    try:
        return float(HV(ref_point=np.asarray(ref_point, dtype=float))(valid))
    except Exception:  # pragma: no cover - defensive
        return 0.0


def _match_survivors(
    R_X: np.ndarray,
    R_F: np.ndarray,
    survived_X: np.ndarray,
    survived_F: np.ndarray,
) -> np.ndarray:
    """Map the survivors of ``P_{t+1}`` back onto rows of ``R_t``."""
    mask = np.zeros(len(R_X), dtype=bool)
    used = np.zeros(len(R_X), dtype=bool)
    for x, f in zip(np.asarray(survived_X), np.asarray(survived_F)):
        same_x = np.all(np.isclose(R_X, x, rtol=0.0, atol=1e-12), axis=1)
        same_f = np.all(np.isclose(R_F, f, rtol=0.0, atol=1e-6), axis=1)
        hits = np.flatnonzero((~used) & same_x & same_f)
        if len(hits) == 0:  # objective tolerance fallback
            hits = np.flatnonzero((~used) & same_x)
        if len(hits):
            used[hits[0]] = True
            mask[hits[0]] = True
    return mask


def build_environmental_selection_snapshot(
    gen: int,
    P_X: np.ndarray,
    P_F: np.ndarray,
    Q_X: np.ndarray,
    Q_F: np.ndarray,
    survived_X: np.ndarray,
    survived_F: np.ndarray,
    ref_point: np.ndarray,
) -> EnvironmentalSelectionSnapshot:
    """Build the full ``R_t -> P_{t+1}`` bookkeeping for one generation."""
    P_X = np.asarray(P_X, dtype=float)
    P_F = np.asarray(P_F, dtype=float)
    Q_X = np.asarray(Q_X, dtype=float)
    Q_F = np.asarray(Q_F, dtype=float)

    R_X = np.vstack([P_X, Q_X])
    R_F = np.vstack([P_F, Q_F])
    R_origin = np.array(
        ["Parent (P_t)"] * len(P_X) + ["Offspring (Q_t)"] * len(Q_X), dtype=object
    )

    fronts = fast_non_dominated_sort(R_F)
    R_ranks = np.full(len(R_F), -1, dtype=int)
    R_crowding = np.zeros(len(R_F), dtype=float)
    for rank, front in enumerate(fronts):
        R_ranks[front] = rank
        R_crowding[front] = calculate_crowding_distance(R_F[front])

    pop_size = len(P_X)
    cumulative = 0
    boundary = max(len(fronts) - 1, 0)
    for rank, front in enumerate(fronts):
        cumulative += len(front)
        if cumulative >= pop_size:
            boundary = rank
            break

    survived_mask = _match_survivors(R_X, R_F, survived_X, survived_F)
    first_front = R_F[R_ranks == 0] if len(R_F) else np.empty((0, 2))
    return EnvironmentalSelectionSnapshot(
        gen=int(gen),
        P_X=P_X.copy(),
        P_F=P_F.copy(),
        Q_X=Q_X.copy(),
        Q_F=Q_F.copy(),
        R_X=R_X,
        R_F=R_F,
        R_origin=R_origin,
        R_ranks=R_ranks,
        R_crowding=R_crowding,
        survived_mask=survived_mask,
        boundary_front_rank=int(boundary),
        hypervolume=compute_hypervolume(first_front, ref_point),
    )


def crowded_tournament_pick(
    ranks: np.ndarray,
    crowding: np.ndarray,
    rng: np.random.Generator,
) -> int:
    """Binary tournament: lower rank wins, crowding breaks ties.

    This is the *crowded comparison operator* ``prec_n`` used by NSGA-II.
    """
    n = len(ranks)
    a, b = (int(v) for v in rng.integers(0, n, size=2))
    if ranks[a] < ranks[b]:
        return a
    if ranks[b] < ranks[a]:
        return b
    if crowding[a] > crowding[b]:
        return a
    if crowding[b] > crowding[a]:
        return b
    return a if rng.random() < 0.5 else b


__all__ = [
    "EnvironmentalSelectionSnapshot",
    "ReproductionTrace",
    "build_environmental_selection_snapshot",
    "calculate_crowding_distance",
    "compute_hypervolume",
    "crowded_tournament_pick",
    "fast_non_dominated_sort",
    "penalty_mask",
    "select_knee_point",
    "trace_sbx_and_pm",
]
