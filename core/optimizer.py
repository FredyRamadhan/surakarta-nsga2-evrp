"""NSGA-II runner with a full glass-box process recorder.

In addition to the classic :class:`GenerationSnapshot` (the population *after*
environmental selection), the callback stores

* :class:`~core.nsga2_tracer.EnvironmentalSelectionSnapshot` objects --- the
  complete ``R_t = P_t k Q_t`` pool with ranks, crowding distances, survival
  mask and the boundary front, and
* :class:`~core.nsga2_tracer.ReproductionTrace` objects --- one parent pair and
  its SBX/PM offspring for every generation.

The tracer never modifies the optimisation trajectory.  When the callback is
attached, the only extra work is recording arrays, one sorting pass over
``2 * pop_size`` individuals, and the evaluation of two traced children.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.callback import Callback
from pymoo.optimize import minimize
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM

from config import SimConfig
from core.nsga2_tracer import (
    EnvironmentalSelectionSnapshot,
    ReproductionTrace,
    build_environmental_selection_snapshot,
    compute_hypervolume,
    crowded_tournament_pick,
    trace_sbx_and_pm,
)
from core.problem import EVRPTWProblem


@dataclass
class GenerationSnapshot:
    """Population cloud after environmental selection (``P_{t+1}``)."""

    gen: int
    X: np.ndarray          # (pop_size, N + 3)
    F: np.ndarray          # (pop_size, 2) -> [kwh, -net_income]
    ranks: np.ndarray      # 0 = first Pareto front
    crowding: np.ndarray   # crowding distance
    hypervolume: float     # hypervolume of the first front


def _hypervolume_reference(config: SimConfig) -> np.ndarray:
    """Worst-case reference point for the bi-objective normalisation."""
    ref_battery = max(24.0, float(config.battery_cap_kwh) * 40.0)
    return np.array([ref_battery, 50_000.0], dtype=float)


class TracingNSGA2(NSGA2):
    """NSGA-II subclass that remembers ``P_t`` and ``Q_t`` before survival.

    pymoo overwrites ``algorithm.pop`` with ``P_{t+1}`` inside ``_advance``.
    Capturing the two parent/offspring populations *before* calling the parent
    implementation gives the callback access to the exact ``R_t`` pool.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.trace_P = None
        self.trace_Q = None

    def _advance(self, infills=None, **kwargs):  # noqa: D401 - pymoo hook
        self.trace_P = self.pop
        self.trace_Q = infills
        super()._advance(infills=infills, **kwargs)


class HistoryCallback(Callback):
    """Record the population, the environmental selection and one mating event."""

    def __init__(
        self,
        ref_point: np.ndarray,
        xl: np.ndarray | None = None,
        xu: np.ndarray | None = None,
        *,
        crossover_eta: float = 15.0,
        mutation_eta: float = 20.0,
        seed: int = 42,
        trace_every: int = 1,
    ):
        super().__init__()
        self.ref_point = np.asarray(ref_point, dtype=float)
        self.xl = None if xl is None else np.asarray(xl, dtype=float)
        self.xu = None if xu is None else np.asarray(xu, dtype=float)
        self.crossover_eta = float(crossover_eta)
        self.mutation_eta = float(mutation_eta)
        self.seed = int(seed)
        self.trace_every = max(1, int(trace_every))

        self.history: list[GenerationSnapshot] = []
        self.selection_snapshots: list[EnvironmentalSelectionSnapshot] = []
        self.reproduction_traces: list[ReproductionTrace] = []

    # ------------------------------------------------------------------
    def _record_reproduction(
        self,
        algorithm,
        snapshot: EnvironmentalSelectionSnapshot,
    ) -> None:
        """Reproduce one tournament -> SBX -> PM event from ``P_t``."""
        n_parents = len(snapshot.P_X)
        if n_parents < 2 or self.xl is None or self.xu is None:
            return

        ranks = snapshot.R_ranks[:n_parents]
        crowding = snapshot.R_crowding[:n_parents]
        rng = np.random.default_rng(self.seed * 1_000_003 + int(snapshot.gen))
        a = crowded_tournament_pick(ranks, crowding, rng)
        b = crowded_tournament_pick(ranks, crowding, rng)

        trace = trace_sbx_and_pm(
            snapshot.P_X[a],
            snapshot.P_X[b],
            self.xl,
            self.xu,
            self.crossover_eta,
            self.mutation_eta,
            seed=self.seed * 7_919 + int(snapshot.gen),
            gen=int(snapshot.gen),
            parent1_idx=int(a),
            parent2_idx=int(b),
        )
        trace.parent1_F = snapshot.P_F[a].copy()
        trace.parent2_F = snapshot.P_F[b].copy()

        # Evaluate the two children with the real problem wrapper so that the
        # objective-space movement shown in the dashboard is exact.
        try:
            children = np.vstack(
                [trace.child1_mutated_X, trace.child2_mutated_X]
            )
            children_F = algorithm.problem.evaluate(
                children, return_values_of=["F"]
            )
            children_F = np.asarray(children_F, dtype=float)
            trace.child1_F = children_F[0].copy()
            trace.child2_F = children_F[1].copy()
        except Exception:  # pragma: no cover - tracing must never abort a run
            pass

        self.reproduction_traces.append(trace)

    # ------------------------------------------------------------------
    def notify(self, algorithm):
        gen = int(algorithm.n_gen)

        pop = algorithm.pop
        P = getattr(algorithm, "trace_P", None)
        Q = getattr(algorithm, "trace_Q", None)
        if P is None:
            P = pop
        if Q is None:
            Q = getattr(algorithm, "off", None)

        pop_X = np.asarray(pop.get("X"), dtype=float)
        pop_F = np.asarray(pop.get("F"), dtype=float)
        ranks = pop.get("rank")
        ranks = (
            np.zeros(len(pop_F), dtype=int)
            if ranks is None
            else np.asarray(ranks, dtype=int)
        )
        crowding = pop.get("crowding")
        crowding = (
            np.zeros(len(pop_F), dtype=float)
            if crowding is None
            else np.asarray(crowding, dtype=float)
        )

        first_front = pop_F[ranks == 0] if len(pop_F) else np.empty((0, 2))
        hv_value = compute_hypervolume(first_front, self.ref_point)

        self.history.append(
            GenerationSnapshot(
                gen=gen,
                X=pop_X.copy(),
                F=pop_F.copy(),
                ranks=ranks.copy(),
                crowding=crowding.copy(),
                hypervolume=hv_value,
            )
        )

        if Q is None or len(Q) == 0 or gen % self.trace_every != 0:
            return

        P_X = np.asarray(P.get("X"), dtype=float)
        P_F = np.asarray(P.get("F"), dtype=float)
        Q_X = np.asarray(Q.get("X"), dtype=float)
        Q_F = np.asarray(Q.get("F"), dtype=float)

        snapshot = build_environmental_selection_snapshot(
            gen=gen,
            P_X=P_X,
            P_F=P_F,
            Q_X=Q_X,
            Q_F=Q_F,
            survived_X=pop_X,
            survived_F=pop_F,
            ref_point=self.ref_point,
        )
        self.selection_snapshots.append(snapshot)
        self._record_reproduction(algorithm, snapshot)


def _non_dominated_indices(F: np.ndarray) -> np.ndarray:
    """Return indices of mutually non-dominated rows (2-D, both minimised)."""
    if len(F) == 0:
        return np.empty(0, dtype=int)
    order = np.lexsort((F[:, 1], F[:, 0]))
    keep: list[int] = []
    best_f2 = np.inf
    for idx in order:
        f2 = F[idx, 1]
        if f2 < best_f2 - 1e-12:
            keep.append(int(idx))
            best_f2 = f2
    return np.asarray(keep, dtype=int)


def run_nsga2(
    config: SimConfig,
    stations_df: pd.DataFrame,
    orders_df: pd.DataFrame,
    dist_matrix: np.ndarray,
    time_matrix: np.ndarray,
    *,
    trace_every: int = 1,
) -> tuple[
    list[GenerationSnapshot],
    list[EnvironmentalSelectionSnapshot],
    list[ReproductionTrace],
    np.ndarray,
    np.ndarray,
]:
    """Run NSGA-II and return the full glass-box record.

    Returns
    -------
    history
        One :class:`GenerationSnapshot` per generation (``P_{t+1}``).
    selection_snapshots
        One :class:`EnvironmentalSelectionSnapshot` per traced generation
        (``P_t``, ``Q_t``, ``R_t``, fronts, crowding, survival mask).
    reproduction_traces
        One :class:`ReproductionTrace` per traced generation.
    pareto_X, pareto_F
        Mutually non-dominated decision vectors / objectives, sorted by net
        income ascending (lowest income first).
    """
    problem = EVRPTWProblem(
        config=config,
        stations_df=stations_df,
        orders_df=orders_df,
        dist_matrix=dist_matrix,
        time_matrix=time_matrix,
    )

    callback = HistoryCallback(
        _hypervolume_reference(config),
        xl=problem.xl,
        xu=problem.xu,
        crossover_eta=config.crossover_eta,
        mutation_eta=config.mutation_eta,
        seed=config.seed,
        trace_every=trace_every,
    )
    mutation_prob = 1.0 / problem.n_var

    algorithm = TracingNSGA2(
        pop_size=int(config.pop_size),
        crossover=SBX(
            prob=float(config.crossover_prob),
            eta=float(config.crossover_eta),
        ),
        mutation=PM(prob=mutation_prob, eta=float(config.mutation_eta)),
        eliminate_duplicates=True,
    )

    result = minimize(
        problem,
        algorithm,
        ("n_gen", int(config.n_gen)),
        seed=int(config.seed),
        callback=callback,
        verbose=False,
        save_history=False,
    )

    F = np.asarray(result.F, dtype=float)
    X = np.asarray(result.X, dtype=float)

    keep = _non_dominated_indices(F)
    if len(keep) == 0:
        pareto_F = F.copy()
        pareto_X = X.copy()
    else:
        pareto_F = F[keep]
        pareto_X = X[keep]

    # Net income = -F[:, 1].  Ascending net income means descending F[:, 1].
    net_order = np.argsort(pareto_F[:, 1], kind="stable")[::-1]
    pareto_F = pareto_F[net_order]
    pareto_X = pareto_X[net_order]

    return (
        callback.history,
        callback.selection_snapshots,
        callback.reproduction_traces,
        pareto_X,
        pareto_F,
    )


__all__ = [
    "GenerationSnapshot",
    "HistoryCallback",
    "TracingNSGA2",
    "run_nsga2",
]
