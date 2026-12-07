"""NSGA-II runner with a generation-by-generation process recorder."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.callback import Callback
from pymoo.indicators.hv import HV
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.optimize import minimize

from config import SimConfig
from core.problem import EVRPTWProblem


@dataclass
class GenerationSnapshot:
    gen: int
    X: np.ndarray          # (pop_size, N + 3)
    F: np.ndarray          # (pop_size, 2) -> [kwh, -net_income]
    ranks: np.ndarray      # 0 = first Pareto front
    crowding: np.ndarray   # crowding distance
    hypervolume: float     # hypervolume of the first front


def _hypervolume_reference(config: SimConfig) -> np.ndarray:
    # Both objectives are minimised.  The reference point must be worse than
    # every realistic solution; penalty individuals are filtered separately.
    ref_battery = max(24.0, float(config.battery_cap_kwh) * 40.0)
    return np.array([ref_battery, 50_000.0], dtype=float)


class HistoryCallback(Callback):
    """Record population, ranks, crowding distance, and hypervolume each gen."""

    def __init__(self, ref_point: np.ndarray):
        super().__init__()
        self.ref_point = np.asarray(ref_point, dtype=float)
        self._hv = HV(ref_point=self.ref_point)
        self.history: list[GenerationSnapshot] = []

    @staticmethod
    def _front_hypervolume(front: np.ndarray, hv: HV) -> float:
        if front.size == 0:
            return 0.0
        # Remove penalty rows: 999 kWh / 999,999 IDR.  They are valid pymoo
        # values but not meaningful for a real hypervolume reference point.
        valid = front[(front[:, 0] < 900.0) & (front[:, 1] < 900_000.0)]
        if valid.size == 0:
            return 0.0
        try:
            return float(hv(valid))
        except Exception:
            return 0.0

    def notify(self, algorithm):
        pop = algorithm.pop
        X = np.asarray(pop.get("X"), dtype=float)
        F = np.asarray(pop.get("F"), dtype=float)
        ranks = pop.get("rank")
        if ranks is None:
            ranks = np.zeros(len(F), dtype=int)
        ranks = np.asarray(ranks, dtype=int)

        crowding = pop.get("crowding")
        if crowding is None:
            crowding = np.zeros(len(F), dtype=float)
        crowding = np.asarray(crowding, dtype=float)

        first_front = F[ranks == 0] if len(F) else np.empty((0, 2))
        hv_value = self._front_hypervolume(first_front, self._hv)

        self.history.append(
            GenerationSnapshot(
                gen=int(algorithm.n_gen),
                X=X.copy(),
                F=F.copy(),
                ranks=ranks.copy(),
                crowding=crowding.copy(),
                hypervolume=hv_value,
            )
        )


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
) -> tuple[list[GenerationSnapshot], np.ndarray, np.ndarray]:
    """Run NSGA-II and return history, Pareto decision vectors, Pareto objectives.

    The returned Pareto front is filtered to be strictly mutually
    non-dominated and sorted by **net income ascending** (lowest income first).
    """
    problem = EVRPTWProblem(
        config=config,
        stations_df=stations_df,
        orders_df=orders_df,
        dist_matrix=dist_matrix,
        time_matrix=time_matrix,
    )

    callback = HistoryCallback(_hypervolume_reference(config))
    mutation_prob = 1.0 / problem.n_var

    algorithm = NSGA2(
        pop_size=int(config.pop_size),
        crossover=SBX(prob=float(config.crossover_prob), eta=float(config.crossover_eta)),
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

    return callback.history, pareto_X, pareto_F


__all__ = ["GenerationSnapshot", "HistoryCallback", "run_nsga2"]
