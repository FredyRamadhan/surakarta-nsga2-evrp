"""pymoo problem wrapper around the deterministic shift decoder."""

from __future__ import annotations

import numpy as np
import pandas as pd
from pymoo.core.problem import ElementwiseProblem

from config import SimConfig
from core.simulator import SimulationResult, decode_and_simulate


class EVRPTWProblem(ElementwiseProblem):
    """Bi-objective problem: minimise kWh consumed and maximise net income."""

    def __init__(
        self,
        config: SimConfig,
        stations_df: pd.DataFrame,
        orders_df: pd.DataFrame,
        dist_matrix: np.ndarray,
        time_matrix: np.ndarray,
    ):
        self.config = config
        self.stations_df = stations_df
        self.orders_df = orders_df
        self.dist_matrix = dist_matrix
        self.time_matrix = time_matrix
        self.n_orders = len(orders_df)

        n_var = self.n_orders + 3
        xl = np.zeros(n_var, dtype=float)
        xu = np.ones(n_var, dtype=float)
        xl[self.n_orders] = 0.20
        xu[self.n_orders] = 0.85
        xl[self.n_orders + 1] = 0.15
        xu[self.n_orders + 1] = 0.45
        xl[self.n_orders + 2] = 0.60
        xu[self.n_orders + 2] = 1.00

        super().__init__(n_var=n_var, n_obj=2, xl=xl, xu=xu)

    def evaluate_chromosome(self, x: np.ndarray, record_events: bool = False) -> SimulationResult:
        return decode_and_simulate(
            chromosome=x,
            stations_df=self.stations_df,
            orders_df=self.orders_df,
            dist_matrix=self.dist_matrix,
            time_matrix=self.time_matrix,
            config=self.config,
            record_events=record_events,
        )

    def _evaluate(self, x, out, *args, **kwargs):  # noqa: D401 - pymoo hook
        result = self.evaluate_chromosome(x, record_events=False)
        out["F"] = np.array(
            [result.obj1_battery_kwh, result.obj2_neg_income_idr], dtype=float
        )


__all__ = ["EVRPTWProblem"]
