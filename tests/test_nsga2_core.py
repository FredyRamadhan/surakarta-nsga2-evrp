"""Verification suite for the glass-box NSGA-II upgrade.

Run with::

    source venv/bin/activate
    pytest -q

The tests intentionally keep the optimisation tiny (24 x 6) so the whole suite
finishes in a few seconds while still exercising the real pymoo pipeline.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from pymoo.operators.survival.rank_and_crowding.metrics import (
    calc_crowding_distance as pymoo_crowding,
)
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting

from config import SimConfig
from core.nsga2_tracer import (
    calculate_crowding_distance,
    fast_non_dominated_sort,
    select_knee_point,
    trace_sbx_and_pm,
)
from core.optimizer import run_nsga2
from core.simulator import decode_and_simulate
from data.loader import build_distance_matrices, generate_orders, load_stations


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def scenario():
    config = SimConfig(pop_size=24, n_gen=6, seed=42)
    stations = load_stations()
    orders = generate_orders(12, config, seed=42)
    dist, time = build_distance_matrices(orders, stations, config)
    return config, stations, orders, dist, time


@pytest.fixture(scope="module")
def run(scenario):
    return run_nsga2(*[scenario[0], scenario[1], scenario[2], scenario[3], scenario[4]])


# ---------------------------------------------------------------------------
# 1. Hand-calculated toy chromosome
# ---------------------------------------------------------------------------


def test_toy_chromosome_matches_hand_calculation():
    """One order, a manually supplied distance matrix, zero charging needed.

    Hand calculation (battery 2 kWh, 0.032 kWh/km):
        deadhead 3 km -> 0.096 kWh, SoC 1.000 -> 0.952
        paid trip 3 km -> 0.096 kWh, SoC 0.952 -> 0.904
        Z1 = 0.192 kWh
        Z2 = 20,000 * (1 - 0.20) = 16,000 IDR
        idle = (400 - 366) + (1320 - 407.5) = 946.5 min
    """
    cfg = SimConfig()
    orders = pd.DataFrame(
        {
            "order_id": [0],
            "req_time": [400],
            "latest_pickup": [420],
            "p_lat": [0.0],
            "p_lon": [0.01],
            "d_lat": [0.0],
            "d_lon": [0.02],
            "trip_km": [3.0],
            "gross_fare": [20_000.0],
        }
    )
    stations = pd.DataFrame(
        {
            "station_id": [1],
            "name": ["SPKLU Toy"],
            "lat": [0.005],
            "lon": [0.0],
            "power_kw": [22.0],
            "tariff_idr_per_kwh": [2466.0],
        }
    )
    dist = np.array(
        [[0.0, 3.0, 6.0, 1.0],
         [3.0, 0.0, 3.0, 2.0],
         [6.0, 3.0, 0.0, 4.0],
         [1.0, 2.0, 4.0, 0.0]]
    )
    time = dist / cfg.avg_speed_kmh * 60.0
    chromosome = np.array([0.9, 0.5, 0.3, 0.8])

    result = decode_and_simulate(
        chromosome, stations, orders, dist, time, cfg, record_events=True
    )

    assert result.obj1_battery_kwh == pytest.approx(0.192, abs=1e-12)
    assert result.net_income_idr == pytest.approx(16_000.0, abs=1e-9)
    assert result.obj2_neg_income_idr == pytest.approx(-16_000.0, abs=1e-9)
    assert result.served_orders == 1
    assert result.charge_stops == 0
    assert result.total_idle_min == pytest.approx(946.5, abs=1e-9)

    events = [(e.event_type, e.start_min, e.end_min) for e in result.events]
    assert events == [
        ("START", 360.0, 360.0),
        ("DEADHEAD", 360.0, 366.0),
        ("WAIT", 366.0, 400.0),
        ("PICKUP", 400.0, 401.5),
        ("DROPOFF", 401.5, 407.5),
        ("WAIT", 407.5, 1320.0),
        ("END", 1320.0, 1320.0),
    ]


# ---------------------------------------------------------------------------
# 2. pymoo parity
# ---------------------------------------------------------------------------


def test_non_dominated_sort_matches_pymoo():
    rng = np.random.default_rng(7)
    cases = [
        rng.random((60, 2)),
        rng.random((40, 3)),
        rng.integers(0, 5, size=(35, 2)).astype(float),
        rng.random((25, 2)) * np.array([1.0, 1000.0]),
    ]
    for F in cases:
        ours = fast_non_dominated_sort(F)
        theirs = NonDominatedSorting().do(F)
        assert len(ours) == len(theirs)
        for a, b in zip(ours, theirs):
            assert set(a) == set(int(i) for i in b)

        # ranks must agree point-by-point
        ours_rank = np.empty(len(F), dtype=int)
        for rank, front in enumerate(ours):
            ours_rank[front] = rank
        theirs_rank = np.empty(len(F), dtype=int)
        for rank, front in enumerate(theirs):
            theirs_rank[front] = rank
        np.testing.assert_array_equal(ours_rank, theirs_rank)


def test_crowding_distance_matches_pymoo():
    rng = np.random.default_rng(11)
    cases = [
        rng.random((30, 2)),
        rng.random((20, 3)),
        rng.integers(0, 3, size=(25, 2)).astype(float),
        np.column_stack([np.full(10, 0.5), rng.random(10)]),  # constant objective
        rng.random((2, 2)),
        rng.random((1, 2)),
    ]
    for F in cases:
        ours = calculate_crowding_distance(F)
        theirs = pymoo_crowding(F.astype(float))
        np.testing.assert_allclose(ours, theirs, rtol=0.0, atol=1e-12)


def test_crowding_front_by_front_matches_pymoo():
    rng = np.random.default_rng(99)
    F = rng.random((80, 2))
    for front in fast_non_dominated_sort(F):
        ours = calculate_crowding_distance(F[front])
        theirs = pymoo_crowding(F[front].astype(float))
        np.testing.assert_allclose(ours, theirs, rtol=0.0, atol=1e-12)


# ---------------------------------------------------------------------------
# 3. Reproduction reference step
# ---------------------------------------------------------------------------


def test_trace_sbx_pm_is_bounded_and_deterministic():
    rng = np.random.default_rng(3)
    n = 31
    xl = np.zeros(n)
    xu = np.ones(n)
    xl[-3], xu[-3] = 0.20, 0.85
    xl[-2], xu[-2] = 0.15, 0.45
    xl[-1], xu[-1] = 0.60, 1.00
    p1 = rng.random(n) * (xu - xl) + xl
    p2 = rng.random(n) * (xu - xl) + xl

    first = trace_sbx_and_pm(p1, p2, xl, xu, 15.0, 20.0, seed=123)
    second = trace_sbx_and_pm(p1, p2, xl, xu, 15.0, 20.0, seed=123)

    for attr in (
        "child1_crossover_X",
        "child2_crossover_X",
        "child1_mutated_X",
        "child2_mutated_X",
    ):
        a = getattr(first, attr)
        b = getattr(second, attr)
        np.testing.assert_array_equal(a, b)
        assert np.all(a >= xl - 1e-12) and np.all(a <= xu + 1e-12)
    assert first.sbx_changed_mask.shape == (n,)
    assert first.pm_changed_mask.shape == (n,)


def test_knee_point_is_a_front_member_and_balanced():
    F = np.array(
        [
            [1.0, -100.0],
            [2.0, -200.0],
            [3.0, -300.0],
            [4.0, -400.0],
        ]
    )
    idx = select_knee_point(F)
    assert 0 <= idx < len(F)
    # With a perfectly linear front the Utopia distance is symmetric; any of the
    # two middle points is an acceptable knee.  Extremes must never win.
    assert idx in (1, 2)


# ---------------------------------------------------------------------------
# 4. Real run: determinism, feasibility and non-dominance
# ---------------------------------------------------------------------------


def test_optimizer_returns_full_trace(scenario):
    config, stations, orders, dist, time = scenario
    history, snapshots, traces, X, F = run_nsga2(
        config, stations, orders, dist, time
    )
    assert len(history) == config.n_gen
    assert len(snapshots) == config.n_gen
    assert len(traces) == config.n_gen
    assert X.shape == (len(F), len(orders) + 3)
    assert all(s.R_X.shape[0] == 2 * config.pop_size for s in snapshots)
    assert all(s.survived_mask.sum() == config.pop_size for s in snapshots)
    assert all(np.isfinite(t.child1_F).all() for t in traces)


def test_determinism_same_seed(scenario):
    config, stations, orders, dist, time = scenario
    _, snap_a, _, X_a, F_a = run_nsga2(config, stations, orders, dist, time)
    _, snap_b, _, X_b, F_b = run_nsga2(config, stations, orders, dist, time)
    np.testing.assert_array_equal(F_a, F_b)
    np.testing.assert_array_equal(X_a, X_b)
    for a, b in zip(snap_a, snap_b):
        np.testing.assert_array_equal(a.R_X, b.R_X)
        np.testing.assert_array_equal(a.R_F, b.R_F)
        np.testing.assert_array_equal(a.R_ranks, b.R_ranks)
        np.testing.assert_array_equal(a.survived_mask, b.survived_mask)


def test_pareto_solutions_are_feasible_and_non_dominated(scenario, run):
    config, stations, orders, dist, time = scenario
    _, _, _, X, F = run

    for x in X:
        result = decode_and_simulate(
            x, stations, orders, dist, time, config, record_events=True
        )
        assert result.served_orders > 0
        assert min(e.soc_after for e in result.events) >= (
            config.safety_buffer_soc - 1e-6
        )
        assert max(e.end_min for e in result.events) <= config.shift_end_min + 1e-6

    for i in range(len(F)):
        for j in range(len(F)):
            if i == j:
                continue
            dominates = np.all(F[i] <= F[j]) and np.any(F[i] < F[j])
            assert not dominates, f"solution {i} dominates {j}"
