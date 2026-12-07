# API Reference

All public functions and dataclasses, with signatures and behaviour notes.
Imports assume the repository root is on `sys.path` (running from the project
directory or via Streamlit does this automatically).

---

## `config.SimConfig`

```python
from config import SimConfig

cfg = SimConfig(pop_size=100, n_gen=150, seed=42)
cfg.to_dict()
```

A dataclass containing every tunable parameter. `to_dict()` returns a plain
dictionary (useful for cache keys or logging).

### Fields

| Group | Field | Default |
|---|---|---:|
| Shift | `shift_start_min` | `360` |
| | `shift_end_min` | `1320` |
| EV | `battery_cap_kwh` | `2.0` |
| | `consumption_kwh_per_km` | `0.032` |
| | `safety_buffer_soc` | `0.10` |
| | `avg_speed_kmh` | `30.0` |
| | `initial_soc` | `1.0` |
| Economics | `platform_fee_rate` | `0.20` |
| | `electricity_cost_idr` | `2466.0` |
| | `opp_cost_per_min_idr` | `300.0` |
| NSGA-II | `pop_size` | `100` |
| | `n_gen` | `150` |
| | `crossover_prob` | `0.9` |
| | `crossover_eta` | `15.0` |
| | `mutation_eta` | `20.0` |
| | `seed` | `42` |
| Geography | `depot_lat` | `-7.5620` |
| | `depot_lon` | `110.8250` |
| | `road_factor` | `1.35` |
| | `bbox_lat_min` | `-7.585` |
| | `bbox_lat_max` | `-7.540` |
| | `bbox_lon_min` | `110.790` |
| | `bbox_lon_max` | `110.860` |
| Operations | `pickup_service_min` | `1.5` |
| | `charge_queue_min` | `6.0` |
| | `energy_reserve_soc` | `0.02` |
| | `dispatch_horizon_min` | `30.0` |

---

## `data.loader`

### `haversine_km(lat1, lon1, lat2, lon2)`

Vectorised great-circle distance in kilometres. Accepts scalars or NumPy arrays;
returns the same broadcast shape.

```python
from data.loader import haversine_km

d = haversine_km(-7.562, 110.825, -7.558, 110.856)
```

### `load_stations(path=None) -> pandas.DataFrame`

Loads and normalises SPKLU stations.

- **Default path:** `data/spklu_stations.csv`.
- **Accepted schemas:** raw PLN export (e.g. `location_name`, `latitude`,
  `longitude`, `station_power_kW`) or the simple curated schema.
- **Normalisation:** renames columns, coerces numeric types, fills missing
  tariff/power defaults, drops invalid rows.
- **Filtering:** keeps rows in the expanded Surakarta box
  (`lat ∈ [-7.68, -7.43]`, `lon ∈ [110.68, 110.96]`).
- **Deduplication:** one row per `station_id`.
- **Fallback:** returns four built-in Surakarta stations (IDs `9001..9004`) when
  the file is missing, empty, unreadable, or has no local rows.

Returns columns:
`station_id, name, lat, lon, power_kw, tariff_idr_per_kwh`.

```python
stations = load_stations()
custom = load_stations("data/spklu_soloraya_box.csv")
```

### `generate_orders(num_orders, config=None, seed=None) -> pandas.DataFrame`

Creates a deterministic synthetic order set.

- Request times are drawn from a mixture of morning (07:00), lunch (12:00), and
  evening (17:30) peaks plus a uniform background.
- 58 % of pickup points are sampled around known Surakarta hotspots; the rest
  are uniform inside the configuration bounding box.
- Drop-offs are resampled up to 10 times to avoid implausibly short trips.
- Fares use `(9000 + 2600 · trip_km) · surge`, rounded to 500 IDR.
- Output is sorted by request time.

Returns columns:
`order_id, req_time, latest_pickup, p_lat, p_lon, d_lat, d_lon, trip_km, gross_fare`.

```python
orders = generate_orders(28, cfg, seed=42)
```

### `build_node_coordinates(orders_df, stations_df, config=None) -> np.ndarray`

Returns an `(2N + S + 1, 2)` array of `(lat, lon)` in node order:
depot, pickups, drop-offs, stations.

### `build_distance_matrices(orders_df, stations_df, config=None) -> tuple[np.ndarray, np.ndarray]`

Returns `(dist_km, time_min)`, both square `float64` matrices using the node
order described in [`architecture.md`](architecture.md#34-node-indexing).

```python
dist_km, time_min = build_distance_matrices(orders, stations, cfg)
```

---

## `core.simulator`

### `ShiftEvent` (dataclass)

| Field | Type | Meaning |
|---|---|---|
| `step_idx` | int | Zero-based event index |
| `event_type` | str | `START`, `DEADHEAD`, `PICKUP`, `DROPOFF`, `CHARGE`, `WAIT`, `END` |
| `start_min`, `end_min` | float | Minutes since midnight |
| `from_lat`, `from_lon` | float | Start coordinates |
| `to_lat`, `to_lon` | float | End coordinates |
| `soc_before`, `soc_after` | float | SoC in `[0, 1]` |
| `energy_delta_kwh` | float | Negative for driving, positive for charging |
| `gross_fare_idr` | float | Fare (set on `DROPOFF`) |
| `platform_fee_idr` | float | Platform fee (set on `DROPOFF`) |
| `charging_cost_idr` | float | Electricity cost (set on `CHARGE`) |
| `opp_cost_idr` | float | Opportunity cost (set on `CHARGE`) |
| `cumulative_net_income_idr` | float | Running net income after the event |
| `label` | str | Human-readable description |

### `SimulationResult` (dataclass)

| Field | Meaning |
|---|---|
| `obj1_battery_kwh` | `Z1`, or `999.0` penalty |
| `obj2_neg_income_idr` | `−Z2`, or `999999.0` penalty |
| `net_income_idr` | `Z2` |
| `gross_fare_idr` | Total fares |
| `total_platform_fee_idr` | Total platform fees |
| `total_charging_cost_idr` | Total electricity cost |
| `total_opp_cost_idr` | Total opportunity cost |
| `total_charging_min` | Total charging + queue time |
| `total_idle_min` | Wait time + end-of-shift idle time |
| `served_orders` | Number of served orders |
| `charge_stops` | Number of charging sessions |
| `events` | `list[ShiftEvent]` (empty unless `record_events=True`) |

### `decode_and_simulate(...)`

```python
decode_and_simulate(
    chromosome: np.ndarray,
    stations_df: pandas.DataFrame,
    orders_df: pandas.DataFrame,
    dist_matrix: np.ndarray,
    time_matrix: np.ndarray,
    config: SimConfig,
    record_events: bool = False,
) -> SimulationResult
```

Deterministically decodes one chromosome and simulates the full shift.

- `record_events=False` skips event allocation and is the fast path for
  NSGA-II.
- `record_events=True` builds coordinates and records every event for maps,
  telemetry, and CSV export.
- Returns the zero-order penalty when no order can be served.
- Guarantees `soc_after ≥ safety_buffer_soc` for every event and
  `end_min ≤ shift_end_min`.

```python
result = decode_and_simulate(x, stations, orders, dist_km, time_min, cfg, record_events=True)
```

---

## `core.problem.EVRPTWProblem`

```python
class EVRPTWProblem(pymoo.core.problem.ElementwiseProblem):
    def __init__(self, config, stations_df, orders_df, dist_matrix, time_matrix)
    def evaluate_chromosome(self, x, record_events=False) -> SimulationResult
```

- `n_var = N + 3`, `n_obj = 2`.
- Bounds match the chromosome layout.
- `_evaluate()` returns `[Z1, −Z2]`.

Useful when you want to evaluate a chromosome through the same object used by
the optimiser:

```python
from core.problem import EVRPTWProblem

problem = EVRPTWProblem(cfg, stations, orders, dist_km, time_min)
result = problem.evaluate_chromosome(pareto_X[-1], record_events=True)
```

---

## `core.optimizer`

### `GenerationSnapshot` (dataclass)

| Field | Shape / type | Meaning |
|---|---|---|
| `gen` | int | Generation number (1-based) |
| `X` | `(pop_size, N+3)` | Population decision vectors |
| `F` | `(pop_size, 2)` | `[kWh, −net_income]` |
| `ranks` | `(pop_size,)` | 0 = first Pareto front |
| `crowding` | `(pop_size,)` | Crowding distance |
| `hypervolume` | float | Hypervolume of the first front |

### `HistoryCallback`

A `pymoo.core.callback.Callback` that records one `GenerationSnapshot` after
each generation. Hypervolume uses a fixed reference point
`[max(24, 40 · battery_cap_kwh), 50 000]` and ignores penalty rows.

### `run_nsga2(...)`

```python
run_nsga2(
    config: SimConfig,
    stations_df: pandas.DataFrame,
    orders_df: pandas.DataFrame,
    dist_matrix: np.ndarray,
    time_matrix: np.ndarray,
) -> tuple[list[GenerationSnapshot], np.ndarray, np.ndarray]
```

Returns `(history, pareto_X, pareto_F)`:

- `history` — one snapshot per generation (`len == n_gen`).
- `pareto_X` — mutually non-dominated decision vectors.
- `pareto_F` — matching objective vectors `[kWh, −net_income]`, sorted by
  **net income ascending**.

NSGA-II configuration:

```text
SBX(prob=config.crossover_prob, eta=config.crossover_eta)
PM(prob=1 / n_var, eta=config.mutation_eta)
eliminate_duplicates=True
seed=config.seed
```

```python
history, pareto_X, pareto_F = run_nsga2(cfg, stations, orders, dist_km, time_min)
```

---

## `viz.evolution_plots`

| Function | Returns | Description |
|---|---|---|
| `build_population_scatter(snapshot)` | `plotly.graph_objects.Figure` | One generation, coloured by rank, with Front 1 envelope |
| `build_evolution_animation(history)` | `Figure` | Animated scatter with play/pause and generation slider |
| `build_hypervolume_figure(history)` | `Figure` | Hypervolume vs. generation |
| `build_front_size_figure(history)` | `Figure` | First-front size vs. generation |

Penalty rows (`≥ 900 kWh` or `≥ 900 000` objective value) are excluded from the
plots.

---

## `viz.chromosome_plots`

| Function | Returns | Description |
|---|---|---|
| `decode_policy_genes(x)` | `(cutoff, theta_low, theta_target)` | Decodes and clamps policy genes |
| `build_gene_heatmap(snapshot, num_orders)` | `Figure` | Individuals × genes, sorted by net income |
| `build_policy_tradeoff_figure(pareto_X, pareto_F)` | `Figure` | Parallel coordinates of policy genes and income |
| `build_gene_inspector_figure(x)` | `Figure` | Bar chart of order priorities with cutoff line |

---

## `viz.map_view`

### `build_route_map(result, stations_df, config, selected_label="")`

Builds a Folium map centred on `[-7.562, 110.825]`:

- depot marker (home icon),
- SPKLU markers (bolt icon; red if visited, orange otherwise),
- green paid-trip polylines,
- grey dashed deadheads,
- orange dashed SPKLU detours,
- pickup/drop-off/charge circle markers,
- layer control for toggling groups.

```python
route_map = build_route_map(result, stations, cfg)
route_map.save("route.html")
```

Render inside Streamlit with `streamlit_folium.st_folium`.

---

## `viz.telemetry_plots`

| Function | Returns | Description |
|---|---|---|
| `minutes_to_hhmm(minutes)` | `str` | Formats minutes since midnight as `HH:MM` |
| `events_to_dataframe(result)` | `pandas.DataFrame` | Flattened event log with display columns and coordinates |
| `build_soc_figure(result, config, theta_low=None, theta_target=None)` | `Figure` | SoC timeline with safety/θ reference lines and charge markers |
| `build_income_cost_figure(result, config)` | `Figure` | Cumulative net income plus stacked platform/electricity/opportunity costs |

`events_to_dataframe()` columns include:

```text
step, event, start, end, duration_min, soc_before_pct, soc_after_pct,
energy_kwh, gross_fare_idr, platform_fee_idr, charging_cost_idr,
opportunity_cost_idr, cumulative_net_income_idr, label,
start_min, end_min, from_lat, from_lon, to_lat, to_lon
```

---

## Full example

```python
import numpy as np

from config import SimConfig
from core.optimizer import run_nsga2
from core.simulator import decode_and_simulate
from data.loader import build_distance_matrices, generate_orders, load_stations
from viz.telemetry_plots import events_to_dataframe

cfg = SimConfig(pop_size=40, n_gen=20, seed=123)
stations = load_stations()
orders = generate_orders(30, cfg, seed=cfg.seed)
dist_km, time_min = build_distance_matrices(orders, stations, cfg)

history, pareto_X, pareto_F = run_nsga2(cfg, stations, orders, dist_km, time_min)

# Front is sorted by net income ascending
low_income = pareto_X[0]
high_income = pareto_X[-1]

# Knee point in normalised objective space
battery = pareto_F[:, 0]
net = -pareto_F[:, 1]
b = (battery - battery.min()) / np.ptp(battery)
n = (net - net.min()) / np.ptp(net)
knee_idx = int(np.argmin(np.sqrt(b**2 + (1 - n) ** 2)))

for name, idx in [("low", 0), ("knee", knee_idx), ("high", len(pareto_X) - 1)]:
    r = decode_and_simulate(
        pareto_X[idx], stations, orders, dist_km, time_min, cfg, record_events=True
    )
    print(
        f"{name:>4}: {r.net_income_idr:,.0f} IDR | "
        f"{r.obj1_battery_kwh:.3f} kWh | "
        f"{r.served_orders} orders | {r.charge_stops} charges"
    )
    df = events_to_dataframe(r)
    assert not df.empty
```
