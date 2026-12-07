# Architecture & Data Flow

This document explains how the modules fit together, the data schemas, the node
indexing convention, and the runtime/session-state design.

---

## 1. High-level architecture

```mermaid
flowchart LR
    CFG[SimConfig\nconfig.py] --> GEN[generate_orders\ndata/loader.py]
    CSV[spklu_stations.csv] --> LOAD[load_stations\ndata/loader.py]
    GEN --> MAT[build_distance_matrices\ndata/loader.py]
    LOAD --> MAT
    MAT --> PROB[EVRPTWProblem\ncore/problem.py]
    PROB --> NSGA[NSGA-II run\ncore/optimizer.py]
    NSGA --> HIST[GenerationSnapshot history]
    NSGA --> FRONT[pareto_X / pareto_F]
    HIST --> EVOVIZ[Evolution plots\nviz/evolution_plots.py]
    FRONT --> CHROMVIZ[Chromosome plots\nviz/chromosome_plots.py]
    FRONT --> SIM[decode_and_simulate\ncore/simulator.py]
    SIM --> MAP[Route map\nviz/map_view.py]
    SIM --> TELEM[Telemetry plots\nviz/telemetry_plots.py]
    LOAD --> MAP
    EVOVIZ --> APP[app.py\nStreamlit dashboard]
    CHROMVIZ --> APP
    MAP --> APP
    TELEM --> APP
```

The design separates four concerns:

1. **Data** (`data/loader.py`) — normalisation and deterministic scenario
   construction.
2. **Simulation** (`core/simulator.py`) — the only place that knows the shift
   physics and economics.
3. **Optimisation** (`core/problem.py`, `core/optimizer.py`) — a thin pymoo
   wrapper plus process recording.
4. **Presentation** (`app.py`, `viz/*`) — Streamlit layout and Plotly/Folium
   rendering. No optimisation logic lives here.

---

## 2. Module responsibilities

| Module | Responsibility | Key public API |
|---|---|---|
| `config.py` | Single source of truth for all parameters | `SimConfig` |
| `data/loader.py` | Load/normalise SPKLU stations, generate orders, build matrices | `load_stations`, `generate_orders`, `build_distance_matrices`, `build_node_coordinates`, `haversine_km` |
| `core/simulator.py` | Decode a chromosome into a complete shift with event telemetry | `decode_and_simulate`, `ShiftEvent`, `SimulationResult` |
| `core/problem.py` | pymoo `ElementwiseProblem` with bounds and objective mapping | `EVRPTWProblem` |
| `core/optimizer.py` | Run NSGA-II, record generations, post-process the front | `run_nsga2`, `HistoryCallback`, `GenerationSnapshot` |
| `viz/evolution_plots.py` | Population scatter, animation, hypervolume, front size | `build_population_scatter`, `build_evolution_animation`, `build_hypervolume_figure`, `build_front_size_figure` |
| `viz/chromosome_plots.py` | Gene heatmap, policy trade-off, single chromosome | `build_gene_heatmap`, `build_policy_tradeoff_figure`, `build_gene_inspector_figure`, `decode_policy_genes` |
| `viz/map_view.py` | Folium map for the selected shift | `build_route_map` |
| `viz/telemetry_plots.py` | SoC and income/cost charts, event dataframe | `build_soc_figure`, `build_income_cost_figure`, `events_to_dataframe`, `minutes_to_hhmm` |
| `app.py` | Sidebar, session state, 4 tabs, solution selection, CSV export | Streamlit app |

---

## 3. Data schemas

### 3.1 `stations_df`

```text
station_id : int
name       : str
lat        : float
lon        : float
power_kw   : float
tariff_idr_per_kwh : float
```

### 3.2 `orders_df`

```text
order_id      : int       # 0 .. N-1
req_time      : int       # minutes since midnight
latest_pickup : int       # minutes since midnight
p_lat, p_lon  : float     # pickup coordinates
d_lat, d_lon  : float     # drop-off coordinates
trip_km       : float     # road-adjusted trip distance
gross_fare    : float     # IDR
```

### 3.3 Matrices

`build_distance_matrices()` returns two dense `float64` matrices:

- `dist_matrix[i, j]` — road-adjusted distance in km,
- `time_matrix[i, j]` — travel time in minutes.

### 3.4 Node indexing

Both matrices use the same node order:

| Index range | Nodes |
|---|---|
| `0` | Depot |
| `1 .. N` | Order pickups (`1 + i`) |
| `N+1 .. 2N` | Order drop-offs (`1 + N + i`) |
| `2N+1 .. 2N+S` | SPKLU stations (`1 + 2N + j`) |

This convention is shared by `data/loader.py` and `core/simulator.py`.

---

## 4. End-to-end execution flow

When the user presses **Run NSGA-II Optimization**:

```text
1. Read sidebar parameters (orders, battery, pop_size, n_gen, seed).
2. Build SimConfig.
3. generate_orders(num_orders, cfg, seed)          → orders_df
4. load_stations()                                  → stations_df (cached)
5. build_distance_matrices(orders, stations, cfg)   → dist, time
6. run_nsga2(cfg, stations, orders, dist, time):
     a. Construct EVRPTWProblem (bounds + objective mapping).
     b. NSGA2(pop_size, SBX, PM, eliminate_duplicates=True).
     c. minimize(..., seed=cfg.seed, callback=HistoryCallback).
     d. Each generation: snapshot X, F, ranks, crowding, hypervolume.
     e. Filter final population to mutually non-dominated rows.
     f. Sort by net income ascending.
7. Store config, data, matrices, history, front in st.session_state.run.
8. Render metrics and all four tabs.
```

When the user selects a solution in the map or telemetry tab:

```text
decode_and_simulate(pareto_X[index], ..., record_events=True)
```

The selected chromosome is re-simulated with event logging enabled. This keeps
the optimisation loop fast (`record_events=False`) while still producing full
telemetry on demand.

---

## 5. Caching and performance

### 5.1 Streamlit cache

`load_stations()` is wrapped in `@st.cache_data`, so the CSV is parsed once per
server process.

### 5.2 NumPy column cache

The decoder needs `req_time`, `latest_pickup`, `order_id`, `gross_fare`, station
power/tariff/names on every evaluation. These are extracted once and stored in
`DataFrame.attrs`:

- `_surakarta_evrptw_order_arrays_v1`
- `_surakarta_evrptw_station_arrays_v1`

The cache is keyed by row count. **Note:** mutating a DataFrame in place while
keeping the same number of rows will not invalidate these arrays; create a new
DataFrame or clear `df.attrs` after such edits.

### 5.3 Event logging bypass

With `record_events=False`, the decoder never allocates `ShiftEvent` objects and
never builds the coordinate lookup table. This is the hot path used by NSGA-II.

Measured evaluation time (Python 3.12, development machine):

| Orders | Time per chromosome |
|---:|---:|
| 28 | ~0.35 ms |
| 40 | ~0.47 ms |
| 60 | ~0.58 ms |

### 5.4 Complexity

For `N` orders and `S` stations, one decode is approximately
`O(N² + N·S)` because each accepted order re-scans pending orders and all
stations. NSGA-II performs roughly `O(n_gen · pop_size)` evaluations (plus
duplicate handling). The distance/time matrices use `O((2N + S)²)` memory.

---

## 6. Streamlit session state

| Key | Meaning |
|---|---|
| `run` | `None` or a dict with `config`, `stations`, `orders`, `dist_matrix`, `time_matrix`, `history`, `pareto_X`, `pareto_F`, `runtime` |
| `gen_idx` | Selected generation for the evolution/chromosome tabs |
| `selected_solution_id` | Selected Pareto index shared by the map and telemetry tabs |

The map buttons **Min Energy / Balanced Knee / Max Income** update
`selected_solution_id` and rerun the app. All four tabs render on every rerun, so
the selected solution stays in sync across tabs.

---

## 7. Design decisions

- **Offline by default** — Haversine routing removes OSM download friction. The
  optional dependencies are commented out in `requirements.txt`.
- **Simulation/optimisation separation** — pymoo only sees a function
  `x → (Z1, −Z2)`; all domain logic lives in the simulator.
- **Penalty instead of constraints** — zero-order plans receive a large constant
  penalty. This keeps the search space unconstrained and avoids pymoo
  constraint-handling complexity.
- **Event telemetry on demand** — full event logs are only built for the
  selected solution, not for every evaluated chromosome.
- **Deterministic tie-breaking** — all `max`/`min` selections include explicit
  secondary keys.
- **Defensive data handling** — the station loader normalises raw PLN exports,
  filters the Surakarta box, deduplicates, and falls back gracefully.

---

## 8. Extension points

| Goal | Where to change |
|---|---|
| Use a different station CSV | Pass `path=` to `load_stations()` or replace `data/spklu_stations.csv` |
| Real road-network routing | Replace `build_distance_matrices()` with an OSM/OSMnx implementation; keep the node order |
| Adjust charging behaviour | `SimConfig.theta_*` bounds or the charging block in `decode_and_simulate()` |
| Change economic assumptions | `platform_fee_rate`, `opp_cost_per_min_idr`, station tariffs |
| Add a third objective | `EVRPTWProblem(n_obj=3)`, simulator result, and all 2-D visualisations |
| New dashboard tab | Add a `st.tabs` entry and a renderer in `viz/` |
| Different mobility policy | Modify the dispatch loop in `decode_and_simulate()` |

See [`development.md`](development.md) for concrete recipes.
