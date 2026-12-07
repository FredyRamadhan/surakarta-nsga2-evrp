# 🏍️ Surakarta EV Motorcycle Ride-Sharing — NSGA-II Simulator & Visualizer

A deterministic, self-contained Python application for a **bi-objective Electric Vehicle Routing Problem with Time Windows (EVRPTW)** for electric motorcycle ride-sharing (GoJek/Grab style) in **Surakarta (Solo), Indonesia**.

The app evolves complete driver shift plans with **NSGA-II**, simulates every shift event-by-event, and visualises both the **Pareto front** and the **internal evolutionary process** in an interactive **Streamlit** dashboard.

| | |
|---|---|
| **Optimisation** | `pymoo` NSGA-II with SBX crossover and polynomial mutation |
| **Objectives** | Minimise total battery energy (kWh) · Maximise driver net income (IDR) |
| **Routing** | Offline Haversine × 1.35 road factor (no OSM download required) |
| **UI** | Streamlit + Plotly + Folium |
| **Data** | Real/curated SPKLU CSV + deterministic synthetic Surakarta orders |
| **Determinism** | Same seed ⇒ bit-identical Pareto front |

---

## Highlights

- **Exact objective alignment** with `objective-function.md`:
  - `Z1` = total kWh consumed by deadheads, paid trips, and SPKLU detours.
  - `Z2` = gross fares − platform fees − charging cost − charging opportunity cost.
  - Solutions that serve zero orders receive the penalty `(999 kWh, 999,999 IDR)`.
- **Deterministic, event-level decoder** with realistic time handling: request time,
  latest pickup, service time, queue/plug-in overhead, shift end, and a hard
  safety state-of-charge buffer.
- **Charging policy encoded in the chromosome**: `accept_cutoff`, `theta_low`
  (charging trigger), and `theta_target` (post-charge target).
- **4-tab dashboard**: animated evolution process, population/chromosome
  inspector, interactive Surakarta route map, and full driver telemetry + CSV log.
- **Zero-setup data**: falls back to 4 built-in Surakarta SPKLU stations if the
  CSV is missing, empty, or contains no local rows.
- **Fast evaluation**: ~0.35–0.58 ms per chromosome for 28–60 orders with event
  logging disabled (measured on the development machine).

---

## Quick Start

**Requirements:** Python 3.10+ (tested on Python 3.12).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

streamlit run app.py
```

With [`uv`](https://github.com/astral-sh/uv):

```bash
uv venv .venv
source .venv/bin/activate
uv pip install -r requirements.txt
streamlit run app.py
```

Open <http://localhost:8501>.

### First run

1. Click **Run quick demo (30 × 20)** for a preview (well under a second on
   typical hardware).
2. Click **▶ Run NSGA-II Optimization** with the default `100 × 150` setting for
   the full run (≈5 s; measured 4.7 s for 28 orders).
3. Explore the four tabs. All tabs are rendered before optimisation too, so the
   app loads immediately.

---

## What It Optimises

$$\min Z_1 = \sum_{\text{legs}} e \cdot d_{ij}$$

$$\max Z_2 = \sum_{p \in \text{served}} \left(F_p - C_{\text{platform},p}\right)
- \sum_{r \in \text{charges}} \left(\pi_r q_r + \alpha_k w_r\right)$$

For NSGA-II both objectives are minimised, so the stored objective vector is:

```text
F = (Z1, -Z2) = (battery kWh, negative net income)
```

The final Pareto front is filtered to be strictly mutually non-dominated and
sorted by **net income ascending**.

---

## Dashboard Tour

| Tab | What you get |
|---|---|
| ** NSGA-II Evolution Process** | Animated population scatter (battery vs. net income), per-generation slider, Pareto-rank colours, hypervolume convergence, front-size convergence |
| ** Population & Chromosome Inspector** | Gene heatmap for any generation, parallel-coordinates policy trade-off plot, single-chromosome inspector with decoded thresholds and raw gene table |
| ** Surakarta Route Map** | Folium map with depot, SPKLU stations, paid trips (green), deadheads (grey dashed), SPKLU detours (orange), and quick-select **Min Energy / Balanced Knee / Max Income** |
| ** Driver Shift Telemetry & Log** | SoC timeline with safety/θ lines, cumulative income + stacked costs, KPI cards, chronological event table, CSV export |

---

## Project Layout

```text
/
├── app.py                     # Streamlit entry point & 4-tab dashboard
├── config.py                  # SimConfig dataclass
├── requirements.txt
├── plan.md                    # Original system specification
├── objective-function.md      # Objective definitions
├── README.md                  # This file
├── data/
│   ├── loader.py              # Station loader, order generator, matrices
│   ├── spklu_stations.csv     # Raw/curated SPKLU export (default source)
│   └── spklu_soloraya_box.csv # Additional Solo-area export (optional)
├── core/
│   ├── simulator.py           # Deterministic shift decoder + telemetry
│   ├── problem.py             # pymoo ElementwiseProblem wrapper
│   └── optimizer.py           # NSGA-II runner + generation history callback
├── viz/
│   ├── evolution_plots.py     # Population, hypervolume, front-size plots
│   ├── chromosome_plots.py    # Heatmap, parallel coordinates, inspector
│   ├── map_view.py            # Folium route map
│   └── telemetry_plots.py     # SoC, income/cost, event-table helpers
└── docs/
    ├── model.md               # Mathematical model & decoding algorithm
    ├── architecture.md        # Module architecture & data flow
    ├── api_reference.md       # Public functions, classes, signatures
    ├── user_guide.md          # Tab-by-tab dashboard guide
    └── development.md         # Setup, verification, extension recipes
```

---

## Data

### SPKLU stations

`load_stations()` accepts both the raw PLN export and a simple curated schema.
It normalises columns to:

| Column | Type | Meaning |
|---|---|---|
| `station_id` | int | Unique station identifier |
| `name` | str | Display name |
| `lat`, `lon` | float | Coordinates |
| `power_kw` | float | Charger power |
| `tariff_idr_per_kwh` | float | Electricity price |

Rows are filtered to the Surakarta metropolitan bounding box
(`lat ∈ [-7.68, -7.43]`, `lon ∈ [110.68, 110.96]`) and deduplicated by
`station_id`. If the file is missing, empty, unreadable, or yields no local rows,
the loader returns:

1. SPKLU PLN ULP Manahan
2. SPKLU Solo Paragon
3. SPKLU UNS Kentingan
4. SPKLU Gladag

### Orders

Orders are generated deterministically from the seed inside the Surakarta
bounding box, with morning/lunch/evening demand peaks, hotspot-biased pickup and
drop-off sampling, and surge-adjusted fares.

---

## Configuration Cheat Sheet

All values live in `config.SimConfig`.

| Field | Default | Description |
|---|---:|---|
| `shift_start_min` / `shift_end_min` | 360 / 1320 | Shift window (06:00–22:00) |
| `battery_cap_kwh` | 2.0 | Usable battery capacity |
| `consumption_kwh_per_km` | 0.032 | Energy consumption |
| `safety_buffer_soc` | 0.10 | Hard minimum SoC |
| `initial_soc` | 1.0 | SoC at shift start |
| `avg_speed_kmh` | 30.0 | Used for travel-time matrix |
| `platform_fee_rate` | 0.20 | Ride-hailing commission |
| `electricity_cost_idr` | 2466.0 | Default tariff (stations can override) |
| `opp_cost_per_min_idr` | 300.0 | Opportunity cost while charging |
| `pop_size` / `n_gen` | 100 / 150 | NSGA-II budget |
| `seed` | 42 | Orders + optimisation seed |
| `road_factor` | 1.35 | Haversine → road distance multiplier |
| `dispatch_horizon_min` | 30.0 | Priority look-ahead window |
| `pickup_service_min` | 1.5 | Pickup service time |
| `charge_queue_min` | 6.0 | Plug-in / queue overhead |
| `energy_reserve_soc` | 0.02 | Margin above the safety buffer |

---

## Python API Example

```python
from config import SimConfig
from core.optimizer import run_nsga2
from core.simulator import decode_and_simulate
from data.loader import build_distance_matrices, generate_orders, load_stations

cfg = SimConfig(pop_size=60, n_gen=40, seed=42)

stations = load_stations()
orders = generate_orders(28, cfg, seed=cfg.seed)
dist_km, time_min = build_distance_matrices(orders, stations, cfg)

history, pareto_X, pareto_F = run_nsga2(
    cfg, stations, orders, dist_km, time_min
)

# Highest-income solution (front is sorted by net income ascending)
best_x = pareto_X[-1]
result = decode_and_simulate(
    best_x, stations, orders, dist_km, time_min, cfg, record_events=True
)

print(f"Net income: {result.net_income_idr:,.0f} IDR")
print(f"Battery:    {result.obj1_battery_kwh:.3f} kWh")
print(f"Orders:     {result.served_orders}")
print(f"Events:     {len(result.events)}")
```

See [`docs/api_reference.md`](docs/api_reference.md) for every public signature.

---

## Verification

The four acceptance criteria from `plan.md` are covered:

| Criterion | Status | Measured |
|---|---|---|
| Determinism (`run_nsga2` twice, same seed) | ✅ | `pareto_F` and `pareto_X` bit-identical |
| SoC never below safety buffer | ✅ | min `soc_after = 0.100466` vs. buffer `0.10` |
| All events finish by shift end | ✅ | max `end_min = 1320.0` vs. `1320` |
| Pareto front mutually non-dominated | ✅ | 38/38 solutions, no dominator |
| Front sorted by net income ascending | ✅ | monotonic check passed |
| Fallback with missing CSV | ✅ | 4 built-in stations |
| `streamlit run app.py` | ✅ | HTTP 200, 0 runtime exceptions |
| Full UI run with empty CSV | ✅ | 4 tabs, 9 charts, 0 exceptions |
| Evaluation speed | ✅ | 0.35–0.58 ms per chromosome |

Run the checks yourself with the commands in
[`docs/development.md`](docs/development.md).

---

## Documentation

- [**Model & Algorithms**](docs/model.md) — chromosome encoding, decoder
  pseudocode, charging policy, objectives, constraints, determinism.
- [**Architecture & Data Flow**](docs/architecture.md) — module responsibilities,
  schemas, node indexing, session state, caching, performance.
- [**API Reference**](docs/api_reference.md) — every public function, dataclass,
  and visualisation helper.
- [**User Guide**](docs/user_guide.md) — sidebar controls and a tab-by-tab walkthrough.
- [**Development Guide**](docs/development.md) — environment setup, verification
  commands, profiling, and extension recipes.

---

## Troubleshooting

**`streamlit: command not found`** — activate the virtual environment, or run
`.venv/bin/streamlit run app.py`.

**Port 8501 already in use** — run
`streamlit run app.py --server.port 8502`.

**A fallback-station warning is shown** — `data/spklu_stations.csv` is missing,
empty, or has no rows inside the Surakarta bounding box. The app remains fully
functional; add a valid CSV to use real stations.

**The map tiles are blank** — Folium basemaps require internet access in the
browser. Routes and markers still render offline over a blank background.

**The full run feels slow** — use the quick demo, reduce population/generations,
or reduce the number of orders. Evaluation cost grows with orders and stations.

**Different floating-point results between machines** — determinism is exact
within the same environment. Different NumPy/BLAS versions can change
last-bit floating-point behaviour.

---

## Notes & Limitations

- Orders are **synthetic** and reproducible; this is a simulator, not a live
  dispatch system.
- One driver, one shift, unlimited station capacity. Queueing is modelled as a
  fixed overhead rather than a stochastic queue.
- Travel times are distance-based (Haversine × road factor ÷ average speed);
  `osmnx`/`networkx` are optional and intentionally not required.
- Time windows are request-time + latest-pickup; there are no delivery windows
  beyond that.
- The dashboard is designed around **two objectives**; adding a third objective
  requires updating the 2-D visualisations.

---

*Academic project for Kecerdasan Komputasional — NSGA-II for EV motorcycle
ride-sharing in Surakarta.*
