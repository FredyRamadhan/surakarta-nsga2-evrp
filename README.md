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
- **5-tab dashboard**: a step-by-step **NSGA-II glass-box explainer** (chromosome
  anatomy, P₀ vs. F₁, SBX/PM reproduction microscope, environmental selection,
  Pareto/knee trade-off), plus animated evolution, population/chromosome
  inspector, interactive Surakarta route map, and full driver telemetry + CSV log.
- **Reproducible academic report**: an 8-section Jupyter notebook with automatic
  validation, 11 publication figures (dpi 200), 10 result tables, raw data, and
  a battery-capacity sensitivity study with a Wilcoxon signed-rank test.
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
   the full run (≈9 s; measured 8.8 s for 28 orders).
3. Explore the five tabs. Tab 1 works immediately with a live scenario preview;
   all tabs render before optimisation too, so the app loads instantly.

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
| **1. NSGA-II Step-by-Step Explainer** | Five glass-box stages: problem & chromosome anatomy with an interactive manual chromosome; initial population P₀ vs. final F₁; reproduction microscope (SBX + PM) with a generation slider; environmental selection with generation slider and survivor/eliminated toggle; final Pareto front, knee point, and trade-off interpretation |
| **2. NSGA-II Evolution Process** | Animated population scatter (battery vs. net income), per-generation slider, Pareto-rank colours, hypervolume convergence, front-size convergence |
| **3. Population & Chromosome Inspector** | Gene heatmap for any generation, parallel-coordinates policy trade-off plot, single-chromosome inspector with decoded thresholds and raw gene table |
| **4. Surakarta Route Map** | Folium map with depot, SPKLU stations, paid trips (green), deadheads (grey dashed), SPKLU detours (orange), and quick-select **Min Energy / Balanced Knee / Max Income** |
| **5. Driver Shift Telemetry & Log** | SoC timeline with safety/θ lines, cumulative income + stacked costs, KPI cards, chronological event table, CSV export |

---

## Project Layout

```text
/
├── app.py                     # Streamlit entry point & 5-tab dashboard
├── config.py                  # SimConfig dataclass
├── requirements.txt
├── plan.md                    # Original system specification
├── objective-function.md      # Objective definitions
├── specsheet-v2.md            # Acceptance criteria for the v2 upgrade
├── README.md                  # This file
├── data/
│   ├── loader.py              # Station loader, order generator, matrices
│   ├── spklu_stations.csv     # Raw/curated SPKLU export (default source)
│   └── spklu_soloraya_box.csv # Additional Solo-area export (optional)
├── core/
│   ├── simulator.py           # Deterministic shift decoder + telemetry
│   ├── problem.py             # pymoo ElementwiseProblem wrapper
│   ├── nsga2_tracer.py        # NDS, crowding, SBX/PM trace, knee, snapshots
│   └── optimizer.py           # Tracing NSGA-II runner + history callback
├── viz/
│   ├── algorithm_explainer.py # Reusable matplotlib + plotly explainers
│   ├── evolution_plots.py     # Population, hypervolume, front-size plots
│   ├── chromosome_plots.py    # Heatmap, parallel coordinates, inspector
│   ├── map_view.py            # Folium route map
│   └── telemetry_plots.py     # SoC, income/cost, event-table helpers
├── notebooks/
│   └── NSGA2_EVRPTW_Surakarta_Analysis.ipynb
├── tests/
│   └── test_nsga2_core.py     # Parity, determinism, feasibility tests
├── docs/
│   ├── IMPLEMENTASI_NSGA2_EVRPTW.md # Academic/engineering report
│   ├── model.md               # Mathematical model & decoding algorithm
│   ├── architecture.md        # Module architecture & data flow
│   ├── api_reference.md       # Public functions, classes, signatures
│   ├── user_guide.md          # Tab-by-tab dashboard guide
│   └── development.md         # Setup, verification, extension recipes
└── hasil/                     # Generated notebook artifacts (figures, tables, zip)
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

history, selection_snapshots, reproduction_traces, pareto_X, pareto_F = run_nsga2(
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

## Reproducible Academic Notebook

`notebooks/NSGA2_EVRPTW_Surakarta_Analysis.ipynb` contains the full 8-section
experiment in formal Bahasa Indonesia: model formulation, chromosome anatomy,
decoder walkthrough, initial population P₀, SBX/PM reproduction, environmental
selection, automated validation, Pareto/knee analysis, and a battery-capacity
sensitivity study with a Wilcoxon signed-rank test.

```bash
source venv/bin/activate

# Execute headless and write all artifacts
jupyter nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.timeout=600 \
  notebooks/NSGA2_EVRPTW_Surakarta_Analysis.ipynb
```

The notebook writes to `hasil/`:

- `gambar01`–`gambar10` (plus `gambar11` sensitivity appendix), dpi 200
- `T01`–`T10` result tables
- raw orders, stations, Pareto front, convergence, selection and trace CSVs
- `hasil_nsga2_evrptw.zip` archive

It stops with an assertion if any validation fails, so a successful headless run
is itself a regression test.

---

## Verification

The four acceptance criteria from `plan.md` are covered, plus the v2 acceptance
criteria from `specsheet-v2.md`:

| Criterion | Status | Measured |
|---|---|---|
| Determinism (`run_nsga2` twice, same seed) | ✅ | `pareto_F`, `pareto_X`, `R_F`, `survived_mask` bit-identical |
| SoC never below safety buffer | ✅ | 0 violations across all 87 Pareto solutions |
| All events finish by shift end | ✅ | 0 violations; max `end_min = 1320.0` |
| Pareto front mutually non-dominated | ✅ | 0 dominated pairs among 87 solutions |
| Front sorted by net income ascending | ✅ | monotonic check passed |
| NDS / crowding parity with pymoo | ✅ | 0 front mismatches; max Δ = 1.11e-16 |
| `pytest -q` | ✅ | 9 passed |
| Notebook headless execution | ✅ | 21 code cells, 0 errors, 0 stderr |
| Notebook artifacts | ✅ | `gambar01`–`gambar11`, `T01`–`T10`, raw data, ZIP |
| Fallback with missing CSV | ✅ | 4 built-in stations |
| `streamlit run app.py` | ✅ | HTTP 200, 0 runtime exceptions |
| Full UI run with empty CSV | ✅ | 5 tabs and 5 explainer steps, 0 exceptions |
| Evaluation speed | ✅ | 0.35–0.58 ms per chromosome |

Run the checks yourself with the commands in
[`docs/development.md`](docs/development.md).

---

## Documentation

- [**Implementation Report (NSGA-II EVRPTW)**](docs/IMPLEMENTASI_NSGA2_EVRPTW.md)
  — formal academic/engineering report: mathematical model, decoder pseudocode
  and complexity, NSGA-II internals, validation protocol, Pareto interpretation,
  and reproduction guide.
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
