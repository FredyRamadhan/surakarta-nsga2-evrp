# User Guide

A practical walkthrough of the Streamlit dashboard.

---

## 1. Starting the app

```bash
source .venv/bin/activate
streamlit run app.py
```

Then open <http://localhost:8501>. The app is usable immediately; optimisation
results appear only after you press a run button.

---

## 2. Sidebar controls

### Scenario

| Control | Range | Default | Effect |
|---|---|---|---|
| **Orders per shift** | 10–60 | 28 | Number of synthetic ride requests generated for the scenario |
| **Battery capacity (kWh)** | 1.0–4.0 | 2.0 | Usable battery; smaller batteries force more charging detours |

### NSGA-II

| Control | Range | Default | Effect |
|---|---|---|---|
| **Population size** | 20–200 | 100 | More individuals = broader search, slower run |
| **Generations** | 10–300 | 150 | More generations = better convergence, slower run |
| **Random seed** | 0–999 999 | 42 | Controls both order generation and the evolutionary run |

### Run buttons

| Button | Behaviour |
|---|---|
| **▶ Run NSGA-II Optimization** | Uses the sidebar population/generations |
| **⚡ Run quick demo (30 × 20)** | Caps the run at population 30 and 20 generations for a fast preview |

Both buttons regenerate orders from the current seed and rebuild the distance
matrices. Results are stored in Streamlit session state, so switching tabs does
not re-run the optimisation.

### Data source panel

Reports how many stations were loaded and whether the built-in fallback is in
use. The app shows a warning banner when the fallback is active.

---

## 3. Before running

The landing view shows:

- KPI placeholders,
- a preview of the generated orders,
- the loaded station table,
- all four tabs with short instructions.

This keeps the first load fast and makes the data source visible.

---

## 4. Tab 1 — NSGA-II Evolution Process

### Animated population scatter

- **X-axis** — battery consumption in kWh (lower is better).
- **Y-axis** — net income in IDR (higher is better).
- **Colours** — green = Front 1, amber = Front 2, grey = Front 3+.
- **Dotted green line** — envelope of the first front.
- **▶ Play / ❚❚ Pause** — animates the population across generations.
- **Generation slider** — scrubs through the recorded history.

Hover a point to see its individual index, rank, battery use, and income.

### Inspect generation slider

Below the animation, a second slider selects the generation used by the
population scatter (this tab) and the gene heatmap (Tab 2). It defaults to the
final generation.

### Convergence dashboard

- **Hypervolume Convergence** — should generally rise as the front improves.
- **Pareto Front Size** — number of individuals in Front 1. A larger front means
  more diverse trade-offs; it may fluctuate as NSGA-II balances rank and
  crowding.

---

## 5. Tab 2 — Population & Chromosome Inspector

### Population gene heatmap

- **Rows** — individuals in the selected generation, sorted by net income
  (highest at the top).
- **Columns** — `Order 0 … Order N-1`, then `Cutoff`, `θ_low`, `θ_target`.
- **Colour** — gene value from 0 to 1.

Use it to see whether high-income individuals share high order priorities or
particular charging thresholds.

### Policy gene trade-off plot

Parallel coordinates over the final Pareto front:

- acceptance cutoff,
- `θ_low`,
- `θ_target`,
- net income.

Lines are coloured by net income. This reveals correlations: for example,
higher-income plans often accept more orders and charge more aggressively.

### Single-chromosome inspector

Pick any Pareto solution from the dropdown. The app shows:

- decoded `accept_cutoff`, `θ_low`, `θ_target` metric cards,
- chromosome length (`N + 3`),
- a bar chart of order priority genes with the acceptance cutoff drawn as a
  dashed line (bars below the line are effectively rejected unless dispatch
  timing changes the picture),
- an expandable raw gene table.

---

## 6. Tab 3 — Surakarta Route Map

### Selecting a solution

Quick-select buttons:

| Button | Choice |
|---|---|
| **⚡ Min energy** | Lowest battery consumption on the front |
| **⚖️ Balanced knee** | Closest to the ideal corner in normalised objective space |
| **💰 Max income** | Highest net income on the front |

The dropdown lists every Pareto solution as
`Pareto #i · <net income> IDR net · <kWh> kWh`. The selection is shared with
Tab 4.

### KPI cards

- Net income,
- battery consumed,
- orders served / total,
- charging stops,
- idle time.

### Map layers

| Layer | Appearance |
|---|---|
| Driver depot | Green home marker |
| SPKLU stations | Bolt markers; red = visited, orange = available |
| Paid trips | Solid green polylines |
| Deadheads | Grey dashed polylines |
| SPKLU detours | Thick orange dashed polylines |
| Pickup / drop-off / charge points | Circle markers |

Hover tooltips show the event label, start/end time, SoC before → after, and
fare/cost details where applicable. Use the layer control to toggle groups.

> Basemap tiles need internet access in the browser. Markers and routes still
> render without tiles.

---

## 7. Tab 4 — Driver Shift Telemetry & Log

### KPI cards

- Net income,
- battery used,
- orders served,
- charging stops,
- income efficiency (IDR per kWh).

A caption shows the selected solution and its decoded policy genes.

### Battery SoC chart

- Teal line — state of charge over the shift.
- Orange diamonds — completed charging sessions.
- Red dashed line — safety buffer.
- Amber dotted line — `θ_low`.
- Purple dotted line — `θ_target`.

The chart makes charging behaviour visible: the SoC should never touch the red
line, and charging should begin near `θ_low` and end near `θ_target`.

### Income and cost chart

- Green line — cumulative net income.
- Grey dotted line — cumulative gross fares.
- Stacked costs (right axis) — platform fee, electricity, opportunity cost.

Use it to see whether additional orders actually improve net income after
charging and commission.

### Cost KPI row

Gross fare, platform fees, electricity cost, opportunity cost, total charging
time.

### Event log

The full chronological event table includes:

`step`, `event`, `start`, `end`, `duration_min`, `soc_before_pct`,
`soc_after_pct`, `energy_kwh`, `gross_fare_idr`, `charging_cost_idr`,
`opportunity_cost_idr`, `cumulative_net_income_idr`, `label`.

**⬇ Download event log as CSV** exports the table for the selected solution.

### Event types

| Type | Meaning |
|---|---|
| `START` | Shift begins at the depot |
| `DEADHEAD` | Driving without a passenger (to pickup or SPKLU) |
| `PICKUP` | Pickup service at the customer's location |
| `DROPOFF` | Paid trip and fare/fee accounting |
| `CHARGE` | Charging session with electricity and opportunity cost |
| `WAIT` | Waiting for a request time or idle until shift end |
| `END` | Shift ends |

---

## 8. Reading the Pareto front

- Moving **right** on the battery axis generally means more driving.
- Moving **up** on the income axis generally means more served orders.
- **Front 1** is the set of plans where improving one objective requires
  sacrificing the other.
- Use the **knee** when you want a defensible compromise without picking an
  extreme.
- Compare two solutions in Tab 4 to understand *why* a plan earns more: more
  orders, newer fares, or fewer charging detours?

---

## 9. Reproducibility

The same:

- seed,
- orders per shift,
- battery capacity,
- population size,
- generations,

produce exactly the same front and the same selected-solution telemetry in the
same environment. Change the seed to explore different demand realisations.

---

## 10. FAQ

**Why do some Pareto solutions have very low income?**
They may serve only a few orders close to the depot, which is genuinely
energy-efficient. They are useful as trade-off references, not necessarily as
deployment choices.

**Why does the driver wait instead of serving more orders?**
Orders must respect request times and latest pickups. If the next request is
outside the dispatch horizon, the driver waits or finishes early.

**Why did an order get skipped?**
It may be unreachable in time, require more battery than a full charge allows,
or no charging station can be reached without breaching the safety buffer.

**Why is the map empty of paid trips?**
The selected solution may serve no orders (penalty solution) or only wait. Pick
another point on the front.

**Can I use my own stations file?**
Yes. Replace `data/spklu_stations.csv` or call `load_stations(path=...)` in a
script. The loader accepts both raw PLN exports and the simple six-column schema.
See [`api_reference.md`](api_reference.md) for the full `load_stations` contract.
