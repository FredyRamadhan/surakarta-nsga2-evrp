# Development Guide

Setup, verification, profiling, and extension recipes.

---

## 1. Environment setup

### Option A — `venv` + `pip`

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Option B — `uv`

```bash
uv venv .venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

### Versions used during development

| Package | Version |
|---|---|
| Python | 3.12 |
| `pymoo` | 0.6.2 |
| `numpy` | 2.5.5 |
| `pandas` | 3.1.2 |
| `streamlit` | 1.68.0 |
| `plotly` | 7.2.0 |
| `folium` | 1.0.0 |
| `streamlit-folium` | 0.28.1 |

`requirements.txt` uses lower bounds; the app requires `streamlit>=1.50` for the
modern `width=` widget API.

---

## 2. Repository conventions

- All times are **minutes since midnight**.
- Distances are **kilometres**; energy is **kWh**; money is **IDR**.
- The simulator never uses randomness; seeds belong to data generation and
  NSGA-II only.
- Visualisation modules return Plotly figures or Folium maps; they do not mutate
  simulation state.
- Public functions are re-exported through `__all__` in each module.
- The node order `depot → pickups → drop-offs → stations` is a hard contract
  between `data/loader.py` and `core/simulator.py`.

---

## 3. Running the app

```bash
streamlit run app.py
# or
.venv/bin/streamlit run app.py
```

Headless smoke test:

```bash
.venv/bin/streamlit run app.py \
  --server.headless true \
  --server.port 8599 \
  --browser.gatherUsageStats false
curl -s -o /dev/null -w '%{http_code}\n' http://localhost:8599
```

Expected: `200`.

---

## 4. Verification

### 4.1 Compile everything

```bash
python -m compileall -q app.py config.py data core viz
```

### 4.2 Determinism, constraints, non-dominance, fallback

Run this from the repository root:

```python
import numpy as np

from config import SimConfig
from core.optimizer import run_nsga2
from core.simulator import decode_and_simulate
from data.loader import build_distance_matrices, generate_orders, load_stations

cfg = SimConfig(pop_size=40, n_gen=20, seed=123)
stations = load_stations()
orders = generate_orders(30, cfg, seed=123)
dist_km, time_min = build_distance_matrices(orders, stations, cfg)

history, X1, F1 = run_nsga2(cfg, stations, orders, dist_km, time_min)
_, X2, F2 = run_nsga2(cfg, stations, orders, dist_km, time_min)

assert np.array_equal(F1, F2), "non-deterministic objectives"
assert np.array_equal(X1, X2), "non-deterministic decision vectors"

worst_soc, worst_end = 1.0, -np.inf
for x in X1:
    r = decode_and_simulate(x, stations, orders, dist_km, time_min, cfg, record_events=True)
    worst_soc = min(worst_soc, min(e.soc_after for e in r.events))
    worst_end = max(worst_end, max(e.end_min for e in r.events))

assert worst_soc >= cfg.safety_buffer_soc - 1e-6
assert worst_end <= cfg.shift_end_min + 1e-9

for i in range(len(F1)):
    for j in range(len(F1)):
        if i == j:
            continue
        dominated = (
            F1[j, 0] <= F1[i, 0]
            and F1[j, 1] <= F1[i, 1]
            and (F1[j, 0] < F1[i, 0] or F1[j, 1] < F1[i, 1])
        )
        assert not dominated, f"{j} dominates {i}"

assert np.all(np.diff(-F1[:, 1]) >= -1e-9), "front not sorted by income"

missing = load_stations("/tmp/definitely_missing.csv")
assert len(missing) == 4 and (missing["station_id"] >= 9000).all()

print("all checks passed")
```

### 4.3 Streamlit UI test

```python
from streamlit.testing.v1 import AppTest

at = AppTest.from_file("app.py", default_timeout=120).run()
assert not at.exception

for button in at.button:
    if "quick demo" in button.label:
        button.click()
        break

at.run(timeout=180)
assert not at.exception
assert len(at.tabs) == 4
assert len(at.get("plotly_chart")) >= 9
print("UI smoke test passed")
```

Expected output: no exceptions, 4 tabs, and at least 9 Plotly charts after a run.

### 4.4 Fallback test

Temporarily rename `data/spklu_stations.csv`, launch the app, run the quick demo,
and confirm the fallback warning plus a populated front. Restore the file
afterwards. Alternatively:

```python
from data.loader import load_stations

stations = load_stations("/tmp/does_not_exist.csv")
assert len(stations) == 4
print(stations[["station_id", "name"]])
```

---

## 5. Profiling

### Decoder timing

```python
import time
import numpy as np

from config import SimConfig
from core.simulator import decode_and_simulate
from data.loader import build_distance_matrices, generate_orders, load_stations

stations = load_stations()
cfg = SimConfig(seed=1)

for n in (28, 40, 60):
    orders = generate_orders(n, cfg, seed=1)
    dist_km, time_min = build_distance_matrices(orders, stations, cfg)
    rng = np.random.default_rng(1)
    x = np.r_[rng.random(n), 0.4, 0.25, 0.9]

    for _ in range(5):  # warm-up
        decode_and_simulate(x, stations, orders, dist_km, time_min, cfg)

    reps = 500
    started = time.perf_counter()
    for _ in range(reps):
        decode_and_simulate(x, stations, orders, dist_km, time_min, cfg)
    ms = (time.perf_counter() - started) / reps * 1000
    print(f"{n:>2} orders: {ms:.3f} ms/chromosome")
```

### cProfile

```bash
python -m cProfile -s cumtime -m streamlit run app.py
```

For decoder-only profiling, wrap the loop in a script and use
`cProfile.Profile()`; most time should be in `decode_and_simulate` itself, not in
pandas column access (the NumPy cache should keep pandas overhead low).

---

## 6. Extension recipes

### 6.1 Use a custom stations file

```python
from data.loader import load_stations

stations = load_stations("data/spklu_soloraya_box.csv")
```

The file must contain either the raw PLN field names or:

```text
station_id,name,lat,lon,power_kw,tariff_idr_per_kwh
```

Stations outside the expanded Surakarta box are filtered out. If nothing remains,
the four fallbacks are returned.

### 6.2 Enable real road-network routing

Keep the node ordering contract and replace `build_distance_matrices()`:

1. Geocode the depot, pickups, drop-offs, and stations.
2. Snap them to the nearest OSM nodes.
3. Query shortest paths (OSMnx / NetworkX).
4. Return `(dist_km, time_min)` matrices with the same shape and order.

Do **not** change the ordering; the simulator indexes nodes directly.

### 6.3 Tune charging behaviour

- Change the policy bounds in `core/problem.py` (`xl` / `xu`).
- Change the trigger/target formulas in `core/simulator.py`.
- Change `charge_queue_min` or `energy_reserve_soc` in `config.py`.

After any change to policy bounds, update the clamping in
`core/simulator._decode_policy()` and `viz.chromosome_plots.decode_policy_genes()`
so the inspector matches the simulator.

### 6.4 Change dispatch behaviour

The dispatch loop is in `decode_and_simulate()`:

- `dispatch_horizon_min` controls how far ahead priorities compete.
- Tie-breaking keys are `(priority, -req_time, -i)` and
  `(req_time, -priority, i)`.
- The `pending` set starts from orders above `accept_cutoff`.

### 6.5 Add a third objective

1. Set `n_obj=3` in `EVRPTWProblem` and return a third value from `_evaluate()`.
2. Extend `SimulationResult` and the post-processing in `run_nsga2()`.
3. Update the 2-D plots (they assume `F[:, 0]` and `F[:, 1]`) or add a 3-D /
   parallel-coordinates view.
4. Update heatmap/hover labels accordingly.

### 6.6 Add a new dashboard tab

```python
tab_new, = st.tabs(["🧪 New tab"])
with tab_new:
    if run is None:
        _empty_tab("Run an optimisation first.")
    else:
        st.plotly_chart(my_figure(run), width="stretch")
```

Add the corresponding figure builder in `viz/` rather than inlining large
Plotly code in `app.py`.

### 6.7 Reset cached arrays

If you modify `orders_df` or `stations_df` in place while keeping the same number
of rows, clear the caches:

```python
for key in (
    "_surakarta_evrptw_order_arrays_v1",
    "_surakarta_evrptw_station_arrays_v1",
):
    df.attrs.pop(key, None)
```

Better: construct a new DataFrame.

---

## 7. Known warnings

| Warning | Cause | Action |
|---|---|---|
| `missing ScriptRunContext` | Running via `AppTest`/bare mode | Harmless in tests |
| Widget default + session state warning | A widget key is pre-set before rendering | Avoid passing both `value=`/`index=` and a session-state value for the same key; the current app avoids this |
| Folium CartoDB API-key warning | CartoDB tiles now require a key | The app uses OpenStreetMap tiles instead |
| Deprecation warnings from older Streamlit | Old `use_container_width` usage | The app uses the `width=` API |

---

## 8. Code-quality checklist before committing

- [ ] `python -m compileall -q app.py config.py data core viz`
- [ ] Determinism test passes (Section 4.2)
- [ ] Constraint and non-dominance assertions pass
- [ ] Streamlit UI smoke test passes (Section 4.3)
- [ ] Fallback still returns 4 stations
- [ ] New public functions documented in `docs/api_reference.md`
- [ ] New parameters documented in `README.md` and `config.py`
- [ ] Plots still serialise (`fig.to_json()`)
- [ ] No random state added inside the decoder
