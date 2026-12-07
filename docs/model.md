# Model & Algorithms

This document describes the optimisation model, the chromosome encoding, the
deterministic shift decoder, the charging policy, and the handling of
constraints and edge cases.

---

## 1. Problem statement

A single electric motorcycle driver works one shift in Surakarta. A set of
ride requests (orders) is known in advance. The driver must decide:

1. **which orders to accept**,
2. **in which order to serve them**, and
3. **when and where to recharge** at an SPKLU station,

while trading off two objectives:

- **Z₁** — total battery energy consumed (minimise),
- **Z₂** — net driver income in IDR (maximise).

The problem is a bi-objective **EVRPTW** (Electric Vehicle Routing Problem with
Time Windows) with a single vehicle, pickup-and-delivery pairs, and
time-dependent charging detours.

---

## 2. Notation

| Symbol | Meaning |
|---|---|
| `N` | Number of orders |
| `S` | Number of SPKLU stations |
| `e` | Energy consumption rate (`consumption_kwh_per_km`) |
| `B` | Usable battery capacity (kWh) |
| `σ` | Safety buffer SoC (`safety_buffer_soc`, default 0.10) |
| `ρ` | Extra energy reserve (`energy_reserve_soc`, default 0.02) |
| `d_ij` | Road-adjusted distance between nodes `i` and `j` |
| `t_ij` | Travel time between nodes `i` and `j` |
| `r_i` | Request time of order `i` |
| `l_i` | Latest pickup time of order `i` |
| `F_i` | Gross fare of order `i` |
| `π_r` | Tariff at station `r` (IDR/kWh) |
| `P_r` | Charger power at station `r` (kW) |
| `α_k` | Driver opportunity cost per minute |
| `T_end` | Shift end time |

Distances are computed with the Haversine formula and multiplied by
`road_factor` (default **1.35**). Travel time is
`t_ij = 60 · d_ij / avg_speed_kmh`.

---

## 3. Chromosome encoding

A chromosome is a real-valued vector of length `N + 3`:

```text
x[0:N]      order priority scores          ∈ [0, 1]
x[N]        accept_cutoff                  ∈ [0.20, 0.85]
x[N+1]      theta_low  (charging trigger)  ∈ [0.15, 0.45]
x[N+2]      theta_target (post-charge)     ∈ [0.60, 1.00]
```

Decoding of the policy genes:

```python
accept_cutoff = clip(x[N],     0.20, 0.85)
theta_low     = clip(x[N + 1], 0.15, 0.45)
theta_target  = clip(x[N + 2], 0.60, 1.00)
theta_target  = min(1.0, max(theta_target, theta_low + 0.15))
```

The lower/upper bounds are enforced directly by the pymoo problem, so the
clipping is a defensive guarantee for externally supplied vectors.

---

## 4. Deterministic shift decoder

`core.simulator.decode_and_simulate()` turns one chromosome into one complete
shift. It contains **no random state**: identical inputs always produce
identical outputs. Randomness is confined to order generation and NSGA-II
operators.

### 4.1 Dispatch loop

Instead of sorting all orders once by priority (which can make the driver idle
for hours waiting for a high-priority evening order), dispatch is **time-aware**:

```text
pending ← { i : priority[i] ≥ accept_cutoff }
while pending is not empty and shift has not stopped:
    eligible ← { i ∈ pending : now ≤ latest_pickup[i] }
    if eligible is empty: break

    window ← { i ∈ eligible : req_time[i] ≤ now + dispatch_horizon_min }
    if window is not empty:
        i ← argmax over window of (priority[i], -req_time[i], -i)
    else:
        i ← argmin over eligible of (req_time[i], -priority[i], i)

    pending.remove(i)
    try to serve order i (see below)
```

Tie-breaking is deterministic. `dispatch_horizon_min` defaults to **30 minutes**.

### 4.2 Serving one order

For the selected order `i` with pickup node `p` and drop-off node `q`:

1. **Basic feasibility**
   - `required = e · (d(loc, p) + d(p, q))`
   - If `σ + required / B > 1`, the order is impossible even from a full
     battery → skip it.
   - If the deadhead arrival exceeds `l_i` → skip it.

2. **Charging decision**

   ```text
   need_charge = (soc ≤ theta_low) OR (soc − required / B < σ + ρ)
   ```

3. **Charging detour (if needed)** — see Section 5.

4. **Deadhead** to the pickup. If SoC would fall below `σ`, the shift stops.

5. **Wait** until `max(now, r_i)`. Idle time is tracked.

6. **Pickup service** for `pickup_service_min` (default 1.5 min).

7. **Paid trip** to the drop-off. If it would end after `T_end`, the shift
   stops without serving the order.

8. **Account** for fare and platform fee, update SoC, location, and time.

At the end, any remaining time until `T_end` is logged as a `WAIT` event
("End-of-shift idle time"), followed by an `END` event.

---

## 5. Charging policy

Charging is triggered when either:

- the current SoC is at or below `theta_low`, or
- the projected SoC after the deadhead **and** the paid trip would fall below
  `safety_buffer + energy_reserve`.

For the selected order, the decoder evaluates every station `r`:

```text
target = min(1.0, max(theta_target, σ + required / B + ρ))
```

A station is **feasible** when:

1. the driver can reach it without breaching safety:
   `soc − e · d(loc, r) / B ≥ σ`;
2. a positive amount can be charged:
   `q = max(0, (target − soc_at_station) · B) > 0`;
3. the resulting dwell still allows the pickup deadline:
   `now + t(loc, r) + dwell ≤ l_i`, where
   `dwell = 60 · q / P_r + charge_queue_min`;
4. the order can still be completed before the shift ends:
   `arrival_est + pickup_service_min + t(p, q) ≤ T_end`.

Among feasible stations, the decoder picks the one with the **smallest detour
time**:

```text
detour = t(loc, r) + dwell + t(r, p)
```

Charging clips SoC at 1.0 and accounts for:

- **electricity cost** = `q · π_r`,
- **opportunity cost** = `dwell · α_k` (queue time included).

If no station is feasible, the order is skipped.

---

## 6. Objective functions

### 6.1 Battery consumption (minimise)

```text
Z1 = e · Σ d_leg
```

The sum covers:

- deadheads to pickups,
- paid pickup → drop-off trips,
- deadheads to SPKLU stations (detours).

Energy drawn from the grid while charging is **not** part of `Z1`; only
driving energy is counted.

### 6.2 Net income (maximise)

```text
Z2 = Σ_served (F_i − platform_fee_rate · F_i)
   − Σ_charges (π_r · q_r + α_k · w_r)
```

where `w_r` is the full charging dwell including queue/plug-in overhead.

### 6.3 Stored objective vector

NSGA-II minimises both objectives, so the problem returns:

```text
F = (Z1, −Z2) = (battery_kwh, negative_net_income)
```

### 6.4 Zero-order penalty

If no order is served, the decoder returns the penalty vector:

```text
F = (999.0, 999999.0)
```

This prevents the optimiser from converging to a trivial zero-energy,
zero-income plan. The final front filter removes these penalty rows from
hypervolume computation.

---

## 7. Constraints

The decoder enforces:

| Constraint | Enforcement |
|---|---|
| SoC never below `σ` | Every driving leg checks `soc_after ≥ σ`; otherwise the shift stops or the order is skipped |
| Charging never exceeds 100 % | `soc_after_charge = min(1.0, …)` |
| Pickup deadline | Deadhead arrival and post-charge arrival must be `≤ latest_pickup` |
| Shift end | Any leg or service that would finish after `T_end` stops the shift |
| Order request time | The driver waits until `req_time` before pickup |
| Battery physics | Orders whose required energy exceeds a full battery are skipped |

Station capacity, stochastic queues, and traffic variability are **not** modelled.

---

## 8. Pareto front post-processing

After NSGA-II finishes:

1. The final population is filtered to **mutually non-dominated** rows in
   `(Z1, Z2)` space.
2. The front is sorted by **net income ascending** (lowest income first, highest
   income last).

Normalisation for the knee-point selector (used by the dashboard):

```text
b = (Z1 − min Z1) / ptp(Z1)
n = (Z2 − min Z2) / ptp(Z2)
knee = argmin sqrt(b² + (1 − n)²)
```

The knee is the point closest to the ideal corner
(minimum battery, maximum income) in normalised objective space.

---

## 9. Determinism

Determinism relies on:

- **No RNG inside the decoder** — all choices use deterministic comparisons with
  explicit tie-breaking.
- **Seeded order generation** — `generate_orders(..., seed=...)`.
- **Seeded NSGA-II** — `minimize(..., seed=config.seed)`.
- **Deterministic deduplication** — `eliminate_duplicates=True` in NSGA-II.

Floating-point tolerances (`1e-9`, `1e-12`) absorb boundary round-off. Running
the same configuration twice in the same environment yields bit-identical
`pareto_F` and `pareto_X`.

---

## 10. Interpretation of the trade-off

The Pareto front typically shows:

- **Low battery / low income** — few accepted orders, little driving, minimal
  detours.
- **High income / high battery** — many orders, longer deadheads, more charging
  detours.
- **Knee** — a balanced plan that gains most of the income for a moderate
  increase in energy.

`theta_low` and `theta_target` shape this trade-off: aggressive charging
increases feasibility and income but adds electricity and opportunity cost;
conservative charging saves money but risks skipped orders.
