"""Deterministic shift decoder for the bi-objective EVRPTW.

The chromosome has ``N + 3`` genes::

    x[0:N]      priority score for each order          in [0, 1]
    x[N]        accept_cutoff                          in [0.20, 0.85]
    x[N+1]      theta_low (charging trigger)           in [0.15, 0.45]
    x[N+2]      theta_target (post-charge target)      in [0.60, 1.00]

The decoder turns a chromosome into a complete driver shift.  It is deliberately
free of random state so that identical inputs always produce identical results.

Objective alignment (see ``objective-function.md``)::

    Z1 = total kWh consumed while driving (deadhead + paid trips + detours)
    Z2 = net driver income = fares - platform fees
                            - charging costs - charging opportunity costs

``Z2`` is returned as ``obj2_neg_income_idr = -net_income`` so that NSGA-II can
minimise both objectives.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd

from config import SimConfig

EventType = Literal[
    "START", "DEADHEAD", "PICKUP", "DROPOFF", "CHARGE", "WAIT", "END"
]


@dataclass
class ShiftEvent:
    step_idx: int
    event_type: EventType
    start_min: float
    end_min: float
    from_lat: float
    from_lon: float
    to_lat: float
    to_lon: float
    soc_before: float
    soc_after: float
    energy_delta_kwh: float
    gross_fare_idr: float
    platform_fee_idr: float
    charging_cost_idr: float
    opp_cost_idr: float
    cumulative_net_income_idr: float
    label: str


@dataclass
class SimulationResult:
    obj1_battery_kwh: float
    obj2_neg_income_idr: float
    net_income_idr: float
    gross_fare_idr: float
    total_platform_fee_idr: float
    total_charging_cost_idr: float
    total_opp_cost_idr: float
    total_charging_min: float
    total_idle_min: float
    served_orders: int
    charge_stops: int
    events: list[ShiftEvent] = field(default_factory=list)


_ORDER_ARRAY_CACHE_KEY = "_surakarta_evrptw_order_arrays_v1"
_STATION_ARRAY_CACHE_KEY = "_surakarta_evrptw_station_arrays_v1"


def _order_arrays(orders_df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Extract and cache the NumPy columns used inside the hot loop."""
    cached = orders_df.attrs.get(_ORDER_ARRAY_CACHE_KEY)
    if cached is not None and cached["n"] == len(orders_df):
        return cached
    cached = {
        "n": len(orders_df),
        "req_time": orders_df["req_time"].to_numpy(dtype=float),
        "latest_pickup": orders_df["latest_pickup"].to_numpy(dtype=float),
        "order_ids": orders_df["order_id"].to_numpy(dtype=int),
        "gross_fares": orders_df["gross_fare"].to_numpy(dtype=float),
    }
    orders_df.attrs[_ORDER_ARRAY_CACHE_KEY] = cached
    return cached


def _station_arrays(stations_df: pd.DataFrame) -> dict[str, np.ndarray]:
    cached = stations_df.attrs.get(_STATION_ARRAY_CACHE_KEY)
    if cached is not None and cached["n"] == len(stations_df):
        return cached
    cached = {
        "n": len(stations_df),
        "power": stations_df["power_kw"].to_numpy(dtype=float),
        "tariff": stations_df["tariff_idr_per_kwh"].to_numpy(dtype=float),
        "names": stations_df["name"].astype(str).to_numpy(),
    }
    stations_df.attrs[_STATION_ARRAY_CACHE_KEY] = cached
    return cached


def _decode_policy(x: np.ndarray, n_orders: int) -> tuple[np.ndarray, float, float, float]:
    """Extract the priority vector and three policy genes."""
    if len(x) < n_orders + 3:
        x = np.pad(x, (0, n_orders + 3 - len(x)), constant_values=0.5)
    priority = np.clip(x[:n_orders].astype(float), 0.0, 1.0)
    cutoff = float(np.clip(x[n_orders], 0.20, 0.85))
    theta_low = float(np.clip(x[n_orders + 1], 0.15, 0.45))
    theta_target = float(np.clip(x[n_orders + 2], 0.60, 1.00))
    # The target must stay meaningfully above the trigger.
    theta_target = float(min(1.0, max(theta_target, theta_low + 0.15)))
    return priority, cutoff, theta_low, theta_target


def decode_and_simulate(
    chromosome: np.ndarray,
    stations_df: pd.DataFrame,
    orders_df: pd.DataFrame,
    dist_matrix: np.ndarray,
    time_matrix: np.ndarray,
    config: SimConfig,
    record_events: bool = False,
) -> SimulationResult:
    """Decode one chromosome into a deterministic driver shift."""
    cfg = config
    x = np.asarray(chromosome, dtype=float).ravel()
    n = len(orders_df)
    priority, accept_cutoff, theta_low, theta_target = _decode_policy(x, n)

    order_arrays = _order_arrays(orders_df)
    req_time = order_arrays["req_time"]
    latest_pickup = order_arrays["latest_pickup"]
    order_ids = order_arrays["order_ids"]
    gross_fares = order_arrays["gross_fares"]

    # Local mirrors keep the hot loop fast.
    dist = np.asarray(dist_matrix, dtype=float)
    travel = np.asarray(time_matrix, dtype=float)
    cons = float(cfg.consumption_kwh_per_km)
    cap = float(cfg.battery_cap_kwh)
    safety = float(cfg.safety_buffer_soc)
    reserve = float(cfg.energy_reserve_soc)
    buffer_kwh = safety * cap
    speed = max(float(cfg.avg_speed_kmh), 1e-9)
    queue_min = float(cfg.charge_queue_min)
    platform_rate = float(cfg.platform_fee_rate)
    opp_rate = float(cfg.opp_cost_per_min_idr)
    service_min = float(cfg.pickup_service_min)
    shift_start = float(cfg.shift_start_min)
    shift_end = float(cfg.shift_end_min)

    n_stations = len(stations_df)
    station0 = 1 + 2 * n
    station_arrays = _station_arrays(stations_df)
    station_power = station_arrays["power"]
    station_tariff = station_arrays["tariff"]
    station_names = station_arrays["names"]

    # Node coordinate lookup for event logging.  Only needed when telemetry is
    # requested, so it is lazily constructed.
    coords = None
    if record_events:
        coords = np.empty((station0 + n_stations, 2), dtype=float)
        coords[0] = (cfg.depot_lat, cfg.depot_lon)
        coords[1 : 1 + n] = orders_df[["p_lat", "p_lon"]].to_numpy(dtype=float)
        coords[1 + n : 1 + 2 * n] = orders_df[["d_lat", "d_lon"]].to_numpy(
            dtype=float
        )
        coords[station0:] = stations_df[["lat", "lon"]].to_numpy(dtype=float)

    events: list[ShiftEvent] = []
    soc = float(np.clip(cfg.initial_soc, safety, 1.0))
    now = shift_start
    loc = 0
    driving_kwh = 0.0
    gross_total = 0.0
    platform_total = 0.0
    charging_cost_total = 0.0
    opp_cost_total = 0.0
    charging_min_total = 0.0
    idle_min_total = 0.0
    charge_stops = 0
    served = 0
    net_running = 0.0

    def _safe_end(t: float) -> float:
        # Guard against 1e-12 overshoots at the shift boundary.
        if t > shift_end and t - shift_end <= 1e-6:
            return shift_end
        return t

    def _add(
        event_type: EventType,
        start: float,
        end: float,
        from_node: int,
        to_node: int,
        soc_before: float,
        soc_after: float,
        energy_delta: float,
        gross: float,
        fee: float,
        charge_cost: float,
        opp_cost: float,
        label: str,
    ) -> None:
        if not record_events or coords is None:
            return
        events.append(
            ShiftEvent(
                step_idx=len(events),
                event_type=event_type,
                start_min=float(start),
                end_min=float(_safe_end(end)),
                from_lat=float(coords[from_node, 0]),
                from_lon=float(coords[from_node, 1]),
                to_lat=float(coords[to_node, 0]),
                to_lon=float(coords[to_node, 1]),
                soc_before=float(np.clip(soc_before, 0.0, 1.0)),
                soc_after=float(np.clip(soc_after, 0.0, 1.0)),
                energy_delta_kwh=float(energy_delta),
                gross_fare_idr=float(gross),
                platform_fee_idr=float(fee),
                charging_cost_idr=float(charge_cost),
                opp_cost_idr=float(opp_cost),
                cumulative_net_income_idr=float(net_running),
                label=label,
            )
        )

    _add(
        "START",
        now,
        now,
        0,
        0,
        soc,
        soc,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        "Shift start at depot",
    )

    # Time-aware priority dispatch.  Only orders inside a short look-ahead
    # window compete on their chromosome priority; this prevents a high-score
    # order at 20:00 from making the driver idle for ten hours after 06:00.
    pending: set[int] = {
        i for i in range(n) if priority[i] >= accept_cutoff - 1e-12
    }
    horizon = float(cfg.dispatch_horizon_min)
    stop_shift = False

    while pending and not stop_shift:
        eligible = [i for i in pending if now <= latest_pickup[i] + 1e-9]
        if not eligible:
            break

        window = [i for i in eligible if req_time[i] <= now + horizon + 1e-9]
        if window:
            i = max(window, key=lambda j: (priority[j], -req_time[j], -j))
        else:
            i = min(eligible, key=lambda j: (req_time[j], -priority[j], j))
        pending.discard(i)

        pickup_node = 1 + i
        dropoff_node = 1 + n + i

        # --------------------------------------------------- basic feasibility
        dh_min = float(travel[loc, pickup_node])
        if now + dh_min > latest_pickup[i] + 1e-9:
            continue

        dh_kwh = float(dist[loc, pickup_node]) * cons
        trip_kwh = float(dist[pickup_node, dropoff_node]) * cons
        required_kwh = dh_kwh + trip_kwh
        if safety + required_kwh / cap > 1.0 + 1e-9:
            continue  # impossible even with a full battery

        projected_soc = soc - required_kwh / cap
        need_charge = (soc <= theta_low + 1e-12) or (
            projected_soc < safety + reserve - 1e-12
        )

        # ------------------------------------------------------- charge detour
        if need_charge:
            target = float(
                min(1.0, max(theta_target, safety + required_kwh / cap + reserve))
            )
            best: tuple[float, int, int, float, float, float] | None = None

            for j in range(n_stations):
                station_node = station0 + j
                to_station_kwh = float(dist[loc, station_node]) * cons
                # The station must be reachable without breaching the buffer.
                if to_station_kwh > (soc - safety) * cap + 1e-12:
                    continue
                soc_at_station = soc - to_station_kwh / cap
                q_kwh = max(0.0, (target - soc_at_station) * cap)
                if q_kwh <= 1e-9:
                    continue
                power = max(float(station_power[j]), 1.0)
                dwell = q_kwh / power * 60.0 + queue_min
                t_to_station = float(travel[loc, station_node])
                t_to_pickup = float(travel[station_node, pickup_node])
                if now + t_to_station + dwell > latest_pickup[i] + 1e-9:
                    continue
                arrival_est = max(
                    now + t_to_station + dwell + t_to_pickup, req_time[i]
                )
                if (
                    arrival_est + service_min + float(travel[pickup_node, dropoff_node])
                    > shift_end + 1e-9
                ):
                    continue
                detour_cost = t_to_station + dwell + t_to_pickup
                if best is None or detour_cost < best[0]:
                    best = (
                        detour_cost,
                        j,
                        station_node,
                        target,
                        q_kwh,
                        dwell,
                    )

            if best is None:
                continue  # cannot charge and still serve this order

            _, station_idx, station_node, target, q_kwh, dwell = best
            to_station_kwh = float(dist[loc, station_node]) * cons

            if now + float(travel[loc, station_node]) > shift_end + 1e-9:
                stop_shift = True
                break

            soc_after_detour = soc - to_station_kwh / cap
            if soc_after_detour < safety - 1e-9:
                continue

            detour_start = now
            now += float(travel[loc, station_node])
            driving_kwh += to_station_kwh
            _add(
                "DEADHEAD",
                detour_start,
                now,
                loc,
                station_node,
                soc,
                soc_after_detour,
                -to_station_kwh,
                0.0,
                0.0,
                0.0,
                0.0,
                f"Detour to SPKLU {station_names[station_idx]}",
            )
            soc = soc_after_detour
            loc = station_node

            if now + dwell > shift_end + 1e-9:
                stop_shift = True
                break

            charge_start = now
            soc_before_charge = soc
            soc_after_charge = min(1.0, soc + q_kwh / cap)
            charge_cost = q_kwh * float(station_tariff[station_idx])
            opp_cost = dwell * opp_rate
            net_running -= charge_cost + opp_cost

            now += dwell
            soc = soc_after_charge
            charging_cost_total += charge_cost
            opp_cost_total += opp_cost
            charging_min_total += dwell
            charge_stops += 1

            _add(
                "CHARGE",
                charge_start,
                now,
                station_node,
                station_node,
                soc_before_charge,
                soc_after_charge,
                q_kwh,
                0.0,
                0.0,
                charge_cost,
                opp_cost,
                f"Charge at {station_names[station_idx]}",
            )

            # Recompute the remaining legs after the detour.
            dh_min = float(travel[loc, pickup_node])
            dh_kwh = float(dist[loc, pickup_node]) * cons
            trip_kwh = float(dist[pickup_node, dropoff_node]) * cons
            if now + dh_min > latest_pickup[i] + 1e-9:
                continue
            if soc - (dh_kwh + trip_kwh) / cap < safety - 1e-9:
                continue

        # ---------------------------------------------------------- drive empty
        dh_min = float(travel[loc, pickup_node])
        dh_kwh = float(dist[loc, pickup_node]) * cons
        arrival = now + dh_min
        if arrival > latest_pickup[i] + 1e-9:
            continue

        if dh_min > 1e-9:
            deadhead_start = now
            now = arrival
            soc_after_dh = soc - dh_kwh / cap
            if soc_after_dh < safety - 1e-9:
                stop_shift = True
                break
            driving_kwh += dh_kwh
            _add(
                "DEADHEAD",
                deadhead_start,
                now,
                loc,
                pickup_node,
                soc,
                soc_after_dh,
                -dh_kwh,
                0.0,
                0.0,
                0.0,
                0.0,
                f"Deadhead to Order #{int(order_ids[i])} pickup",
            )
            soc = soc_after_dh
            loc = pickup_node

        # ------------------------------------------------------- wait + pickup
        pickup_start = max(now, req_time[i])
        if pickup_start > now + 1e-9:
            wait_start = now
            idle = pickup_start - now
            now = pickup_start
            idle_min_total += idle
            _add(
                "WAIT",
                wait_start,
                now,
                loc,
                loc,
                soc,
                soc,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                f"Waiting for Order #{int(order_ids[i])}",
            )

        service_end = now + service_min
        trip_min = float(travel[pickup_node, dropoff_node])
        if service_end + trip_min > shift_end + 1e-9:
            stop_shift = True
            break

        _add(
            "PICKUP",
            now,
            service_end,
            pickup_node,
            pickup_node,
            soc,
            soc,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            f"Pickup Order #{int(order_ids[i])}",
        )
        now = service_end

        # -------------------------------------------------------------- paid trip
        trip_kwh = float(dist[pickup_node, dropoff_node]) * cons
        soc_after_trip = soc - trip_kwh / cap
        if soc_after_trip < safety - 1e-9:
            stop_shift = True
            break

        fare = float(gross_fares[i])
        fee = fare * platform_rate
        net_running += fare - fee
        start_trip = now
        now += trip_min
        driving_kwh += trip_kwh
        loc = dropoff_node
        soc = soc_after_trip
        served += 1
        gross_total += fare
        platform_total += fee

        _add(
            "DROPOFF",
            start_trip,
            now,
            pickup_node,
            dropoff_node,
            soc + trip_kwh / cap,
            soc,
            -trip_kwh,
            fare,
            fee,
            0.0,
            0.0,
            f"Drop-off Order #{int(order_ids[i])}",
        )

        if stop_shift:
            break

    # ---------------------------------------------------------------- shift end
    if now < shift_end:
        idle = shift_end - now
        wait_start = now
        now = shift_end
        idle_min_total += idle
        _add(
            "WAIT",
            wait_start,
            now,
            loc,
            loc,
            soc,
            soc,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            "End-of-shift idle time",
        )

    _add(
        "END",
        now,
        now,
        loc,
        loc,
        soc,
        soc,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        "Shift end",
    )

    net_income = net_running
    if served == 0:
        obj1 = 999.0
        obj2 = 999999.0
    else:
        obj1 = float(driving_kwh)
        obj2 = float(-net_income)

    return SimulationResult(
        obj1_battery_kwh=obj1,
        obj2_neg_income_idr=obj2,
        net_income_idr=float(net_income),
        gross_fare_idr=float(gross_total),
        total_platform_fee_idr=float(platform_total),
        total_charging_cost_idr=float(charging_cost_total),
        total_opp_cost_idr=float(opp_cost_total),
        total_charging_min=float(charging_min_total),
        total_idle_min=float(idle_min_total),
        served_orders=int(served),
        charge_stops=int(charge_stops),
        events=events,
    )


__all__ = ["ShiftEvent", "SimulationResult", "decode_and_simulate"]
