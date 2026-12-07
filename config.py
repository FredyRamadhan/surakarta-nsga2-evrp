"""Central configuration for the Surakarta EV motorcycle ride-sharing simulator.

The values in :class:`SimConfig` follow the project specification.  A handful of
extra fields (depot location, routing factor, small operational margins) are
included so the simulator can remain deterministic and self-contained without
requiring a downloaded OSM graph.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass
class SimConfig:
    # ------------------------------------------------------------------ shift
    shift_start_min: int = 360          # 06:00
    shift_end_min: int = 1320           # 22:00

    # ------------------------------------------------------------ EV motorcycle
    battery_cap_kwh: float = 2.0        # usable kWh
    consumption_kwh_per_km: float = 0.032
    safety_buffer_soc: float = 0.10     # hard minimum state of charge
    avg_speed_kmh: float = 30.0
    initial_soc: float = 1.0

    # --------------------------------------------------------------- economics
    platform_fee_rate: float = 0.20     # GoJek / Grab commission
    electricity_cost_idr: float = 2466.0
    opp_cost_per_min_idr: float = 300.0

    # ----------------------------------------------------------------- NSGA-II
    pop_size: int = 100
    n_gen: int = 150
    crossover_prob: float = 0.9
    crossover_eta: float = 15.0
    mutation_eta: float = 20.0
    seed: int = 42

    # ------------------------------------------------- routing / geography
    depot_lat: float = -7.5620
    depot_lon: float = 110.8250
    road_factor: float = 1.35
    bbox_lat_min: float = -7.585
    bbox_lat_max: float = -7.540
    bbox_lon_min: float = 110.790
    bbox_lon_max: float = 110.860

    # ----------------------------------------------------- operational details
    pickup_service_min: float = 1.5
    charge_queue_min: float = 6.0        # queue / plug-in overhead at an SPKLU
    energy_reserve_soc: float = 0.02     # extra margin above the hard safety buffer
    dispatch_horizon_min: float = 30.0   # priority window for order dispatch

    def to_dict(self) -> dict:
        """Return a plain dictionary (useful for Streamlit cache keys)."""
        return asdict(self)
