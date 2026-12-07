"""Data loading and synthetic Surakarta order generation.

Public API
----------
``load_stations``
    Load SPKLU stations from ``data/spklu_stations.csv`` and normalise them to
    the schema used by the simulator.  A deterministic four-station fallback is
    returned when the file is missing, empty, unreadable, or contains no
    stations near Surakarta.

``generate_orders``
    Create a reproducible set of ride-sharing orders with realistic
    morning/lunch/evening peaks inside the Surakarta bounding box.

``build_distance_matrices``
    Build Haversine (× road-factor) distance and travel-time matrices for the
    depot, sorted pickup/drop-off nodes, and SPKLU stations.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from config import SimConfig

DATA_DIR = Path(__file__).resolve().parent
SURAKARTA_CENTER = (-7.562, 110.825)

# A slightly expanded box around Solo so that nearby suburban SPKLUs are usable.
STATION_FILTER_BBOX = {
    "lat_min": -7.68,
    "lat_max": -7.43,
    "lon_min": 110.68,
    "lon_max": 110.96,
}

REQUIRED_ORDER_COLUMNS = [
    "order_id",
    "req_time",
    "latest_pickup",
    "p_lat",
    "p_lon",
    "d_lat",
    "d_lon",
    "trip_km",
    "gross_fare",
]


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------
def haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance in kilometres, vectorised over NumPy inputs."""
    lat1 = np.asarray(lat1, dtype=float)
    lon1 = np.asarray(lon1, dtype=float)
    lat2 = np.asarray(lat2, dtype=float)
    lon2 = np.asarray(lon2, dtype=float)

    radius_km = 6371.0088
    dlat = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)
    a = (
        np.sin(dlat / 2.0) ** 2
        + np.cos(np.radians(lat1))
        * np.cos(np.radians(lat2))
        * np.sin(dlon / 2.0) ** 2
    )
    return radius_km * 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


# ---------------------------------------------------------------------------
# SPKLU stations
# ---------------------------------------------------------------------------
def _fallback_stations() -> pd.DataFrame:
    """Four well-known Surakarta SPKLU locations (used when no CSV is usable)."""
    rows = [
        (9001, "SPKLU PLN ULP Manahan", -7.553458, 110.805540, 22.0, 2466.0),
        (9002, "SPKLU Solo Paragon", -7.562500, 110.813000, 22.0, 2466.0),
        (9003, "SPKLU UNS Kentingan", -7.558300, 110.856000, 22.0, 2466.0),
        (9004, "SPKLU Gladag", -7.566500, 110.823000, 25.0, 2466.0),
    ]
    return pd.DataFrame(
        rows,
        columns=[
            "station_id",
            "name",
            "lat",
            "lon",
            "power_kw",
            "tariff_idr_per_kwh",
        ],
    )


def _normalise_station_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Map the raw PLN export (or a curated CSV) to the simulator schema."""
    df = df.copy()

    rename_map = {
        "location_name": "name",
        "station_name": "name",
        "latitude": "lat",
        "longitude": "lon",
        "station_power_kW": "power_kw",
        "station_power_kw": "power_kw",
        "power_kW": "power_kw",
        "tariff": "tariff_idr_per_kwh",
    }
    df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})

    if "name" not in df.columns:
        if "station_id" in df.columns:
            df["name"] = "SPKLU #" + df["station_id"].astype(str)
        else:
            df["name"] = "SPKLU"
    if "station_id" not in df.columns:
        df["station_id"] = np.arange(1, len(df) + 1)
    if "tariff_idr_per_kwh" not in df.columns:
        df["tariff_idr_per_kwh"] = 2466.0
    if "power_kw" not in df.columns:
        df["power_kw"] = 22.0

    for col in ["station_id", "lat", "lon", "power_kw", "tariff_idr_per_kwh"]:
        if col not in df.columns:
            return _fallback_stations()
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["station_id", "lat", "lon", "power_kw"])
    df = df[df["power_kw"] > 0]
    df["station_id"] = df["station_id"].astype(int)
    df["name"] = df["name"].astype(str)
    df["power_kw"] = df["power_kw"].astype(float)
    df["tariff_idr_per_kwh"] = (
        df["tariff_idr_per_kwh"]
        .fillna(2466.0)
        .replace([np.inf, -np.inf], 2466.0)
        .clip(lower=500.0)
    )

    # Keep stations in the Surakarta metropolitan area only.
    box = STATION_FILTER_BBOX
    in_box = (
        df["lat"].between(box["lat_min"], box["lat_max"])
        & df["lon"].between(box["lon_min"], box["lon_max"])
    )
    df = df[in_box]

    if df.empty:
        return _fallback_stations()

    # Remove duplicate physical stations (raw PLN export repeats per connector).
    df = df.drop_duplicates(subset=["station_id"], keep="first")
    df = df.sort_values("station_id").reset_index(drop=True)

    return df[
        ["station_id", "name", "lat", "lon", "power_kw", "tariff_idr_per_kwh"]
    ].reset_index(drop=True)


def load_stations(path: str | Path | None = None) -> pd.DataFrame:
    """Load and normalise SPKLU stations, with a safe offline fallback."""
    csv_path = Path(path) if path is not None else DATA_DIR / "spklu_stations.csv"

    try:
        if not csv_path.exists() or csv_path.stat().st_size == 0:
            return _fallback_stations()
        raw = pd.read_csv(csv_path, low_memory=False)
    except Exception:
        return _fallback_stations()

    if raw.empty:
        return _fallback_stations()

    # Honour an explicit active flag when the export provides one.
    if "status_active" in raw.columns:
        active = pd.to_numeric(raw["status_active"], errors="coerce")
        active_rows = raw[active == 1]
        if not active_rows.empty:
            raw = active_rows

    try:
        stations = _normalise_station_frame(raw)
    except Exception:
        return _fallback_stations()

    if stations.empty:
        return _fallback_stations()
    return stations


# ---------------------------------------------------------------------------
# Synthetic orders
# ---------------------------------------------------------------------------
_HOTSPOTS = np.array(
    [
        [-7.5660, 110.8210],  # Pasar Klewer / Kraton
        [-7.5570, 110.8170],  # Solo Paragon / Yosodipuro
        [-7.5530, 110.8060],  # Manahan
        [-7.5580, 110.8560],  # UNS Kentingan
        [-7.5480, 110.7660],  # Kartasura / Solo Baru
        [-7.5610, 110.8420],  # Jebres / UNSVI
        [-7.5720, 110.8310],  # Pasar Kliwon
        [-7.5450, 110.8350],  # Banjarsari
        [-7.5700, 110.7900],  # Laweyan
    ],
    dtype=float,
)


def generate_orders(
    num_orders: int,
    config: SimConfig | None = None,
    seed: int | None = None,
) -> pd.DataFrame:
    """Generate a deterministic order set with realistic demand peaks."""
    cfg = config or SimConfig()
    n = int(max(1, num_orders))
    rng = np.random.default_rng(cfg.seed if seed is None else seed)

    shift_start = cfg.shift_start_min
    shift_end = cfg.shift_end_min
    lo_t = shift_start + 10
    hi_t = shift_end - 40

    # Mixture: morning, lunch, evening peaks plus a uniform background.
    kind = rng.choice(4, size=n, p=[0.28, 0.17, 0.37, 0.18])
    peaks = np.array([420.0, 720.0, 1050.0])  # 07:00, 12:00, 17:30
    spreads = np.array([45.0, 40.0, 65.0])
    req_time = np.empty(n, dtype=float)
    for i in range(n):
        if kind[i] < 3:
            req_time[i] = rng.normal(peaks[kind[i]], spreads[kind[i]])
        else:
            req_time[i] = rng.uniform(shift_start + 15, shift_end - 60)
    req_time = np.clip(req_time, lo_t, hi_t)
    req_time = np.sort(np.round(req_time).astype(int))

    lat_min, lat_max = cfg.bbox_lat_min, cfg.bbox_lat_max
    lon_min, lon_max = cfg.bbox_lon_min, cfg.bbox_lon_max

    def _sample_point() -> tuple[float, float]:
        if rng.random() < 0.58:
            base = _HOTSPOTS[rng.integers(0, len(_HOTSPOTS))]
            lat = rng.normal(base[0], 0.0065)
            lon = rng.normal(base[1], 0.0080)
        else:
            lat = rng.uniform(lat_min, lat_max)
            lon = rng.uniform(lon_min, lon_max)
        return float(np.clip(lat, lat_min, lat_max)), float(
            np.clip(lon, lon_min, lon_max)
        )

    p_lat = np.empty(n)
    p_lon = np.empty(n)
    d_lat = np.empty(n)
    d_lon = np.empty(n)
    trip_km = np.empty(n)

    for i in range(n):
        p_lat[i], p_lon[i] = _sample_point()
        # Resample drop-offs that are implausibly short; fall back to the last
        # candidate after a few attempts so generation always terminates.
        best = (0.0, 0.0, 0.0)
        for _ in range(10):
            dlat, dlon = _sample_point()
            km = float(
                haversine_km(p_lat[i], p_lon[i], dlat, dlon) * cfg.road_factor
            )
            best = (dlat, dlon, km)
            if km >= 0.8:
                break
        d_lat[i], d_lon[i], trip_km[i] = best

    peak_multiplier = 1.0 + 0.12 * (
        1.0
        - np.minimum(
            np.min(
                np.stack(
                    [np.abs(req_time - peak) for peak in peaks], axis=1
                ),
                axis=1,
            )
            / 120.0,
            1.0,
        )
    )
    surge = rng.uniform(0.92, 1.32, size=n) * peak_multiplier
    gross_fare = np.round((9000.0 + 2600.0 * trip_km) * surge / 500.0) * 500.0

    latest_pickup = np.minimum(
        req_time + rng.integers(8, 24, size=n), shift_end - 15
    )

    orders = pd.DataFrame(
        {
            "order_id": np.arange(n, dtype=int),
            "req_time": req_time.astype(int),
            "latest_pickup": latest_pickup.astype(int),
            "p_lat": p_lat,
            "p_lon": p_lon,
            "d_lat": d_lat,
            "d_lon": d_lon,
            "trip_km": trip_km,
            "gross_fare": gross_fare.astype(float),
        }
    )
    return orders[REQUIRED_ORDER_COLUMNS].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Distance / time matrices
# ---------------------------------------------------------------------------
def build_node_coordinates(
    orders_df: pd.DataFrame,
    stations_df: pd.DataFrame,
    config: SimConfig | None = None,
) -> np.ndarray:
    """Return coordinates ordered as depot, pickups, drop-offs, stations."""
    cfg = config or SimConfig()
    coords: list[tuple[float, float]] = [(cfg.depot_lat, cfg.depot_lon)]
    coords.extend(
        (float(row.p_lat), float(row.p_lon))
        for row in orders_df.itertuples(index=False)
    )
    coords.extend(
        (float(row.d_lat), float(row.d_lon))
        for row in orders_df.itertuples(index=False)
    )
    coords.extend(
        (float(row.lat), float(row.lon))
        for row in stations_df.itertuples(index=False)
    )
    return np.asarray(coords, dtype=float)


def build_distance_matrices(
    orders_df: pd.DataFrame,
    stations_df: pd.DataFrame,
    config: SimConfig | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build road-adjusted distance (km) and time (minutes) matrices.

    Node order:
    ``0`` depot, ``1..N`` pickups, ``N+1..2N`` drop-offs,
    ``2N+1..2N+S`` SPKLU stations.
    """
    cfg = config or SimConfig()
    coords = build_node_coordinates(orders_df, stations_df, cfg)
    lat = coords[:, 0][:, None]
    lon = coords[:, 1][:, None]
    dist = haversine_km(lat, lon, lat.T, lon.T) * cfg.road_factor
    dist = np.asarray(dist, dtype=float)
    np.fill_diagonal(dist, 0.0)
    time = dist / max(cfg.avg_speed_kmh, 1e-9) * 60.0
    np.fill_diagonal(time, 0.0)
    return dist, time


__all__ = [
    "REQUIRED_ORDER_COLUMNS",
    "build_distance_matrices",
    "build_node_coordinates",
    "generate_orders",
    "haversine_km",
    "load_stations",
]
