"""Folium map visualisation for a decoded shift and the SPKLU network."""

from __future__ import annotations

import pandas as pd
import folium

from config import SimConfig
from core.simulator import SimulationResult
from viz.telemetry_plots import minutes_to_hhmm


def _tooltip(event, extra: str = "") -> folium.Tooltip:
    soc_before = event.soc_before * 100.0
    soc_after = event.soc_after * 100.0
    html = (
        f"<b>{event.label}</b><br>"
        f"{minutes_to_hhmm(event.start_min)} – {minutes_to_hhmm(event.end_min)}<br>"
        f"SoC {soc_before:.1f}% → {soc_after:.1f}%"
    )
    if extra:
        html += "<br>" + extra
    return folium.Tooltip(html, sticky=True)


def build_route_map(
    result: SimulationResult,
    stations_df: pd.DataFrame,
    config: SimConfig,
    selected_label: str = "",
) -> folium.Map:
    """Interactive Surakarta map for one simulated shift."""
    m = folium.Map(
        location=[-7.562, 110.825],
        zoom_start=13,
        tiles="OpenStreetMap",
        control_scale=True,
    )

    # ---------------------------------------------------------------- depot
    folium.Marker(
        location=[config.depot_lat, config.depot_lon],
        tooltip=folium.Tooltip("<b>Driver depot</b><br>Start / end of shift", sticky=True),
        popup=folium.Popup("Driver depot", max_width=220),
        icon=folium.Icon(color="darkgreen", icon="home", prefix="fa"),
    ).add_to(m)

    # --------------------------------------------------------------- stations
    charge_labels = {
        e.label for e in result.events if e.event_type == "CHARGE"
    }
    stations_layer = folium.FeatureGroup(name="SPKLU stations", show=True)
    for row in stations_df.itertuples(index=False):
        visited = f"Charge at {row.name}" in charge_labels
        color = "red" if visited else "orange"
        popup_html = (
            f"<b>{row.name}</b><br>"
            f"Power: {row.power_kw:.0f} kW<br>"
            f"Tariff: {row.tariff_idr_per_kwh:,.0f} IDR/kWh<br>"
            f"{'✅ Visited during this shift' if visited else 'Available'}"
        )
        folium.Marker(
            location=[row.lat, row.lon],
            tooltip=folium.Tooltip(
                f"<b>{row.name}</b><br>{row.power_kw:.0f} kW"
                + ("<br><span style='color:#dc2626'>Visited</span>" if visited else ""),
                sticky=True,
            ),
            popup=folium.Popup(popup_html, max_width=280),
            icon=folium.Icon(color=color, icon="bolt", prefix="fa"),
        ).add_to(stations_layer)
    stations_layer.add_to(m)

    # ----------------------------------------------------------------- routes
    paid_layer = folium.FeatureGroup(name="Paid trip (pickup → drop-off)")
    deadhead_layer = folium.FeatureGroup(name="Deadhead")
    detour_layer = folium.FeatureGroup(name="Detour to SPKLU")
    stops_layer = folium.FeatureGroup(name="Pickup & drop-off points")

    for event in sorted(result.events, key=lambda e: e.step_idx):
        if event.event_type == "DEADHEAD":
            is_detour = event.label.startswith("Detour")
            layer = detour_layer if is_detour else deadhead_layer
            color = "#f97316" if is_detour else "#64748b"
            dash = "8,5" if is_detour else "4,6"
            folium.PolyLine(
                locations=[[event.from_lat, event.from_lon], [event.to_lat, event.to_lon]],
                color=color,
                weight=4.5 if is_detour else 2.5,
                opacity=0.9 if is_detour else 0.65,
                dash_array=dash,
                tooltip=_tooltip(event),
            ).add_to(layer)

        elif event.event_type == "DROPOFF":
            folium.PolyLine(
                locations=[[event.from_lat, event.from_lon], [event.to_lat, event.to_lon]],
                color="#16a34a",
                weight=5,
                opacity=0.9,
                tooltip=_tooltip(
                    event,
                    f"Gross fare: {event.gross_fare_idr:,.0f} IDR<br>"
                    f"Platform fee: {event.platform_fee_idr:,.0f} IDR",
                ),
            ).add_to(paid_layer)
            folium.CircleMarker(
                location=[event.to_lat, event.to_lon],
                radius=4,
                color="#15803d",
                fill=True,
                fill_color="#22c55e",
                fill_opacity=0.9,
                tooltip=_tooltip(event),
            ).add_to(stops_layer)

        elif event.event_type == "PICKUP":
            folium.CircleMarker(
                location=[event.from_lat, event.from_lon],
                radius=4,
                color="#1d4ed8",
                fill=True,
                fill_color="#3b82f6",
                fill_opacity=0.9,
                tooltip=_tooltip(event),
            ).add_to(stops_layer)

        elif event.event_type == "CHARGE":
            folium.CircleMarker(
                location=[event.to_lat, event.to_lon],
                radius=7,
                color="#c2410c",
                fill=True,
                fill_color="#fb923c",
                fill_opacity=0.8,
                tooltip=_tooltip(
                    event,
                    f"Energy: +{event.energy_delta_kwh:.3f} kWh<br>"
                    f"Charging cost: {event.charging_cost_idr:,.0f} IDR",
                ),
            ).add_to(stops_layer)

    paid_layer.add_to(m)
    deadhead_layer.add_to(m)
    detour_layer.add_to(m)
    stops_layer.add_to(m)
    folium.LayerControl(collapsed=False).add_to(m)

    return m


__all__ = ["build_route_map"]
