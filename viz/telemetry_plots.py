"""Telemetry visualisations for a single decoded driver shift."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from config import SimConfig
from core.simulator import SimulationResult

EVENT_COLORS = {
    "START": "#2ca02c",
    "DEADHEAD": "#8c8c8c",
    "PICKUP": "#1f77b4",
    "DROPOFF": "#2ca02c",
    "CHARGE": "#ff7f0e",
    "WAIT": "#9467bd",
    "END": "#d62728",
}


def minutes_to_hhmm(minutes: float) -> str:
    minutes = float(minutes)
    hours = int(minutes // 60)
    mins = int(round(minutes - hours * 60))
    if mins == 60:
        hours += 1
        mins = 0
    return f"{hours:02d}:{mins:02d}"


def events_to_dataframe(result: SimulationResult) -> pd.DataFrame:
    """Convert the event list into a display/export-friendly dataframe."""
    rows = []
    for e in result.events:
        rows.append(
            {
                "step": e.step_idx,
                "event": e.event_type,
                "start": minutes_to_hhmm(e.start_min),
                "end": minutes_to_hhmm(e.end_min),
                "duration_min": round(e.end_min - e.start_min, 2),
                "soc_before_pct": round(e.soc_before * 100.0, 2),
                "soc_after_pct": round(e.soc_after * 100.0, 2),
                "energy_kwh": round(e.energy_delta_kwh, 4),
                "gross_fare_idr": round(e.gross_fare_idr, 0),
                "platform_fee_idr": round(e.platform_fee_idr, 0),
                "charging_cost_idr": round(e.charging_cost_idr, 0),
                "opportunity_cost_idr": round(e.opp_cost_idr, 0),
                "cumulative_net_income_idr": round(e.cumulative_net_income_idr, 0),
                "label": e.label,
                    "start_min": round(e.start_min, 3),
                "end_min": round(e.end_min, 3),
                "from_lat": e.from_lat,
                "from_lon": e.from_lon,
                "to_lat": e.to_lat,
                "to_lon": e.to_lon,
            }
        )
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values("step").reset_index(drop=True)
    return df


def build_soc_figure(
    result: SimulationResult,
    config: SimConfig,
    theta_low: float | None = None,
    theta_target: float | None = None,
) -> go.Figure:
    """Battery SoC (%) over the driver's shift."""
    events = sorted(result.events, key=lambda e: e.step_idx)
    xs: list[float] = [config.shift_start_min, config.shift_start_min]
    ys: list[float] = [config.initial_soc * 100.0, config.initial_soc * 100.0]
    hover: list[str] = ["Shift start", "Shift start"]

    for e in events:
        if e.event_type in ("START", "END"):
            continue
        xs.extend([e.start_min, e.end_min])
        ys.extend([e.soc_before * 100.0, e.soc_after * 100.0])
        hover.extend(
            [
                f"{e.label}<br>{minutes_to_hhmm(e.start_min)} · {e.soc_before * 100:.1f}%",
                f"{e.label}<br>{minutes_to_hhmm(e.end_min)} · {e.soc_after * 100:.1f}%",
            ]
        )

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=xs,
            y=ys,
            mode="lines",
            name="State of charge",
            line=dict(color="#00c2a8", width=2.6),
            customdata=hover,
            hovertemplate="%{customdata}<extra></extra>",
        )
    )

    # Mark charging stops.
    charge_x = [e.end_min for e in events if e.event_type == "CHARGE"]
    charge_y = [e.soc_after * 100.0 for e in events if e.event_type == "CHARGE"]
    if charge_x:
        fig.add_trace(
            go.Scatter(
                x=charge_x,
                y=charge_y,
                mode="markers",
                name="Charged",
                marker=dict(color="#ff7f0e", size=10, symbol="diamond"),
                hovertemplate="Charge finished %{x:.0f} min<br>SoC %{y:.1f}%<extra></extra>",
            )
        )

    fig.add_hline(
        y=config.safety_buffer_soc * 100.0,
        line_dash="dash",
        line_color="#ef4444",
        annotation_text=f"Safety buffer {config.safety_buffer_soc * 100:.0f}%",
        annotation_position="bottom right",
    )
    if theta_low is not None:
        fig.add_hline(
            y=float(theta_low) * 100.0,
            line_dash="dot",
            line_color="#f59e0b",
            annotation_text=f"θ_low {float(theta_low) * 100:.0f}%",
            annotation_position="top right",
        )
    if theta_target is not None:
        fig.add_hline(
            y=float(theta_target) * 100.0,
            line_dash="dot",
            line_color="#8b5cf6",
            annotation_text=f"θ_target {float(theta_target) * 100:.0f}%",
            annotation_position="bottom right",
        )

    fig.update_layout(
        title="Battery State of Charge during the Shift",
        xaxis=dict(
            title="Time of day",
            tickmode="array",
            tickvals=[360, 480, 600, 720, 840, 960, 1080, 1200, 1320],
            ticktext=["06:00", "08:00", "10:00", "12:00", "14:00", "16:00", "18:00", "20:00", "22:00"],
            range=[config.shift_start_min, config.shift_end_min],
            gridcolor="rgba(148,163,184,0.15)",
        ),
        yaxis=dict(
            title="State of charge (%)",
            range=[0, 102],
            gridcolor="rgba(148,163,184,0.15)",
        ),
        hovermode="x unified",
        template="plotly_white",
        height=390,
        margin=dict(l=10, r=10, t=55, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
    )
    return fig


def build_income_cost_figure(result: SimulationResult, config: SimConfig) -> go.Figure:
    """Cumulative net income plus the three cost components."""
    events = sorted(result.events, key=lambda e: e.step_idx)

    times = [config.shift_start_min]
    net = [0.0]
    gross = [0.0]
    fees = [0.0]
    charging = [0.0]
    opp = [0.0]

    fee_run = gross_run = charge_run = opp_run = 0.0
    for e in events:
        if e.event_type in ("START", "END"):
            continue
        gross_run += e.gross_fare_idr
        fee_run += e.platform_fee_idr
        charge_run += e.charging_cost_idr
        opp_run += e.opp_cost_idr
        times.append(e.end_min)
        net.append(e.cumulative_net_income_idr)
        gross.append(gross_run)
        fees.append(fee_run)
        charging.append(charge_run)
        opp.append(opp_run)

    if len(times) == 1:
        times.append(config.shift_end_min)
        for series in (net, gross, fees, charging, opp):
            series.append(series[0])

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Scatter(
            x=times,
            y=gross,
            mode="lines",
            name="Cumulative gross fare",
            line=dict(color="#94a3b8", width=1.5, dash="dot"),
            hovertemplate="Gross fare %{y:,.0f} IDR<extra></extra>",
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=times,
            y=net,
            mode="lines+markers",
            name="Cumulative net income",
            line=dict(color="#16a34a", width=2.8),
            marker=dict(size=4),
            hovertemplate="Net income %{y:,.0f} IDR<extra></extra>",
        ),
        secondary_y=False,
    )

    fig.add_trace(
        go.Scatter(
            x=times,
            y=fees,
            mode="lines",
            name="Platform fee",
            stackgroup="costs",
            line=dict(color="#ef4444", width=1),
            hovertemplate="Platform fee %{y:,.0f} IDR<extra></extra>",
        ),
        secondary_y=True,
    )
    fig.add_trace(
        go.Scatter(
            x=times,
            y=charging,
            mode="lines",
            name="Electricity cost",
            stackgroup="costs",
            line=dict(color="#f59e0b", width=1),
            hovertemplate="Electricity %{y:,.0f} IDR<extra></extra>",
        ),
        secondary_y=True,
    )
    fig.add_trace(
        go.Scatter(
            x=times,
            y=opp,
            mode="lines",
            name="Opportunity cost",
            stackgroup="costs",
            line=dict(color="#8b5cf6", width=1),
            hovertemplate="Opportunity cost %{y:,.0f} IDR<extra></extra>",
        ),
        secondary_y=True,
    )

    fig.update_layout(
        title="Cumulative Net Income and Cost Breakdown",
        xaxis=dict(
            title="Time of day",
            tickmode="array",
            tickvals=[360, 480, 600, 720, 840, 960, 1080, 1200, 1320],
            ticktext=["06:00", "08:00", "10:00", "12:00", "14:00", "16:00", "18:00", "20:00", "22:00"],
            range=[config.shift_start_min, config.shift_end_min],
            gridcolor="rgba(148,163,184,0.15)",
        ),
        yaxis=dict(
            title="Income (IDR)",
            tickformat=",.0f",
            gridcolor="rgba(148,163,184,0.15)",
        ),
        yaxis2=dict(
            title="Costs (IDR)",
            tickformat=",.0f",
            gridcolor="rgba(148,163,184,0.08)",
            showgrid=False,
        ),
        hovermode="x unified",
        template="plotly_white",
        height=430,
        margin=dict(l=10, r=10, t=55, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
    )
    return fig


__all__ = [
    "EVENT_COLORS",
    "build_income_cost_figure",
    "build_soc_figure",
    "events_to_dataframe",
    "minutes_to_hhmm",
]
