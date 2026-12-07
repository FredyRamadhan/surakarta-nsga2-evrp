"""Visualisations of the NSGA-II evolutionary process."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

from core.optimizer import GenerationSnapshot

RANK_COLORS = {
    "Front 1": "#16a34a",
    "Front 2": "#f59e0b",
    "Front 3+": "#94a3b8",
}


def _valid_mask(F: np.ndarray) -> np.ndarray:
    return (
        np.isfinite(F).all(axis=1)
        & (F[:, 0] < 900.0)
        & (F[:, 1] < 900_000.0)
    )


def _axes_limits(history: list[GenerationSnapshot]) -> tuple[list[float], list[float]]:
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    for snap in history:
        F = np.asarray(snap.F, dtype=float)
        if len(F) == 0:
            continue
        valid = _valid_mask(F)
        if valid.any():
            xs.append(F[valid, 0])
            ys.append(-F[valid, 1])
    if not xs:
        return [0.0, 10.0], [0.0, 100_000.0]

    all_x = np.concatenate(xs)
    all_y = np.concatenate(ys)
    x_lo, x_hi = float(np.min(all_x)), float(np.max(all_x))
    y_lo, y_hi = float(np.min(all_y)), float(np.max(all_y))
    x_pad = max(0.5, (x_hi - x_lo) * 0.08)
    y_pad = max(1000.0, (y_hi - y_lo) * 0.08)
    return [max(0.0, x_lo - x_pad), x_hi + x_pad], [y_lo - y_pad, y_hi + y_pad]


def _scatter_traces(
    F: np.ndarray,
    ranks: np.ndarray,
    show_front_line: bool = True,
) -> list[go.Scatter]:
    """Build the four population traces for one generation."""
    valid = _valid_mask(F)
    Fv = F[valid] if valid.any() else np.empty((0, 2), dtype=float)
    rv = ranks[valid] if valid.any() else np.empty(0, dtype=int)
    net = -Fv[:, 1] if len(Fv) else np.empty(0)
    idx = np.arange(len(F))[valid] if valid.any() else np.empty(0, dtype=int)

    masks = {
        "Front 1": rv == 0,
        "Front 2": rv == 1,
        "Front 3+": rv >= 2,
    }

    traces: list[go.Scatter] = []
    for label, mask in masks.items():
        traces.append(
            go.Scatter(
                x=Fv[mask, 0] if len(Fv) else [],
                y=net[mask] if len(net) else [],
                mode="markers",
                name=label,
                marker=dict(
                    color=RANK_COLORS[label],
                    size=9 if label == "Front 1" else 6,
                    opacity=0.9 if label == "Front 1" else 0.65,
                    line=dict(width=0.6, color="white"),
                ),
                customdata=(
                    np.column_stack([idx[mask], rv[mask]])
                    if mask.any()
                    else np.empty((0, 2), dtype=float)
                ),
                hovertemplate=(
                    "Individual #%{customdata[0]}<br>"
                    "Rank %{customdata[1]}<br>"
                    "Battery %{x:.3f} kWh<br>"
                    "Net income %{y:,.0f} IDR<extra></extra>"
                ),
            )
        )

    if show_front_line and masks["Front 1"].sum() > 1:
        front = Fv[masks["Front 1"]]
        front_net = net[masks["Front 1"]]
        order = np.argsort(front[:, 0])
        line_x, line_y = front[order, 0], front_net[order]
    else:
        line_x, line_y = [], []
    traces.append(
        go.Scatter(
            x=line_x,
            y=line_y,
            mode="lines",
            name="Front 1 envelope",
            line=dict(color=RANK_COLORS["Front 1"], width=1.6, dash="dot"),
            hoverinfo="skip",
            showlegend=False,
        )
    )
    return traces


def build_population_scatter(snapshot: GenerationSnapshot) -> go.Figure:
    """Scatter of one generation: battery consumption vs. net income."""
    traces = _scatter_traces(snapshot.F, snapshot.ranks)
    fig = go.Figure(data=traces)
    fig.update_layout(
        title=f"Population at Generation {snapshot.gen}",
        xaxis=dict(title="Battery consumption (kWh) — minimise", gridcolor="rgba(148,163,184,0.15)"),
        yaxis=dict(title="Net income (IDR) — maximise", tickformat=",.0f", gridcolor="rgba(148,163,184,0.15)"),
        template="plotly_white",
        height=480,
        margin=dict(l=10, r=10, t=55, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        hovermode="closest",
    )
    if not traces:
        fig.add_annotation(
            text="No feasible individuals in this generation",
            x=0.5,
            y=0.5,
            xref="paper",
            yref="paper",
            showarrow=False,
            font=dict(size=15, color="#94a3b8"),
        )
    return fig


def build_evolution_animation(history: list[GenerationSnapshot]) -> go.Figure:
    """Animated population scatter with a built-in play button and slider."""
    if not history:
        return go.Figure()

    xlim, ylim = _axes_limits(history)
    # Keep the animation light enough for a browser.
    stride = max(1, int(np.ceil(len(history) / 90)))
    snaps = history[::stride]
    if history[-1] is not snaps[-1]:
        snaps.append(history[-1])

    first = _scatter_traces(snaps[0].F, snaps[0].ranks)
    fig = go.Figure(data=first)
    frames = []
    for snap in snaps:
        frames.append(
            go.Frame(
                name=str(snap.gen),
                data=_scatter_traces(snap.F, snap.ranks),
            )
        )
    fig.frames = frames

    slider_steps = [
        {
            "args": [
                [frame.name],
                {
                    "frame": {"duration": 0, "redraw": True},
                    "mode": "immediate",
                    "transition": {"duration": 0},
                },
            ],
            "label": frame.name,
            "method": "animate",
        }
        for frame in frames
    ]

    fig.update_layout(
        title="NSGA-II Population Evolution",
        xaxis=dict(
            title="Battery consumption (kWh) — minimise",
            range=xlim,
            gridcolor="rgba(148,163,184,0.15)",
        ),
        yaxis=dict(
            title="Net income (IDR) — maximise",
            range=ylim,
            tickformat=",.0f",
            gridcolor="rgba(148,163,184,0.15)",
        ),
        template="plotly_white",
        height=520,
        margin=dict(l=10, r=10, t=55, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        hovermode="closest",
        updatemenus=[
            {
                "type": "buttons",
                "direction": "left",
                "x": 0.0,
                "y": 1.16,
                "showactive": False,
                "buttons": [
                    {
                        "label": "▶ Play",
                        "method": "animate",
                        "args": [
                            None,
                            {
                                "frame": {"duration": 90, "redraw": True},
                                "fromcurrent": True,
                                "transition": {"duration": 0},
                            },
                        ],
                    },
                    {
                        "label": "❚❚ Pause",
                        "method": "animate",
                        "args": [
                            [None],
                            {
                                "frame": {"duration": 0, "redraw": False},
                                "mode": "immediate",
                                "transition": {"duration": 0},
                            },
                        ],
                    },
                ],
            }
        ],
        sliders=[
            {
                "active": 0,
                "currentvalue": {"prefix": "Generation ", "font": {"size": 14}},
                "pad": {"t": 45},
                "len": 0.98,
                "x": 0.01,
                "steps": slider_steps,
            }
        ],
    )
    return fig


def build_hypervolume_figure(history: list[GenerationSnapshot]) -> go.Figure:
    gens = [s.gen for s in history]
    hv = [s.hypervolume for s in history]
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=gens,
            y=hv,
            mode="lines+markers",
            name="Hypervolume",
            line=dict(color="#2563eb", width=2.6),
            marker=dict(size=3),
            hovertemplate="Generation %{x}<br>HV %{y:.4g}<extra></extra>",
        )
    )
    fig.update_layout(
        title="Hypervolume Convergence",
        xaxis=dict(title="Generation", gridcolor="rgba(148,163,184,0.15)"),
        yaxis=dict(title="Hypervolume (first front)", gridcolor="rgba(148,163,184,0.15)"),
        template="plotly_white",
        height=300,
        margin=dict(l=10, r=10, t=50, b=10),
        showlegend=False,
    )
    return fig


def build_front_size_figure(history: list[GenerationSnapshot]) -> go.Figure:
    gens = [s.gen for s in history]
    sizes = [int(np.sum(s.ranks == 0)) for s in history]
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=gens,
            y=sizes,
            mode="lines+markers",
            name="First-front size",
            line=dict(color="#f59e0b", width=2.6),
            marker=dict(size=3),
            hovertemplate="Generation %{x}<br>Front 1 size %{y}<extra></extra>",
        )
    )
    fig.update_layout(
        title="Pareto Front Size over Generations",
        xaxis=dict(title="Generation", gridcolor="rgba(148,163,184,0.15)"),
        yaxis=dict(title="Individuals in Front 1", gridcolor="rgba(148,163,184,0.15)"),
        template="plotly_white",
        height=300,
        margin=dict(l=10, r=10, t=50, b=10),
        showlegend=False,
    )
    return fig


__all__ = [
    "RANK_COLORS",
    "build_evolution_animation",
    "build_front_size_figure",
    "build_hypervolume_figure",
    "build_population_scatter",
]
