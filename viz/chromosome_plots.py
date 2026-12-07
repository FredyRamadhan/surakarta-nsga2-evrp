"""Chromosome and population inspection visualisations."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

from core.optimizer import GenerationSnapshot


def decode_policy_genes(x: np.ndarray) -> tuple[float, float, float]:
    """Return the three decoded policy genes from a chromosome."""
    x = np.asarray(x, dtype=float).ravel()
    n = len(x) - 3
    cutoff = float(np.clip(x[n], 0.20, 0.85))
    theta_low = float(np.clip(x[n + 1], 0.15, 0.45))
    theta_target = float(np.clip(x[n + 2], 0.60, 1.00))
    theta_target = float(min(1.0, max(theta_target, theta_low + 0.15)))
    return cutoff, theta_low, theta_target


def build_gene_heatmap(
    snapshot: GenerationSnapshot,
    num_orders: int,
) -> go.Figure:
    """Rows = individuals sorted by income, columns = genes."""
    X = np.asarray(snapshot.X, dtype=float)
    F = np.asarray(snapshot.F, dtype=float)
    net = -F[:, 1]
    order = np.argsort(net, kind="stable")[::-1]  # highest income first
    Xs = X[order]
    net_sorted = net[order]

    col_names = [f"Order {i}" for i in range(num_orders)] + [
        "Cutoff",
        "θ_low",
        "θ_target",
    ]
    row_labels = [
        f"#{int(i)} · {value:,.0f} IDR" for i, value in zip(order, net_sorted)
    ]

    fig = go.Figure(
        data=go.Heatmap(
            z=Xs,
            x=col_names,
            y=row_labels,
            colorscale="Turbo",
            zmin=0.0,
            zmax=1.0,
            colorbar=dict(title="Gene value"),
            hovertemplate="Individual %{y}<br>Gene %{x}<br>Value %{z:.3f}<extra></extra>",
        )
    )
    fig.update_layout(
        title=f"Population Gene Heatmap — Generation {snapshot.gen}",
        xaxis=dict(title="Chromosome genes", tickangle=-45),
        yaxis=dict(title="Individuals (sorted by net income)", autorange="reversed"),
        template="plotly_white",
        height=560,
        margin=dict(l=10, r=10, t=55, b=10),
    )
    return fig


def build_policy_tradeoff_figure(
    pareto_X: np.ndarray,
    pareto_F: np.ndarray,
) -> go.Figure:
    """Parallel-coordinates view of policy genes across the Pareto front."""
    X = np.asarray(pareto_X, dtype=float)
    F = np.asarray(pareto_F, dtype=float)
    net = -F[:, 1]
    n = X.shape[1] - 3
    cutoff = np.clip(X[:, n], 0.20, 0.85)
    theta_low = np.clip(X[:, n + 1], 0.15, 0.45)
    theta_target = np.clip(X[:, n + 2], 0.60, 1.00)

    fig = go.Figure(
        data=go.Parcoords(
            line=dict(
                color=net,
                colorscale="Viridis",
                showscale=True,
                colorbar=dict(title="Net income<br>(IDR)"),
            ),
            dimensions=[
                dict(label="Accept cutoff", values=cutoff, range=[0.18, 0.87]),
                dict(label="θ_low", values=theta_low, range=[0.13, 0.47]),
                dict(label="θ_target", values=theta_target, range=[0.58, 1.02]),
                dict(label="Net income", values=net, range=[float(net.min()), float(net.max())]),
            ],
            labelfont=dict(size=12),
            tickfont=dict(size=11),
        )
    )
    fig.update_layout(
        title="Policy Gene Trade-offs on the Final Pareto Front",
        template="plotly_white",
        height=450,
        margin=dict(l=40, r=40, t=70, b=30),
    )
    return fig


def build_gene_inspector_figure(x: np.ndarray) -> go.Figure:
    """Bar chart of order priority genes, with the acceptance cutoff marked."""
    x = np.asarray(x, dtype=float).ravel()
    n = len(x) - 3
    priority = np.clip(x[:n], 0.0, 1.0)
    cutoff, _, _ = decode_policy_genes(x)

    fig = go.Figure(
        go.Bar(
            x=np.arange(n),
            y=priority,
            marker=dict(
                color=priority,
                colorscale="Viridis",
                cmin=0.0,
                cmax=1.0,
                line=dict(color="rgba(15,23,42,0.2)", width=0.4),
            ),
            hovertemplate="Order %{x}<br>Priority %{y:.3f}<extra></extra>",
            name="Order priority",
        )
    )
    fig.add_hline(
        y=cutoff,
        line_dash="dash",
        line_color="#ef4444",
        annotation_text=f"Accept cutoff {cutoff:.2f}",
        annotation_position="top right",
    )
    fig.update_layout(
        title="Order Priority Genes",
        xaxis=dict(title="Order index", dtick=1),
        yaxis=dict(title="Priority score", range=[0, 1.05], gridcolor="rgba(148,163,184,0.15)"),
        template="plotly_white",
        height=320,
        margin=dict(l=10, r=10, t=50, b=10),
        showlegend=False,
    )
    return fig


__all__ = [
    "build_gene_heatmap",
    "build_gene_inspector_figure",
    "build_policy_tradeoff_figure",
    "decode_policy_genes",
]
