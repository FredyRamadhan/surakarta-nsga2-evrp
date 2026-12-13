"""Educational visualisers for every stage of the NSGA-II pipeline.

Two families of helpers live here:

``plot_*``
    Publication-grade :mod:`matplotlib` figures (``dpi=200``) used by the
    notebook and the documentation.  Every function returns a ``Figure``.

``plotly_*``
    Interactive :mod:`plotly` figures used by the *NSGA-II Step-by-Step
    Explainer* tab in the Streamlit dashboard.

The functions are deliberately stateless: they receive already-recorded data
(``EnvironmentalSelectionSnapshot``, ``ReproductionTrace``, ``SimulationResult``)
and never re-run the optimiser.
"""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Rectangle

from config import SimConfig
from core.nsga2_tracer import (
    EnvironmentalSelectionSnapshot,
    ReproductionTrace,
    penalty_mask,
    select_knee_point,
)
from core.optimizer import GenerationSnapshot
from core.simulator import SimulationResult
from viz.telemetry_plots import minutes_to_hhmm

# ---------------------------------------------------------------------------
# Shared palette
# ---------------------------------------------------------------------------

GREEN = "#16a34a"
BLUE = "#2563eb"
ORANGE = "#f97316"
RED = "#ef4444"
PURPLE = "#8b5cf6"
TEAL = "#0891b2"
SLATE = "#64748b"
DARK = "#1f2933"
GRID = "rgba(148,163,184,0.25)"
GRID_MAT = "#cbd5e1"

FRONT_COLORS = [GREEN, "#f59e0b", BLUE, PURPLE, RED, TEAL, "#94a3b8"]

EVENT_COLORS_MAT = {
    "START": GREEN,
    "DEADHEAD": SLATE,
    "PICKUP": BLUE,
    "DROPOFF": "#15803d",
    "CHARGE": ORANGE,
    "WAIT": PURPLE,
    "END": RED,
}

POLICY_COLORS = [RED, "#f59e0b", PURPLE]


def _hhmm(minutes: float) -> str:
    return minutes_to_hhmm(float(minutes))


def _style(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.22, linewidth=0.6)


# ---------------------------------------------------------------------------
# 1. Problem / scenario map
# ---------------------------------------------------------------------------


def plot_scenario_map(
    stations_df: pd.DataFrame,
    orders_df: pd.DataFrame,
    config: SimConfig,
):
    """Surakarta depot, order clusters and SPKLU stations (``gambar01``)."""
    fig, ax = plt.subplots(figsize=(9.2, 6.8))

    # Faint pickup -> drop-off connectors reveal the demand geometry.
    for row in orders_df.itertuples(index=False):
        ax.plot(
            [row.p_lon, row.d_lon],
            [row.p_lat, row.d_lat],
            color=SLATE,
            lw=0.55,
            alpha=0.35,
            zorder=1,
        )

    ax.scatter(
        orders_df["p_lon"],
        orders_df["p_lat"],
        s=34,
        c=BLUE,
        edgecolors="white",
        linewidths=0.5,
        label=f"Pickup ({len(orders_df)})",
        zorder=3,
    )
    ax.scatter(
        orders_df["d_lon"],
        orders_df["d_lat"],
        s=38,
        c=GREEN,
        marker="v",
        edgecolors="white",
        linewidths=0.5,
        label=f"Drop-off ({len(orders_df)})",
        zorder=3,
    )
    ax.scatter(
        stations_df["lon"],
        stations_df["lat"],
        s=150,
        c=ORANGE,
        marker="s",
        edgecolors=DARK,
        linewidths=0.8,
        label=f"SPKLU ({len(stations_df)})",
        zorder=4,
    )
    for row in stations_df.itertuples(index=False):
        short = str(row.name).replace("SPKLU ", "")
        ax.annotate(
            short,
            (row.lon, row.lat),
            xytext=(6, -10),
            textcoords="offset points",
            fontsize=7.5,
            color="#7c2d12",
        )
    ax.scatter(
        [config.depot_lon],
        [config.depot_lat],
        s=260,
        c=DARK,
        marker="*",
        edgecolors="white",
        linewidths=0.7,
        label="Depot (start / end)",
        zorder=5,
    )
    ax.annotate(
        "Depot",
        (config.depot_lon, config.depot_lat),
        xytext=(8, 8),
        textcoords="offset points",
        fontsize=8.5,
        fontweight="bold",
        color=DARK,
    )

    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title(
        "Surakarta ride-sharing scenario: one EV motorcycle, demand clusters, and SPKLU chargers",
        fontsize=11,
    )
    ax.legend(loc="lower right", fontsize=8, frameon=True, framealpha=0.9)
    ax.set_aspect(1.0 / np.cos(np.radians(-7.56)))
    _style(ax)
    return fig


# ---------------------------------------------------------------------------
# 2. Chromosome anatomy and decoding
# ---------------------------------------------------------------------------


def plot_chromosome_anatomy(x: np.ndarray, n_orders: int, max_cells: int = 18):
    """Schematic of the ``N + 3`` random-key chromosome (``gambar02``)."""
    x = np.asarray(x, dtype=float).ravel()
    fig, ax = plt.subplots(figsize=(13.0, 4.3))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    n_show = min(n_orders, max_cells)
    # Order priority strip ------------------------------------------------
    x0, width = 0.03, 0.94
    cell_w = width / (n_show + 0.8)
    y0, h = 0.55, 0.24
    ax.text(
        x0,
        y0 + h + 0.10,
        "Gen 0 … N-1 — kunci prioritas order (order priority keys)",
        fontsize=10.5,
        fontweight="bold",
        color=DARK,
    )
    cmap = plt.get_cmap("viridis")
    for k in range(n_show):
        value = float(np.clip(x[k], 0.0, 1.0)) if k < len(x) else 0.0
        ax.add_patch(
            Rectangle(
                (x0 + k * cell_w, y0),
                cell_w * 0.94,
                h,
                facecolor=cmap(value),
                edgecolor="white",
                linewidth=0.8,
            )
        )
        ax.text(
            x0 + k * cell_w + cell_w * 0.47,
            y0 + h / 2,
            f"{value:.2f}",
            ha="center",
            va="center",
            fontsize=7.5,
            color="white",
            fontweight="bold",
        )
    if n_show < n_orders:
        ax.text(
            x0 + n_show * cell_w + cell_w * 0.1,
            y0 + h / 2,
            "…",
            fontsize=16,
            va="center",
            color=DARK,
        )
        ax.text(
            x0 + n_show * cell_w + cell_w * 0.35,
            y0 + h / 2,
            f"N = {n_orders}",
            fontsize=9,
            va="center",
            color=SLATE,
        )

    # Policy genes ---------------------------------------------------------
    labels = ["accept_cutoff", "θ_low", "θ_target"]
    ranges = ["[0.20, 0.85]", "[0.15, 0.45]", "[0.60, 1.00]"]
    descriptions = [
        "terima order bila\nprioritas ≥ cutoff",
        "mulai cari SPKLU\nsaat SoC ≤ θ_low",
        "target SoC setelah\nmengisi daya",
    ]
    box_w, gap = 0.24, 0.06
    y1, h1 = 0.10, 0.25
    for k in range(3):
        bx = x0 + k * (box_w + gap)
        index = n_orders + k
        value = float(x[index]) if index < len(x) else 0.0
        ax.add_patch(
            Rectangle(
                (bx, y1),
                box_w,
                h1,
                facecolor=POLICY_COLORS[k],
                alpha=0.16,
                edgecolor=POLICY_COLORS[k],
                linewidth=1.6,
                joinstyle="round",
            )
        )
        ax.text(
            bx + box_w / 2,
            y1 + h1 - 0.055,
            labels[k],
            ha="center",
            fontsize=10,
            fontweight="bold",
            color=POLICY_COLORS[k],
        )
        ax.text(
            bx + box_w / 2,
            y1 + h1 / 2 - 0.01,
            f"nilai = {value:.3f}\n{descriptions[k]}",
            ha="center",
            va="center",
            fontsize=8,
            color=DARK,
        )
        ax.text(
            bx + box_w / 2,
            y1 - 0.055,
            f"gen {index} · {ranges[k]}",
            ha="center",
            fontsize=8,
            color=SLATE,
        )

    ax.text(
        0.5,
        0.98,
        f"Anatomi kromosom Random-Key: panjang N + 3 = {n_orders} + 3 = {n_orders + 3} gen",
        ha="center",
        fontsize=12,
        fontweight="bold",
        color=DARK,
    )
    return fig


def plot_decoded_timeline(
    result: SimulationResult,
    config: SimConfig,
    theta_low: float | None = None,
    theta_target: float | None = None,
):
    """Chronological Gantt schedule + SoC trajectory for one chromosome."""
    events = sorted(result.events, key=lambda e: e.step_idx)
    fig, (ax_top, ax_bottom) = plt.subplots(
        2,
        1,
        figsize=(13.0, 6.2),
        sharex=True,
        gridspec_kw={"height_ratios": [1.05, 1.0]},
    )

    types = ["START", "DEADHEAD", "WAIT", "PICKUP", "DROPOFF", "CHARGE", "END"]
    y_of = {t: i for i, t in enumerate(types)}
    for e in events:
        if e.event_type in ("START", "END"):
            ax_top.axvline(e.start_min, color=EVENT_COLORS_MAT[e.event_type], lw=1.4, ls="--")
            continue
        y = y_of[e.event_type]
        duration = max(e.end_min - e.start_min, 0.8)
        ax_top.barh(
            y,
            duration,
            left=e.start_min,
            height=0.62,
            color=EVENT_COLORS_MAT[e.event_type],
            alpha=0.9,
            edgecolor="white",
            linewidth=0.5,
        )
        if e.event_type in ("PICKUP", "DROPOFF", "CHARGE"):
            ax_top.text(
                e.start_min + duration / 2,
                y,
                e.label.split("Order #")[-1] if "Order #" in e.label else e.label[:12],
                ha="center",
                va="center",
                fontsize=6.5,
                color="white",
                fontweight="bold",
            )
    ax_top.set_yticks(range(len(types)))
    ax_top.set_yticklabels(types, fontsize=8)
    ax_top.set_title(
        "Chronological driver schedule produced by decoding one chromosome",
        fontsize=11,
    )
    ax_top.grid(axis="x", alpha=0.2)

    # SoC staircase --------------------------------------------------------
    xs = [config.shift_start_min]
    ys = [config.initial_soc * 100.0]
    for e in events:
        if e.event_type in ("START", "END"):
            continue
        xs.extend([e.start_min, e.end_min])
        ys.extend([e.soc_before * 100.0, e.soc_after * 100.0])
    xs.append(config.shift_end_min)
    ys.append(ys[-1])
    ax_bottom.plot(xs, ys, color=TEAL, lw=2.2, label="SoC (%)")
    charge_events = [e for e in events if e.event_type == "CHARGE"]
    if charge_events:
        ax_bottom.scatter(
            [e.end_min for e in charge_events],
            [e.soc_after * 100.0 for e in charge_events],
            marker="D",
            s=55,
            color=ORANGE,
            edgecolors="white",
            zorder=4,
            label="Charge selesai",
        )
    ax_bottom.axhline(
        config.safety_buffer_soc * 100.0,
        color=RED,
        ls="--",
        lw=1.3,
        label=f"Safety buffer {config.safety_buffer_soc * 100:.0f}%",
    )
    if theta_low is not None:
        ax_bottom.axhline(
            theta_low * 100.0,
            color=ORANGE,
            ls=":",
            lw=1.3,
            label=f"θ_low {theta_low * 100:.0f}%",
        )
    if theta_target is not None:
        ax_bottom.axhline(
            theta_target * 100.0,
            color=PURPLE,
            ls=":",
            lw=1.3,
            label=f"θ_target {theta_target * 100:.0f}%",
        )
    ax_bottom.set_ylim(0, 103)
    ax_bottom.set_ylabel("State of charge (%)")
    ax_bottom.set_xlabel("Waktu (HH:MM)")
    ax_bottom.set_xlim(config.shift_start_min, config.shift_end_min)
    ticks = np.arange(360, 1321, 120)
    ax_bottom.set_xticks(ticks)
    ax_bottom.set_xticklabels([_hhmm(t) for t in ticks], fontsize=8)
    ax_bottom.legend(loc="lower left", fontsize=8, ncol=2, frameon=True)
    ax_bottom.set_title(
        f"Served {result.served_orders} orders · {result.charge_stops} charging stop(s) · "
        f"{result.obj1_battery_kwh:.3f} kWh · net {result.net_income_idr:,.0f} IDR",
        fontsize=9.5,
        color=SLATE,
    )
    _style(ax_bottom)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 3. Initial population
# ---------------------------------------------------------------------------


def plot_initial_population(
    X: np.ndarray,
    F: np.ndarray,
    n_orders: int,
    max_rows: int = 100,
):
    """Gene-matrix heatmap and objective scatter of ``P_0`` (``gambar04``)."""
    X = np.asarray(X, dtype=float)
    F = np.asarray(F, dtype=float)
    order = np.argsort(F[:, 1], kind="stable")  # highest net income first
    Xs = X[order][:max_rows]
    Fs = F[order][:max_rows]

    fig, (ax_map, ax_scatter) = plt.subplots(
        1, 2, figsize=(13.0, 5.2), gridspec_kw={"width_ratios": [1.25, 1.0]}
    )

    im = ax_map.imshow(Xs, aspect="auto", cmap="viridis", vmin=0, vmax=1)
    ax_map.set_xlabel("Gen kromosom")
    ax_map.set_ylabel("Individu (diurutkan menurut pendapatan)")
    ax_map.set_title(f"(a) Matriks gen populasi awal P₀ — {len(Xs)} × {X.shape[1]}", fontsize=10)
    tick_idx = list(range(min(n_orders, 6))) + list(range(n_orders, X.shape[1]))
    tick_labels = [f"O{i}" for i in range(min(n_orders, 6))]
    if n_orders > 6:
        tick_idx.insert(min(n_orders, 6), min(n_orders, 6) - 1)
        tick_labels.append("…")
    tick_labels += ["cutoff", "θ_low", "θ_target"]
    ax_map.set_xticks(tick_idx[: len(tick_labels)])
    ax_map.set_xticklabels(tick_labels, rotation=0, fontsize=7)
    cbar = fig.colorbar(im, ax=ax_map, fraction=0.035, pad=0.02)
    cbar.set_label("Nilai gen", fontsize=8)
    cbar.ax.tick_params(labelsize=7)

    valid = ~penalty_mask(F)
    ax_scatter.scatter(
        F[valid, 0],
        -F[valid, 1],
        s=30,
        c=SLATE,
        alpha=0.7,
        edgecolors="white",
        linewidths=0.4,
        label="Individu P₀",
    )
    if (~valid).any():
        ax_scatter.scatter(
            [np.nan],
            [np.nan],
            s=30,
            c=RED,
            marker="x",
            label=f"Penalty / 0 order ({int((~valid).sum())})",
        )
    if valid.any():
        best = int(np.argmax(-F[valid, 1]))
        ax_scatter.scatter(
            F[valid][best, 0],
            -F[valid][best, 1],
            s=110,
            marker="*",
            c=ORANGE,
            edgecolors=DARK,
            zorder=5,
            label="Pendapatan terbaik P₀",
        )
    ax_scatter.set_xlabel("Energi baterai (kWh) — diminimalkan")
    ax_scatter.set_ylabel("Pendapatan bersih (IDR) — dimaksimalkan")
    ax_scatter.set_title("(b) Sebaran P₀ di ruang objektif", fontsize=10)
    ax_scatter.legend(fontsize=8, frameon=True)
    ax_scatter.ticklabel_format(style="plain", axis="y")
    _style(ax_scatter)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 4. Reproduction microscope
# ---------------------------------------------------------------------------


def plot_reproduction_trace(trace: ReproductionTrace):
    """Parents -> SBX children -> PM children, gene by gene (``gambar05``)."""
    fig = plt.figure(figsize=(14.0, 8.0))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 0.85], hspace=0.38, wspace=0.24)
    ax_gene = fig.add_subplot(gs[0, :])
    ax_delta = fig.add_subplot(gs[1, 0])
    ax_obj = fig.add_subplot(gs[1, 1])

    n = len(trace.parent1_X)
    genes = np.arange(n)
    ax_gene.plot(
        genes,
        trace.parent1_X,
        "o-",
        color=BLUE,
        ms=3.5,
        lw=1.1,
        alpha=0.85,
        label="Parent 1",
    )
    ax_gene.plot(
        genes,
        trace.parent2_X,
        "s-",
        color=SLATE,
        ms=3.2,
        lw=1.1,
        alpha=0.85,
        label="Parent 2",
    )
    ax_gene.plot(
        genes,
        trace.child1_crossover_X,
        "^--",
        color=ORANGE,
        ms=3.6,
        lw=1.0,
        alpha=0.9,
        label="Child 1 setelah SBX",
    )
    ax_gene.plot(
        genes,
        trace.child1_mutated_X,
        "D-",
        color=RED,
        ms=3.2,
        lw=1.5,
        label="Child 1 setelah PM",
    )
    changed = np.flatnonzero(trace.pm_changed_mask)
    if len(changed):
        ax_gene.scatter(
            changed,
            trace.child1_mutated_X[changed],
            s=85,
            facecolors="none",
            edgecolors=RED,
            linewidths=1.6,
            zorder=5,
            label=f"Gen termutasi ({len(changed)})",
        )
    ax_gene.axvline(n - 3.5, color=DARK, ls=":", lw=1.3)
    ax_gene.text(
        n - 3.2,
        1.02,
        "gen kebijakan →",
        fontsize=8,
        color=DARK,
        va="bottom",
    )
    ax_gene.set_ylim(-0.04, 1.06)
    ax_gene.set_xlabel("Indeks gen")
    ax_gene.set_ylabel("Nilai gen")
    ax_gene.set_title(
        "(a) Mikroskop reproduksi: Parent 1 & 2 → SBX → Polynomial Mutation",
        fontsize=10.5,
    )
    ax_gene.legend(fontsize=8, ncol=3, loc="upper center", frameon=True)
    _style(ax_gene)

    delta = trace.child1_mutated_X - trace.child1_crossover_X
    colors = [RED if abs(v) > 0 else SLATE for v in delta]
    ax_delta.bar(genes, delta, color=colors, width=0.75)
    ax_delta.axhline(0, color=DARK, lw=0.9)
    ax_delta.set_xlabel("Indeks gen")
    ax_delta.set_ylabel("Δx setelah PM")
    ax_delta.set_title(
        f"(b) Mutasi polinomial: {int(trace.pm_changed_mask.sum())} gen berubah",
        fontsize=9.5,
    )
    _style(ax_delta)

    for point, label, color, marker in (
        (trace.parent1_F, "P1", BLUE, "o"),
        (trace.parent2_F, "P2", SLATE, "s"),
        (trace.child1_F, "C1", RED, "D"),
        (trace.child2_F, "C2", ORANGE, "^"),
    ):
        if np.all(np.isfinite(point)):
            ax_obj.scatter(
                point[0],
                -point[1],
                s=110,
                marker=marker,
                c=color,
                edgecolors="white",
                zorder=4,
                label=label,
            )
    if np.all(np.isfinite(trace.parent1_F)) and np.all(np.isfinite(trace.child1_F)):
        ax_obj.annotate(
            "",
            xy=(trace.child1_F[0], -trace.child1_F[1]),
            xytext=(trace.parent1_F[0], -trace.parent1_F[1]),
            arrowprops=dict(arrowstyle="->", color=RED, lw=1.2, alpha=0.7),
        )
    ax_obj.set_xlabel("Energi (kWh)")
    ax_obj.set_ylabel("Pendapatan bersih (IDR)")
    ax_obj.set_title("(c) Pergerakan di ruang objektif", fontsize=9.5)
    ax_obj.ticklabel_format(style="plain", axis="y")
    ax_obj.legend(fontsize=8)
    _style(ax_obj)

    fig.suptitle(
        f"Reproduksi generasi {trace.gen}: turnamen biner → SBX (ηc) → PM (ηm)",
        fontsize=12,
        y=0.98,
    )
    return fig


# ---------------------------------------------------------------------------
# 5. Environmental selection
# ---------------------------------------------------------------------------


def _draw_dominance_inset(ax) -> None:
    inset = ax.inset_axes([0.02, 0.60, 0.44, 0.37])
    A = (0.22, 0.35)
    B = (0.55, 0.62)
    C = (0.78, 0.20)
    inset.scatter(*A, s=70, c=GREEN, zorder=4)
    inset.scatter(*B, s=70, c=SLATE, alpha=0.7, zorder=4)
    inset.scatter(*C, s=70, c=ORANGE, zorder=4)
    inset.annotate("A", A, xytext=(5, 5), textcoords="offset points", fontsize=8)
    inset.annotate("B", B, xytext=(5, 5), textcoords="offset points", fontsize=8)
    inset.annotate("C", C, xytext=(5, 5), textcoords="offset points", fontsize=8)
    inset.annotate(
        "",
        xy=B,
        xytext=A,
        arrowprops=dict(arrowstyle="->", color=GREEN, lw=1.2),
    )
    inset.text(
        0.5,
        0.93,
        "A ≺ B (A mendominasi B)\nA dan C saling non-dominated",
        transform=inset.transAxes,
        ha="center",
        va="top",
        fontsize=7,
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=GRID_MAT),
    )
    inset.set_xlim(0, 1)
    inset.set_ylim(0, 1)
    inset.set_xlabel("f₁ →", fontsize=7)
    inset.set_ylabel("f₂ →", fontsize=7)
    inset.tick_params(labelsize=6)
    inset.set_title("Konsep dominasi", fontsize=7.5)


def _draw_crowding_concept(ax, front: np.ndarray) -> None:
    if len(front) < 3:
        return
    order = np.argsort(front[:, 0])
    pts = front[order]
    mid = len(pts) // 2
    left, center, right = pts[mid - 1], pts[mid], pts[mid + 1]
    ax.add_patch(
        Rectangle(
            (min(left[0], right[0]), min(left[1], right[1])),
            abs(right[0] - left[0]),
            abs(right[1] - left[1]),
            facecolor=ORANGE,
            alpha=0.12,
            edgecolor=ORANGE,
            linewidth=1.2,
            linestyle="--",
            zorder=1,
        )
    )
    for p in (left, right):
        ax.plot([center[0], p[0]], [center[1], p[1]], color=ORANGE, lw=1.0, zorder=2)
    ax.scatter(
        [left[0], center[0], right[0]],
        [left[1], center[1], right[1]],
        s=[50, 90, 50],
        c=[SLATE, ORANGE, SLATE],
        edgecolors="white",
        zorder=5,
    )
    ax.annotate(
        "crowding = keliling kotak\n( jarak ke tetangga kiri + kanan )",
        xy=(center[0], center[1]),
        xytext=(0.42, 0.12),
        textcoords="axes fraction",
        fontsize=8,
        color="#9a3412",
        arrowprops=dict(arrowstyle="->", color=ORANGE, lw=1.0),
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=ORANGE, alpha=0.9),
    )


def plot_environmental_selection(snapshot: EnvironmentalSelectionSnapshot):
    """Concept, real ``R_t`` fronts and survival cut (``gambar06``)."""
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.3))
    ax_concept, ax_pool, ax_survive = axes

    # (a) concept ----------------------------------------------------------
    F = snapshot.R_F.copy()
    x = F[:, 0]
    y = -F[:, 1]
    finite = np.isfinite(x) & np.isfinite(y)
    first = snapshot.R_ranks == 0
    if finite.any():
        ax_concept.scatter(
            x[first & finite],
            y[first & finite],
            s=38,
            c=GREEN,
            edgecolors="white",
            zorder=3,
            label="F₁",
        )
        ax_concept.scatter(
            x[(~first) & finite],
            y[(~first) & finite],
            s=22,
            c=SLATE,
            alpha=0.35,
            zorder=2,
            label="F₂+",
        )
        front_points = np.column_stack([x[first & finite], y[first & finite]])
        _draw_crowding_concept(ax_concept, front_points)
    _draw_dominance_inset(ax_concept)
    ax_concept.set_xlabel("f₁ = energi (kWh)")
    ax_concept.set_ylabel("f₂ = −pendapatan (IDR)")
    ax_concept.set_title("(a) Konsep: dominasi & crowding distance", fontsize=10)
    ax_concept.legend(fontsize=7.5, loc="lower right")
    _style(ax_concept)

    # (b) real pool --------------------------------------------------------
    for rank in np.unique(snapshot.R_ranks):
        mask = (snapshot.R_ranks == rank) & finite
        if not mask.any():
            continue
        color = FRONT_COLORS[int(rank) % len(FRONT_COLORS)]
        ax_pool.scatter(
            x[mask],
            y[mask],
            s=44 if rank == 0 else 28,
            c=color,
            alpha=0.9 if rank == 0 else 0.6,
            edgecolors="white",
            linewidths=0.4,
            label=f"F{int(rank) + 1} (n={int(mask.sum())})",
        )
    parent = snapshot.R_origin == "Parent (P_t)"
    handles = [
        Line2D([0], [0], marker="o", color="none", markeredgecolor=SLATE,
               markerfacecolor="none", markersize=7, label="Parent (P_t)"),
        Line2D([0], [0], marker="x", color=SLATE, linestyle="none",
               markersize=7, label="Offspring (Q_t)"),
    ]
    ax_pool.legend(handles=handles, fontsize=7.2, loc="upper right", frameon=True)
    ax_pool.set_xlabel("Energi baterai (kWh)")
    ax_pool.set_ylabel("Pendapatan bersih (IDR)")
    ax_pool.set_title(
        f"(b) Pool Rₜ = Pₜ ∪ Qₜ — {len(F)} individu", fontsize=10
    )
    ax_pool.legend(fontsize=7.2, loc="lower right", ncol=1)
    ax_pool.ticklabel_format(style="plain", axis="y")
    _style(ax_pool)

    # (c) survival ---------------------------------------------------------
    survived = snapshot.survived_mask & finite
    eliminated = (~snapshot.survived_mask) & finite
    ax_survive.scatter(
        x[eliminated],
        y[eliminated],
        s=20,
        c="#cbd5e1",
        marker="x",
        alpha=0.75,
        label=f"Tereliminasi ({int(eliminated.sum())})",
    )
    ax_survive.scatter(
        x[survived],
        y[survived],
        s=36,
        c=GREEN,
        edgecolors="white",
        linewidths=0.4,
        alpha=0.9,
        label=f"Lolos ke Pₜ₊₁ ({int(survived.sum())})",
    )
    boundary = snapshot.R_ranks == snapshot.boundary_front_rank
    ax_survive.scatter(
        x[boundary & finite],
        y[boundary & finite],
        s=120,
        facecolors="none",
        edgecolors=ORANGE,
        linewidths=1.5,
        label=f"Front batas F{snapshot.boundary_front_rank + 1}",
    )
    ax_survive.set_xlabel("Energi baterai (kWh)")
    ax_survive.set_ylabel("Pendapatan bersih (IDR)")
    ax_survive.set_title(
        "(c) Pemotongan pada front batas via crowding distance", fontsize=10
    )
    ax_survive.legend(fontsize=7.2, loc="lower right")
    ax_survive.ticklabel_format(style="plain", axis="y")
    _style(ax_survive)

    fig.suptitle(
        f"Seleksi lingkungan generasi {snapshot.gen}: Rₜ → Pₜ₊₁ "
        f"(HV = {snapshot.hypervolume:,.0f})",
        fontsize=12,
        y=1.01,
    )
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 6. Convergence
# ---------------------------------------------------------------------------


def plot_generation_snapshots(
    history: Sequence[GenerationSnapshot],
    generations: Sequence[int] = (1, 15, 50, 150),
):
    """The same population cloud at four checkpoints (``gambar07``)."""
    by_gen = {snap.gen: snap for snap in history}
    selected = [by_gen[g] for g in generations if g in by_gen]
    if not selected:
        selected = list(history[-1:])
    n_panels = len(selected)
    n_cols = 2 if n_panels > 1 else 1
    n_rows = int(np.ceil(n_panels / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(12.5, 4.2 * n_rows), squeeze=False)
    axes = axes.ravel()

    valid_all = [
        np.column_stack([s.F[:, 0], -s.F[:, 1]])[~penalty_mask(s.F)] for s in selected
    ]
    valid_all = [v for v in valid_all if len(v)]
    if valid_all:
        all_pts = np.vstack(valid_all)
        x_lo, x_hi = np.min(all_pts[:, 0]), np.max(all_pts[:, 0])
        y_lo, y_hi = np.min(all_pts[:, 1]), np.max(all_pts[:, 1])
        x_pad = max(0.25, (x_hi - x_lo) * 0.08)
        y_pad = max(1000.0, (y_hi - y_lo) * 0.08)
        xlim = (max(0.0, x_lo - x_pad), x_hi + x_pad)
        ylim = (y_lo - y_pad, y_hi + y_pad)
    else:
        xlim = ylim = None

    for ax, snap in zip(axes, selected):
        F = snap.F
        valid = ~penalty_mask(F)
        energy = F[valid, 0]
        net = -F[valid, 1]
        ranks = snap.ranks[valid]
        for rank in (0, 1, 2):
            mask = ranks == rank if rank < 2 else ranks >= 2
            label = "F₁" if rank == 0 else ("F₂" if rank == 1 else "F₃+")
            ax.scatter(
                energy[mask],
                net[mask],
                s=28 if rank == 0 else 18,
                c=FRONT_COLORS[rank],
                alpha=0.9 if rank == 0 else 0.5,
                edgecolors="white",
                linewidths=0.3,
                label=label,
            )
        if np.any(ranks == 0):
            order = np.argsort(energy[ranks == 0])
            ax.plot(
                energy[ranks == 0][order],
                net[ranks == 0][order],
                color=GREEN,
                lw=1.3,
                ls="--",
                alpha=0.8,
            )
            ax.text(
                0.03,
                0.95,
                f"|F₁| = {int(np.sum(ranks == 0))}",
                transform=ax.transAxes,
                fontsize=8.5,
                va="top",
                color=GREEN,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.8),
            )
        ax.set_title(f"Generasi {snap.gen}", fontsize=10)
        ax.set_xlabel("Energi (kWh)")
        ax.set_ylabel("Pendapatan bersih (IDR)")
        ax.ticklabel_format(style="plain", axis="y")
        if xlim:
            ax.set_xlim(xlim)
            ax.set_ylim(ylim)
        ax.legend(fontsize=7)
        _style(ax)
    for ax in axes[len(selected):]:
        ax.axis("off")
    fig.suptitle(
        "Perjalanan populasi NSGA-II: dari sebaran acak menuju front Pareto yang rapat",
        fontsize=12,
        y=1.0,
    )
    fig.tight_layout()
    return fig


def plot_convergence(history: Sequence[GenerationSnapshot]):
    """Hypervolume growth and first-front cardinality (``gambar08``)."""
    gens = [s.gen for s in history]
    hv = [s.hypervolume for s in history]
    size = [int(np.sum(s.ranks == 0)) for s in history]

    fig, (ax_hv, ax_size) = plt.subplots(1, 2, figsize=(12.5, 4.2))
    ax_hv.plot(gens, hv, color=BLUE, lw=2.2, marker="o", ms=2.5)
    ax_hv.fill_between(gens, hv, min(hv) if hv else 0, color=BLUE, alpha=0.10)
    ax_hv.set_xlabel("Generasi")
    ax_hv.set_ylabel("Hypervolume (front pertama)")
    ax_hv.set_title("(a) Pertumbuhan hypervolume", fontsize=10)
    ax_hv.ticklabel_format(style="sci", axis="y", scilimits=(0, 0))
    _style(ax_hv)

    ax_size.plot(gens, size, color=ORANGE, lw=2.2, marker="s", ms=2.5)
    ax_size.set_xlabel("Generasi")
    ax_size.set_ylabel("Jumlah individu di F₁")
    ax_size.set_title("(b) Kardinalitas front Pareto |F₁|", fontsize=10)
    _style(ax_size)
    fig.suptitle("Konvergensi NSGA-II", fontsize=12)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 7. Pareto analysis
# ---------------------------------------------------------------------------


def plot_pareto_policy(
    pareto_X: np.ndarray,
    pareto_F: np.ndarray,
    knee_idx: int | None = None,
):
    """Final front + knee point and policy-gene shift (``gambar09``)."""
    X = np.asarray(pareto_X, dtype=float)
    F = np.asarray(pareto_F, dtype=float)
    energy = F[:, 0]
    net = -F[:, 1]
    if knee_idx is None:
        knee_idx = select_knee_point(F)
    idx_energy = int(np.argmin(energy))
    idx_income = int(np.argmax(net))

    fig, (ax_front, ax_policy) = plt.subplots(
        1, 2, figsize=(13.5, 5.2), gridspec_kw={"width_ratios": [1.15, 1.0]}
    )
    order = np.argsort(energy)
    ax_front.plot(energy[order], net[order], color=SLATE, lw=1.4, alpha=0.7)
    sc = ax_front.scatter(
        energy,
        net,
        c=net,
        cmap="viridis",
        s=42,
        edgecolors="white",
        linewidths=0.4,
        zorder=3,
    )
    highlights = [
        (idx_energy, "Hemat energi", ORANGE, "o"),
        (knee_idx, "Knee (seimbang)", GREEN, "*"),
        (idx_income, "Pendapatan maksimum", BLUE, "D"),
    ]
    for idx, label, color, marker in highlights:
        ax_front.scatter(
            energy[idx],
            net[idx],
            s=190,
            marker=marker,
            c=color,
            edgecolors=DARK,
            linewidths=0.8,
            zorder=6,
        )
        ax_front.annotate(
            f"{label}\n{net[idx]:,.0f} IDR · {energy[idx]:.3f} kWh",
            (energy[idx], net[idx]),
            xytext=(-10, 14),
            textcoords="offset points",
            fontsize=7.8,
            ha="right",
            color=color,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.85),
        )
    if energy[idx_income] > energy[idx_energy]:
        slope = (net[idx_income] - net[idx_energy]) / (
            energy[idx_income] - energy[idx_energy]
        )
        ax_front.text(
            0.03,
            0.05,
            f"Trade-off rata-rata:\nΔ = {slope:,.0f} IDR per kWh tambahan",
            transform=ax_front.transAxes,
            fontsize=8,
            bbox=dict(boxstyle="round,pad=0.3", fc="#fff7ed", ec=ORANGE, alpha=0.95),
        )
    ax_front.set_xlabel("Energi baterai (kWh) — diminimalkan")
    ax_front.set_ylabel("Pendapatan bersih (IDR) — dimaksimalkan")
    ax_front.set_title("(a) Front Pareto final dan tiga strategi", fontsize=10)
    ax_front.ticklabel_format(style="plain", axis="y")
    fig.colorbar(sc, ax=ax_front, fraction=0.035, pad=0.02, label="Pendapatan (IDR)")
    _style(ax_front)

    # Parallel coordinates for the three policy genes ----------------------
    n = X.shape[1] - 3
    raw = np.column_stack([X[:, n], X[:, n + 1], X[:, n + 2]])
    bounds = np.array([[0.20, 0.85], [0.15, 0.45], [0.60, 1.00]])
    norm = (raw - bounds[:, 0]) / (bounds[:, 1] - bounds[:, 0])
    norm = np.clip(norm, 0, 1)
    axes_x = [0, 1, 2, 3]
    income_norm = (net - net.min()) / max(np.ptp(net), 1e-9)
    cmap = plt.get_cmap("viridis")
    for i in range(len(X)):
        values = [norm[i, 0], norm[i, 1], norm[i, 2], income_norm[i]]
        ax_policy.plot(
            axes_x,
            values,
            color=cmap(income_norm[i]),
            alpha=0.45,
            lw=0.9,
        )
    for idx, color, marker in (
        (idx_energy, ORANGE, "o"),
        (knee_idx, GREEN, "*"),
        (idx_income, BLUE, "D"),
    ):
        values = [
            norm[idx, 0],
            norm[idx, 1],
            norm[idx, 2],
            income_norm[idx],
        ]
        ax_policy.plot(axes_x, values, color=color, lw=2.4, marker=marker, ms=8, zorder=5)
    for k, (label, lo, hi) in enumerate(
        zip(["accept_cutoff", "θ_low", "θ_target"], bounds[:, 0], bounds[:, 1])
    ):
        ax_policy.axvline(k, color=DARK, lw=0.8, alpha=0.5)
        ax_policy.text(
            k,
            1.04,
            label,
            ha="center",
            fontsize=8.5,
            fontweight="bold",
            color=DARK,
        )
        for frac, val in ((0.0, lo), (1.0, hi)):
            ax_policy.text(k - 0.04, frac, f"{val:.2f}", ha="right", va="center", fontsize=7)
    ax_policy.axvline(3, color=DARK, lw=0.8, alpha=0.5)
    ax_policy.text(3, 1.04, "Pendapatan", ha="center", fontsize=8.5, fontweight="bold")
    ax_policy.set_xlim(-0.25, 3.25)
    ax_policy.set_ylim(-0.03, 1.08)
    ax_policy.set_xticks([])
    ax_policy.set_yticks([])
    for spine in ax_policy.spines.values():
        spine.set_visible(False)
    ax_policy.set_title(
        "(b) Pergeseran gen kebijakan dari konservatif → agresif", fontsize=10
    )
    handles = [
        Line2D([0], [0], color=ORANGE, lw=2.2, label="Hemat energi"),
        Line2D([0], [0], color=GREEN, lw=2.2, label="Knee"),
        Line2D([0], [0], color=BLUE, lw=2.2, label="Pendapatan maksimum"),
    ]
    ax_policy.legend(handles=handles, fontsize=8, loc="lower center", ncol=3, frameon=False)

    fig.suptitle("Analisis trade-off Pareto dan implikasi kebijakan pengemudi", fontsize=12)
    fig.tight_layout()
    return fig


def _step_series(result: SimulationResult, config: SimConfig):
    """Return (times, soc%, cumulative_income) step series for one shift."""
    events = sorted(result.events, key=lambda e: e.step_idx)
    times = [config.shift_start_min]
    soc = [config.initial_soc * 100.0]
    income = [0.0]
    for e in events:
        if e.event_type in ("START", "END"):
            continue
        times.extend([e.start_min, e.end_min])
        soc.extend([e.soc_before * 100.0, e.soc_after * 100.0])
        income.extend([income[-1], e.cumulative_net_income_idr])
    return np.asarray(times), np.asarray(soc), np.asarray(income)


def plot_strategy_profiles(
    results: Mapping[str, SimulationResult],
    config: SimConfig,
):
    """SoC and cumulative income of the three archetypes (``gambar10``)."""
    fig, (ax_soc, ax_income) = plt.subplots(1, 2, figsize=(13.5, 4.8))
    colors = [ORANGE, GREEN, BLUE]
    for (label, result), color in zip(results.items(), colors):
        times, soc, income = _step_series(result, config)
        ax_soc.plot(times, soc, color=color, lw=2.0, label=label)
        ax_income.plot(times, income, color=color, lw=2.2, label=label)
        ax_income.scatter(
            [config.shift_end_min],
            [income[-1]],
            color=color,
            s=45,
            zorder=5,
            edgecolors="white",
        )

    ax_soc.axhline(
        config.safety_buffer_soc * 100.0,
        color=RED,
        ls="--",
        lw=1.2,
        label="Safety buffer 10%",
    )
    ax_soc.set_xlim(config.shift_start_min, config.shift_end_min)
    ax_soc.set_ylim(0, 103)
    ax_soc.set_xlabel("Waktu")
    ax_soc.set_ylabel("State of charge (%)")
    ax_soc.set_title("(a) Profil SoC sepanjang shift 16 jam", fontsize=10)
    ticks = np.arange(360, 1321, 120)
    for ax in (ax_soc, ax_income):
        ax.set_xticks(ticks)
        ax.set_xticklabels([_hhmm(t) for t in ticks], fontsize=8)
        _style(ax)
    ax_soc.legend(fontsize=8, loc="lower left")

    ax_income.set_xlim(config.shift_start_min, config.shift_end_min)
    ax_income.set_xlabel("Waktu")
    ax_income.set_ylabel("Pendapatan bersih kumulatif (IDR)")
    ax_income.set_title("(b) Akumulasi pendapatan bersih", fontsize=10)
    ax_income.ticklabel_format(style="plain", axis="y")
    ax_income.legend(fontsize=8, loc="upper left")
    fig.suptitle("Tiga strategi pengemudi: SoC dan pendapatan", fontsize=12)
    fig.tight_layout()
    return fig


def plot_sensitivity(summary: pd.DataFrame):
    """Battery-capacity sensitivity bars (appendix figure)."""
    fig, (ax_net, ax_kwh) = plt.subplots(1, 2, figsize=(11.5, 4.0))
    x = np.arange(len(summary))
    labels = [f"{cap:.1f} kWh" for cap in summary.index]
    ax_net.bar(x, summary["best_net_income"], color=BLUE, width=0.55)
    ax_net.set_xticks(x)
    ax_net.set_xticklabels(labels)
    ax_net.set_ylabel("Pendapatan bersih terbaik (IDR)")
    ax_net.set_title("(a) Pendapatan vs kapasitas baterai", fontsize=10)
    ax_net.ticklabel_format(style="plain", axis="y")
    for xi, value in zip(x, summary["best_net_income"]):
        ax_net.text(xi, value, f"{value:,.0f}", ha="center", va="bottom", fontsize=8)
    _style(ax_net)

    ax_kwh.bar(x, summary["min_energy"], color=ORANGE, width=0.55)
    ax_kwh.set_xticks(x)
    ax_kwh.set_xticklabels(labels)
    ax_kwh.set_ylabel("Energi minimum (kWh)")
    ax_kwh.set_title("(b) Energi minimum vs kapasitas baterai", fontsize=10)
    for xi, value in zip(x, summary["min_energy"]):
        ax_kwh.text(xi, value, f"{value:.3f}", ha="center", va="bottom", fontsize=8)
    _style(ax_kwh)
    fig.suptitle("Eksperimen sensitivitas kapasitas baterai", fontsize=12)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Plotly helpers (Streamlit explainer)
# ---------------------------------------------------------------------------


def plotly_gene_heatmap(
    X: np.ndarray,
    F: np.ndarray,
    n_orders: int,
    title: str = "Population gene heatmap",
) -> go.Figure:
    X = np.asarray(X, dtype=float)
    F = np.asarray(F, dtype=float)
    net = -F[:, 1]
    order = np.argsort(net, kind="stable")[::-1]
    Xs = X[order]
    col_names = [f"Order {i}" for i in range(n_orders)] + [
        "Cutoff",
        "θ_low",
        "θ_target",
    ]
    row_labels = [f"#{int(i)} · {v:,.0f} IDR" for i, v in zip(order, net[order])]
    fig = go.Figure(
        go.Heatmap(
            z=Xs,
            x=col_names,
            y=row_labels,
            colorscale="Viridis",
            zmin=0,
            zmax=1,
            colorbar=dict(title="Gene value"),
            hovertemplate="Individual %{y}<br>Gene %{x}<br>Value %{z:.3f}<extra></extra>",
        )
    )
    fig.update_layout(
        title=title,
        xaxis=dict(title="Chromosome genes", tickangle=-45),
        yaxis=dict(title="Individuals (sorted by net income)", autorange="reversed"),
        template="plotly_white",
        height=560,
        margin=dict(l=10, r=10, t=55, b=10),
    )
    return fig


def plotly_population_comparison(
    F_initial: np.ndarray,
    F_final: np.ndarray,
    rank_initial: np.ndarray | None = None,
) -> go.Figure:
    """P0 cloud versus the final population, side by side in one scatter."""
    fig = go.Figure()

    def _add(F, name, color, symbol, size):
        F = np.asarray(F, dtype=float)
        valid = ~penalty_mask(F)
        if not valid.any():
            return
        fig.add_trace(
            go.Scatter(
                x=F[valid, 0],
                y=-F[valid, 1],
                mode="markers",
                name=name,
                marker=dict(color=color, symbol=symbol, size=size, opacity=0.65, line=dict(width=0.4, color="white")),
                hovertemplate=f"{name}<br>Energy %{{x:.3f}} kWh<br>Net income %{{y:,.0f}} IDR<extra></extra>",
            )
        )

    _add(F_initial, "Initial population (P₀)", "#94a3b8", "circle", 6)
    _add(F_final, "Final population (P_T)", GREEN, "diamond", 8)
    fig.update_layout(
        title="P₀ scattered at random → final population organized on the Pareto front",
        xaxis=dict(title="Battery energy (kWh) — minimise", gridcolor=GRID),
        yaxis=dict(title="Net income (IDR) — maximise", gridcolor=GRID, tickformat=",.0f"),
        template="plotly_white",
        height=430,
        margin=dict(l=10, r=10, t=55, b=10),
        legend=dict(orientation="h", y=1.03, x=0),
    )
    return fig


def plotly_reproduction_trace(trace: ReproductionTrace) -> go.Figure:
    """Grouped gene bars for parent 1/2, crossover child and mutated child."""
    n = len(trace.parent1_X)
    labels = [f"Order {i}" for i in range(n - 3)] + [
        "cutoff",
        "θ_low",
        "θ_target",
    ]
    fig = go.Figure()
    series = [
        ("Parent 1", trace.parent1_X, "#2563eb", 0.55),
        ("Parent 2", trace.parent2_X, "#64748b", 0.55),
        ("Child 1 (after SBX)", trace.child1_crossover_X, "#f97316", 0.75),
        ("Child 1 (after PM)", trace.child1_mutated_X, "#ef4444", 1.0),
    ]
    for name, values, color, opacity in series:
        fig.add_trace(
            go.Bar(
                x=labels,
                y=values,
                name=name,
                marker=dict(color=color, opacity=opacity),
                hovertemplate=f"{name}<br>%{{x}} = %{{y:.3f}}<extra></extra>",
            )
        )
    changed = np.flatnonzero(trace.pm_changed_mask)
    if len(changed):
        fig.add_trace(
            go.Scatter(
                x=[labels[i] for i in changed],
                y=[trace.child1_mutated_X[i] for i in changed],
                mode="markers",
                name="Mutated gene",
                marker=dict(symbol="circle-open", size=15, color="#ef4444", line=dict(width=2)),
                hovertemplate="Mutated<br>%{x} → %{y:.3f}<extra></extra>",
            )
        )
    fig.update_layout(
        title=f"Generation {trace.gen} reproduction: Parent 1 vs Parent 2 → SBX → PM",
        xaxis=dict(title="Gene", tickangle=-45),
        yaxis=dict(title="Gene value", range=[-0.03, 1.03]),
        barmode="group",
        template="plotly_white",
        height=480,
        margin=dict(l=10, r=10, t=55, b=10),
        legend=dict(orientation="h", y=1.05, x=0),
    )
    return fig


def plotly_objective_arrow(trace: ReproductionTrace) -> go.Figure:
    """Objective-space movement P1/P2 -> C1/C2."""
    fig = go.Figure()
    points = [
        ("Parent 1", trace.parent1_F, "#2563eb", "circle"),
        ("Parent 2", trace.parent2_F, "#64748b", "square"),
        ("Child 1", trace.child1_F, "#ef4444", "diamond"),
        ("Child 2", trace.child2_F, "#f97316", "triangle-up"),
    ]
    for name, F, color, symbol in points:
        if not np.all(np.isfinite(F)):
            continue
        fig.add_trace(
            go.Scatter(
                x=[F[0]],
                y=[-F[1]],
                mode="markers+text",
                text=[name],
                textposition="top center",
                name=name,
                marker=dict(size=15, color=color, symbol=symbol, line=dict(width=1, color="white")),
                hovertemplate=f"{name}<br>%{{x:.3f}} kWh<br>%{{y:,.0f}} IDR<extra></extra>",
            )
        )
    for child, parent in (("child1", "parent1"), ("child2", "parent2")):
        c = getattr(trace, f"{child}_F")
        p = getattr(trace, f"{parent}_F")
        if np.all(np.isfinite(c)) and np.all(np.isfinite(p)):
            fig.add_annotation(
                x=c[0],
                y=-c[1],
                ax=p[0],
                ay=-p[1],
                xref="x",
                yref="y",
                axref="x",
                ayref="y",
                showarrow=True,
                arrowhead=2,
                arrowwidth=1.5,
                arrowcolor="#94a3b8",
            )
    fig.update_layout(
        title="Objective-space movement caused by this reproduction event",
        xaxis=dict(title="Battery energy (kWh)", gridcolor=GRID),
        yaxis=dict(title="Net income (IDR)", gridcolor=GRID, tickformat=",.0f"),
        template="plotly_white",
        height=430,
        margin=dict(l=10, r=10, t=55, b=10),
        showlegend=False,
    )
    return fig


def plotly_environmental_selection(
    snapshot: EnvironmentalSelectionSnapshot,
    show_survivors: bool = True,
    show_eliminated: bool = True,
) -> go.Figure:
    """R_t cloud coloured by front, with crowding size and survival overlay."""
    F = np.asarray(snapshot.R_F, dtype=float)
    valid = ~penalty_mask(F)
    energy = F[:, 0]
    net = -F[:, 1]
    ranks = snapshot.R_ranks
    crowding = np.asarray(snapshot.R_crowding, dtype=float)
    finite_crowd = crowding[np.isfinite(crowding)]
    cap = float(np.max(finite_crowd)) if len(finite_crowd) else 1.0
    size = 7.0 + 9.0 * np.clip(np.where(np.isfinite(crowding), crowding, cap), 0, cap) / max(cap, 1e-9)

    fig = go.Figure()
    for rank in np.unique(ranks):
        mask = (ranks == rank) & valid
        if not mask.any():
            continue
        color = FRONT_COLORS[int(rank) % len(FRONT_COLORS)]
        fig.add_trace(
            go.Scatter(
                x=energy[mask],
                y=net[mask],
                mode="markers",
                name=f"Front {int(rank) + 1} (n={int(mask.sum())})",
                marker=dict(
                    color=color,
                    size=size[mask],
                    opacity=0.85 if rank == 0 else 0.6,
                    line=dict(width=0.5, color="white"),
                ),
                customdata=np.column_stack(
                    [
                        snapshot.R_origin[mask],
                        crowding[mask],
                        snapshot.survived_mask[mask],
                    ]
                ),
                hovertemplate=(
                    "%{customdata[0]}<br>"
                    "Energy %{x:.3f} kWh<br>"
                    "Net income %{y:,.0f} IDR<br>"
                    "Crowding %{customdata[1]:.4g}<br>"
                    "Survived: %{customdata[2]}<extra></extra>"
                ),
            )
        )

    if show_survivors:
        mask = snapshot.survived_mask & valid
        fig.add_trace(
            go.Scatter(
                x=energy[mask],
                y=net[mask],
                mode="markers",
                name=f"Survivors → Pₜ₊₁ ({int(mask.sum())})",
                marker=dict(
                    color="rgba(0,0,0,0)",
                    size=size[mask] + 5,
                    line=dict(width=1.6, color="#0f172a"),
                ),
                hoverinfo="skip",
            )
        )
    if show_eliminated:
        mask = (~snapshot.survived_mask) & valid
        if mask.any():
            fig.add_trace(
                go.Scatter(
                    x=energy[mask],
                    y=net[mask],
                    mode="markers",
                    name=f"Eliminated ({int(mask.sum())})",
                    marker=dict(color="#cbd5e1", size=7, symbol="x", opacity=0.7),
                    hovertemplate="Eliminated<br>%{x:.3f} kWh · %{y:,.0f} IDR<extra></extra>",
                )
            )

    fig.update_layout(
        title=(
            f"Environmental selection at generation {snapshot.gen}: "
            f"Rₜ = {len(F)} candidates · boundary front F{snapshot.boundary_front_rank + 1}"
        ),
        xaxis=dict(title="Battery energy (kWh)", gridcolor=GRID),
        yaxis=dict(title="Net income (IDR)", gridcolor=GRID, tickformat=",.0f"),
        template="plotly_white",
        height=520,
        margin=dict(l=10, r=10, t=55, b=10),
        legend=dict(orientation="h", y=1.06, x=0),
    )
    return fig


def plotly_pareto_tradeoff(
    pareto_F: np.ndarray,
    knee_idx: int | None = None,
) -> go.Figure:
    """Interactive Pareto front with knee, extremes and marginal trade-off."""
    F = np.asarray(pareto_F, dtype=float)
    energy = F[:, 0]
    net = -F[:, 1]
    if knee_idx is None:
        knee_idx = select_knee_point(F)
    idx_energy = int(np.argmin(energy))
    idx_income = int(np.argmax(net))
    order = np.argsort(energy)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=energy[order],
            y=net[order],
            mode="lines",
            name="Pareto front",
            line=dict(color="#94a3b8", width=1.4),
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=energy,
            y=net,
            mode="markers",
            name="Pareto solutions",
            marker=dict(
                color=net,
                colorscale="Viridis",
                size=9,
                line=dict(width=0.5, color="white"),
                colorbar=dict(title="Net income"),
            ),
            customdata=np.arange(len(F)),
            hovertemplate=(
                "Solution #%{customdata}<br>"
                "Energy %{x:.3f} kWh<br>"
                "Net income %{y:,.0f} IDR<extra></extra>"
            ),
        )
    )
    for idx, name, color, symbol in (
        (idx_energy, "Min energy", "#f97316", "circle"),
        (knee_idx, "Balanced knee", "#16a34a", "star"),
        (idx_income, "Max income", "#2563eb", "diamond"),
    ):
        fig.add_trace(
            go.Scatter(
                x=[energy[idx]],
                y=[net[idx]],
                mode="markers+text",
                text=[name],
                textposition="top center",
                name=name,
                marker=dict(size=18, color=color, symbol=symbol, line=dict(width=1.2, color="#0f172a")),
                hovertemplate=(
                    f"{name}<br>%{{x:.3f}} kWh<br>%{{y:,.0f}} IDR<extra></extra>"
                ),
            )
        )
    delta_kwh = energy[idx_income] - energy[idx_energy]
    if delta_kwh > 1e-9:
        slope = (net[idx_income] - net[idx_energy]) / delta_kwh
        fig.add_annotation(
            x=0.03,
            y=0.06,
            xref="paper",
            yref="paper",
            showarrow=False,
            align="left",
            text=f"Average trade-off: {slope:,.0f} IDR per extra kWh",
            bgcolor="#fff7ed",
            bordercolor="#f97316",
        )
    fig.update_layout(
        title="Pareto trade-off: energy vs. net income",
        xaxis=dict(title="Battery energy (kWh) — minimise", gridcolor=GRID),
        yaxis=dict(title="Net income (IDR) — maximise", gridcolor=GRID, tickformat=",.0f"),
        template="plotly_white",
        height=470,
        margin=dict(l=10, r=10, t=55, b=10),
        legend=dict(orientation="h", y=1.06, x=0),
    )
    return fig


__all__ = [
    "FRONT_COLORS",
    "plot_chromosome_anatomy",
    "plot_convergence",
    "plot_decoded_timeline",
    "plot_environmental_selection",
    "plot_generation_snapshots",
    "plot_initial_population",
    "plot_pareto_policy",
    "plot_reproduction_trace",
    "plot_scenario_map",
    "plot_sensitivity",
    "plot_strategy_profiles",
    "plotly_environmental_selection",
    "plotly_gene_heatmap",
    "plotly_objective_arrow",
    "plotly_pareto_tradeoff",
    "plotly_population_comparison",
    "plotly_reproduction_trace",
]
