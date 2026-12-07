"""Streamlit dashboard for the Surakarta EV motorcycle NSGA-II simulator."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

from config import SimConfig
from core.optimizer import run_nsga2
from core.simulator import decode_and_simulate
from data.loader import (
    build_distance_matrices,
    generate_orders,
    load_stations,
)
from viz.chromosome_plots import (
    build_gene_heatmap,
    build_gene_inspector_figure,
    build_policy_tradeoff_figure,
    decode_policy_genes,
)
from viz.evolution_plots import (
    build_evolution_animation,
    build_front_size_figure,
    build_hypervolume_figure,
    build_population_scatter,
)
from viz.map_view import build_route_map
from viz.telemetry_plots import (
    build_income_cost_figure,
    build_soc_figure,
    events_to_dataframe,
)

st.set_page_config(
    page_title="Surakarta EV Ride-Sharing · NSGA-II",
    page_icon="🏍️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.6rem; padding-bottom: 3rem; }
    div[data-testid="stMetric"] {
        background: rgba(148, 163, 184, 0.09);
        border: 1px solid rgba(148, 163, 184, 0.22);
        padding: 0.75rem 0.9rem;
        border-radius: 0.75rem;
    }
    div[data-testid="stMetricLabel"] { font-size: 0.82rem; }
    .hero {
        border: 1px solid rgba(148, 163, 184, 0.25);
        border-radius: 0.9rem;
        padding: 1.1rem 1.3rem;
        background: linear-gradient(135deg, rgba(22,163,74,0.10), rgba(37,99,235,0.08));
        margin-bottom: 1rem;
    }
    .legend-dot {
        display: inline-block; width: 10px; height: 10px; border-radius: 50%;
        margin-right: 5px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Cached data loaders
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def _load_stations_cached() -> pd.DataFrame:
    return load_stations()


def _knee_index(F: np.ndarray) -> int:
    """Knee point in normalised objective space (ideal = min kWh, max income)."""
    F = np.asarray(F, dtype=float)
    if len(F) == 0:
        return 0
    battery = F[:, 0]
    net = -F[:, 1]
    b_span = float(np.ptp(battery))
    n_span = float(np.ptp(net))
    b = (battery - battery.min()) / b_span if b_span > 1e-12 else np.zeros_like(battery)
    n = (net - net.min()) / n_span if n_span > 1e-12 else np.ones_like(net)
    distance = np.sqrt(b**2 + (1.0 - n) ** 2)
    return int(np.argmin(distance))


def _empty_tab(message: str) -> None:
    st.info(message)
    st.markdown(
        "Start an optimization from the **sidebar** — the app works fully "
        "offline with the built-in Surakarta SPKLU fallback."
    )


def _solution_label(i: int, F: np.ndarray) -> str:
    net = -F[i, 1]
    kwh = F[i, 0]
    return f"Pareto #{i} · {net:,.0f} IDR net · {kwh:.2f} kWh"


def _simulate_selected(run: dict, index: int):
    cfg: SimConfig = run["config"]
    return decode_and_simulate(
        chromosome=run["pareto_X"][index],
        stations_df=run["stations"],
        orders_df=run["orders"],
        dist_matrix=run["dist_matrix"],
        time_matrix=run["time_matrix"],
        config=cfg,
        record_events=True,
    )


# ---------------------------------------------------------------------------
# Sidebar controls
# ---------------------------------------------------------------------------
stations = _load_stations_cached()
is_fallback = bool(len(stations) and (stations["station_id"] >= 9000).all())

with st.sidebar:
    st.title("🏍️ NSGA-II Control Room")
    st.caption("Bi-objective EVRPTW for Surakarta ride-sharing")

    st.subheader("Scenario")
    num_orders = st.slider("Orders per shift", 10, 60, 28, 2)
    battery_cap = st.slider("Battery capacity (kWh)", 1.0, 4.0, 2.0, 0.1)

    st.subheader("NSGA-II")
    pop_size = st.slider("Population size", 20, 200, 100, 10)
    n_gen = st.slider("Generations", 10, 300, 150, 5)
    seed = int(st.number_input("Random seed", min_value=0, max_value=999_999, value=42, step=1))

    st.divider()
    run_clicked = st.button(
        "▶ Run NSGA-II Optimization",
        type="primary",
        width="stretch",
    )
    quick_clicked = st.button(
        "⚡ Run quick demo (30 × 20)",
        width="stretch",
        help="A fast preview: population 30, 20 generations.",
    )

    st.divider()
    st.subheader("Data source")
    st.caption(
        f"**SPKLU stations:** {len(stations)} "
        + ("(built-in fallback)" if is_fallback else "from CSV")
    )
    st.caption("**Routing:** Haversine × 1.35 fallback (offline)")
    st.caption("**Discovery:** orders generated deterministically from the seed")

    with st.expander("How the objectives align", expanded=False):
        st.markdown(
            "- **Z₁ (minimise)** total kWh consumed by deadheads, paid trips, "
            "and SPKLU detours.\n"
            "- **Z₂ (maximise)** net income = gross fares − platform fees − "
            "electricity − charging opportunity cost.\n"
            "- If no order is served, the decoder returns the penalty "
            "`(999 kWh, 999,999 IDR)`."
        )

if "run" not in st.session_state:
    st.session_state.run = None

if run_clicked or quick_clicked:
    cfg = SimConfig(
        battery_cap_kwh=float(battery_cap),
        pop_size=int(pop_size if run_clicked else min(pop_size, 30)),
        n_gen=int(n_gen if run_clicked else min(n_gen, 20)),
        seed=int(seed),
    )
    with st.spinner(
        f"Generating {num_orders} orders and evolving {cfg.pop_size} × {cfg.n_gen} …"
    ):
        try:
            started = time.perf_counter()
            orders = generate_orders(num_orders, cfg, seed=seed)
            dist_matrix, time_matrix = build_distance_matrices(orders, stations, cfg)
            history, pareto_X, pareto_F = run_nsga2(
                cfg, stations, orders, dist_matrix, time_matrix
            )
            runtime = time.perf_counter() - started
            st.session_state.run = {
                "config": cfg,
                "stations": stations,
                "orders": orders,
                "dist_matrix": dist_matrix,
                "time_matrix": time_matrix,
                "history": history,
                "pareto_X": pareto_X,
                "pareto_F": pareto_F,
                "runtime": runtime,
            }
            st.session_state["gen_idx"] = max(1, len(history))
            st.session_state["selected_solution_id"] = _knee_index(pareto_F)
            st.sidebar.success(
                f"Done in {runtime:.1f}s · {len(pareto_F)} Pareto solutions."
            )
        except Exception as exc:  # pragma: no cover - surfaced to the user
            st.sidebar.error(f"Optimization failed: {exc}")
            st.exception(exc)

run = st.session_state.run

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
      <h1 style="margin:0 0 .25rem 0;">Surakarta EV Motorcycle Ride-Sharing</h1>
      <div style="opacity:.8;">
        NSGA-II bi-objective EVRPTW · battery consumption vs. driver net income ·
        full deterministic shift telemetry for GoJek / Grab-style operations.
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if is_fallback:
    st.warning(
        "`data/spklu_stations.csv` is missing, empty, or has no Surakarta rows. "
        "The dashboard is using 4 built-in SPKLU fallback stations so every tab "
        "still works."
    )

if run is not None:
    cfg = run["config"]
    F = run["pareto_F"]
    best_net = float(np.max(-F[:, 1])) if len(F) else float("nan")
    min_kwh = float(np.min(F[:, 0])) if len(F) else float("nan")
    hv_final = run["history"][-1].hypervolume if run["history"] else 0.0
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Best net income", f"{best_net:,.0f} IDR")
    m2.metric("Minimum battery use", f"{min_kwh:.3f} kWh")
    m3.metric("Pareto solutions", f"{len(F)}")
    m4.metric("Final hypervolume", f"{hv_final:,.4g}")
    m5.metric("Optimization runtime", f"{run['runtime']:.1f} s")
    st.caption(
        f"Scenario: {len(run['orders'])} orders · battery {cfg.battery_cap_kwh:.1f} kWh · "
        f"population {cfg.pop_size} · {cfg.n_gen} generations · seed {cfg.seed} · "
        f"{len(run['stations'])} SPKLU stations."
    )
else:
    orders_preview = generate_orders(num_orders, SimConfig(seed=seed), seed=seed)
    st.markdown("### Data snapshot")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(f"**SPKLU stations** — {len(stations)} available")
        st.dataframe(
            stations.head(8),
            width="stretch",
            hide_index=True,
            height=260,
        )
    with c2:
        st.markdown(f"**Synthetic orders** — {len(orders_preview)} generated")
        st.dataframe(
            orders_preview.head(8),
            width="stretch",
            hide_index=True,
            height=260,
        )
    st.info(
        "Press **Run NSGA-II Optimization** in the sidebar to populate all four "
        "tabs. The quick-demo button is useful for a fast preview."
    )

# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------
tab_evo, tab_chrom, tab_map, tab_telemetry = st.tabs(
    [
        "NSGA-II Evolution Process",
        "Population & Chromosome Inspector",
        "Surakarta Route Map",
        "Driver Shift Telemetry & Log",
    ]
)

# ===========================================================================
# Tab 1 — evolution
# ===========================================================================
with tab_evo:
    if run is None:
        _empty_tab("Run an optimization to inspect the evolutionary process.")
    else:
        history = run["history"]
        st.plotly_chart(
            build_evolution_animation(history),
            width="stretch",
            config={"displaylogo": False},
        )

        if "gen_idx" not in st.session_state:
            st.session_state["gen_idx"] = len(history)
        gen_idx = st.slider(
            "Inspect generation",
            min_value=1,
            max_value=len(history),
            step=1,
            key="gen_idx",
            help="Use the ▶ Play button inside the chart for an animation.",
        )
        snapshot = history[gen_idx - 1]
        st.plotly_chart(
            build_population_scatter(snapshot),
            width="stretch",
            config={"displaylogo": False},
        )

        left, right = st.columns(2)
        with left:
            st.plotly_chart(
                build_hypervolume_figure(history),
                width="stretch",
                config={"displaylogo": False},
            )
        with right:
            st.plotly_chart(
                build_front_size_figure(history),
                width="stretch",
                config={"displaylogo": False},
            )

# ===========================================================================
# Tab 2 — chromosomes
# ===========================================================================
with tab_chrom:
    if run is None:
        _empty_tab("Run an optimization to inspect populations and chromosomes.")
    else:
        history = run["history"]
        pos = int(min(st.session_state.get("gen_idx", len(history)), len(history)))
        snapshot = history[pos - 1]

        st.caption(
            f"Inspecting generation **{snapshot.gen}**. Change the generation "
            "with the slider in the first tab."
        )
        st.plotly_chart(
            build_gene_heatmap(snapshot, len(run["orders"])),
            width="stretch",
            config={"displaylogo": False},
        )

        st.divider()
        st.subheader("Policy genes on the final Pareto front")
        st.plotly_chart(
            build_policy_tradeoff_figure(run["pareto_X"], run["pareto_F"]),
            width="stretch",
            config={"displaylogo": False},
        )

        st.divider()
        st.subheader("Single-chromosome inspector")
        n_sol = len(run["pareto_X"])
        default_inspect = int(st.session_state.get("selected_solution_id", n_sol - 1))
        default_inspect = max(0, min(default_inspect, n_sol - 1))
        inspect_idx = st.selectbox(
            "Pareto solution",
            options=list(range(n_sol)),
            index=default_inspect,
            format_func=lambda i: _solution_label(i, run["pareto_F"]),
        )
        x = run["pareto_X"][inspect_idx]
        cutoff, theta_low, theta_target = decode_policy_genes(x)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Accept cutoff", f"{cutoff:.3f}")
        c2.metric("θ_low", f"{theta_low:.3f}")
        c3.metric("θ_target", f"{theta_target:.3f}")
        c4.metric(
            "Chromosome length",
            f"{len(x)} genes",
            help=f"{len(run['orders'])} order priorities + 3 policy genes",
        )

        st.plotly_chart(
            build_gene_inspector_figure(x),
            width="stretch",
            config={"displaylogo": False},
        )
        with st.expander("Raw gene vector", expanded=False):
            gene_names = [f"Order {i}" for i in range(len(run["orders"]))] + [
                "accept_cutoff",
                "theta_low",
                "theta_target",
            ]
            st.dataframe(
                pd.DataFrame({"gene": gene_names, "value": x}),
                width="stretch",
                hide_index=True,
                height=360,
            )

# ===========================================================================
# Tab 3 — map
# ===========================================================================
with tab_map:
    if run is None:
        _empty_tab("Run an optimization to open the interactive Surakarta map.")
    else:
        F = run["pareto_F"]
        n_sol = len(F)
        idx_energy = int(np.argmin(F[:, 0]))
        idx_income = int(np.argmax(-F[:, 1]))
        idx_knee = _knee_index(F)

        current = int(st.session_state.get("selected_solution_id", idx_knee))
        if not 0 <= current < n_sol:
            current = idx_knee
        st.session_state["selected_solution_id"] = current

        st.markdown("#### Select a Pareto solution")
        b1, b2, b3, _ = st.columns([1, 1, 1, 2.2])
        if b1.button("⚡ Min energy", width="stretch"):
            st.session_state["selected_solution_id"] = idx_energy
            st.rerun()
        if b2.button("⚖️ Balanced knee", width="stretch"):
            st.session_state["selected_solution_id"] = idx_knee
            st.rerun()
        if b3.button("💰 Max income", width="stretch"):
            st.session_state["selected_solution_id"] = idx_income
            st.rerun()

        selected = st.selectbox(
            "Pareto solution",
            options=list(range(n_sol)),
            format_func=lambda i: _solution_label(i, F),
            key="selected_solution_id",
        )

        result = _simulate_selected(run, int(selected))
        cfg = run["config"]

        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Net income", f"{result.net_income_idr:,.0f} IDR")
        k2.metric("Battery consumed", f"{result.obj1_battery_kwh:.3f} kWh")
        k3.metric("Orders served", f"{result.served_orders} / {len(run['orders'])}")
        k4.metric("Charging stops", f"{result.charge_stops}")
        k5.metric("Idle time", f"{result.total_idle_min:.0f} min")

        route_map = build_route_map(
            result,
            run["stations"],
            cfg,
            selected_label=_solution_label(int(selected), F),
        )
        st_folium(
            route_map,
            width=None,
            height=570,
            use_container_width=True,
            returned_objects=[],
            key=f"route_map_{run['config'].seed}_{selected}",
        )
        st.markdown(
            "<span class='legend-dot' style='background:#16a34a'></span> Paid trip &nbsp; "
            "<span class='legend-dot' style='background:#64748b'></span> Deadhead &nbsp; "
            "<span class='legend-dot' style='background:#f97316'></span> SPKLU detour &nbsp; "
            "<span class='legend-dot' style='background:#ef4444'></span> Visited SPKLU",
            unsafe_allow_html=True,
        )

# ===========================================================================
# Tab 4 — telemetry
# ===========================================================================
with tab_telemetry:
    if run is None:
        _empty_tab("Run an optimization to inspect the driver's shift telemetry.")
    else:
        F = run["pareto_F"]
        n_sol = len(F)
        selected = int(st.session_state.get("selected_solution_id", n_sol - 1))
        selected = max(0, min(selected, n_sol - 1))
        result = _simulate_selected(run, selected)
        cfg = run["config"]
        cutoff, theta_low, theta_target = decode_policy_genes(run["pareto_X"][selected])

        st.caption(f"Showing {_solution_label(selected, F)} · policy "
                   f"cutoff {cutoff:.2f}, θ_low {theta_low:.2f}, "
                   f"θ_target {theta_target:.2f}")

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Net income", f"{result.net_income_idr:,.0f} IDR")
        m2.metric("Battery used", f"{result.obj1_battery_kwh:.3f} kWh")
        m3.metric("Orders served", f"{result.served_orders}")
        m4.metric("Charging stops", f"{result.charge_stops}")
        efficiency = (
            result.net_income_idr / result.obj1_battery_kwh
            if result.obj1_battery_kwh > 1e-9
            else 0.0
        )
        m5.metric("Income efficiency", f"{efficiency:,.0f} IDR/kWh")

        st.plotly_chart(
            build_soc_figure(result, cfg, theta_low=theta_low, theta_target=theta_target),
            width="stretch",
            config={"displaylogo": False},
        )
        st.plotly_chart(
            build_income_cost_figure(result, cfg),
            width="stretch",
            config={"displaylogo": False},
        )

        e1, e2, e3, e4, e5 = st.columns(5)
        e1.metric("Gross fare", f"{result.gross_fare_idr:,.0f} IDR")
        e2.metric("Platform fees", f"{result.total_platform_fee_idr:,.0f} IDR")
        e3.metric("Electricity cost", f"{result.total_charging_cost_idr:,.0f} IDR")
        e4.metric("Opportunity cost", f"{result.total_opp_cost_idr:,.0f} IDR")
        e5.metric("Charging time", f"{result.total_charging_min:.0f} min")

        st.subheader("Chronological event log")
        event_df = events_to_dataframe(result)
        display_cols = [
            "step",
            "event",
            "start",
            "end",
            "duration_min",
            "soc_before_pct",
            "soc_after_pct",
            "energy_kwh",
            "gross_fare_idr",
            "charging_cost_idr",
            "opportunity_cost_idr",
            "cumulative_net_income_idr",
            "label",
        ]
        st.dataframe(
            event_df[display_cols],
            width="stretch",
            hide_index=True,
            height=380,
        )
        st.download_button(
            "⬇ Download event log as CSV",
            data=event_df.to_csv(index=False).encode("utf-8"),
            file_name=f"shift_pareto_{selected}.csv",
            mime="text/csv",
            width="stretch",
        )

st.divider()
st.caption(
    "Deterministic NSGA-II · fallback Haversine routing · "
    "SPKLU detours are inserted only when the battery buffer requires them."
)
