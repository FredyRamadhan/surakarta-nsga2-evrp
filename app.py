"""Streamlit dashboard for the Surakarta EV motorcycle NSGA-II simulator.

The dashboard is organised as five tabs.  The first tab is a *glass-box*
walkthrough of the algorithm that works even before an optimisation is run;
the remaining four tabs are the operational views (evolution, chromosomes,
route map, and shift telemetry).
"""

from __future__ import annotations

import time

import matplotlib

matplotlib.use("Agg")  # noqa: E402  - Streamlit renders the figure explicitly
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
from streamlit_folium import st_folium  # noqa: E402

from config import SimConfig  # noqa: E402
from core.nsga2_tracer import (  # noqa: E402
    fast_non_dominated_sort,
    select_knee_point,
)
from core.optimizer import run_nsga2  # noqa: E402
from core.simulator import decode_and_simulate  # noqa: E402
from data.loader import (  # noqa: E402
    build_distance_matrices,
    generate_orders,
    load_stations,
)
from viz.algorithm_explainer import (  # noqa: E402
    plot_chromosome_anatomy,
    plot_decoded_timeline,
    plotly_environmental_selection,
    plotly_gene_heatmap,
    plotly_objective_arrow,
    plotly_pareto_tradeoff,
    plotly_population_comparison,
    plotly_reproduction_trace,
)
from viz.chromosome_plots import (  # noqa: E402
    build_gene_heatmap,
    build_gene_inspector_figure,
    build_policy_tradeoff_figure,
    decode_policy_genes,
)
from viz.evolution_plots import (  # noqa: E402
    build_evolution_animation,
    build_front_size_figure,
    build_hypervolume_figure,
    build_population_scatter,
)
from viz.map_view import build_route_map  # noqa: E402
from viz.telemetry_plots import (  # noqa: E402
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
    .step-card {
        border: 1px solid rgba(148, 163, 184, 0.30);
        border-left: 4px solid #16a34a;
        border-radius: 0.6rem;
        padding: 0.8rem 1rem;
        background: rgba(22, 163, 74, 0.06);
        margin: 0.4rem 0 0.9rem 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Cached data loaders and small helpers
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def _load_stations_cached() -> pd.DataFrame:
    return load_stations()


def _knee_index(F: np.ndarray) -> int:
    """Knee point in normalised objective space (ideal = min kWh, max income)."""
    return select_knee_point(F)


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


def _show_static_figure(fig) -> None:
    st.pyplot(fig, width="stretch")
    plt.close(fig)


def _explainer_step_card(title: str, body: str) -> None:
    st.markdown(
        f"<div class='step-card'><strong>{title}</strong><br>{body}</div>",
        unsafe_allow_html=True,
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
            (
                history,
                selection_snapshots,
                reproduction_traces,
                pareto_X,
                pareto_F,
            ) = run_nsga2(cfg, stations, orders, dist_matrix, time_matrix)
            runtime = time.perf_counter() - started
            st.session_state.run = {
                "config": cfg,
                "stations": stations,
                "orders": orders,
                "dist_matrix": dist_matrix,
                "time_matrix": time_matrix,
                "history": history,
                "selection_snapshots": selection_snapshots,
                "reproduction_traces": reproduction_traces,
                "pareto_X": pareto_X,
                "pareto_F": pareto_F,
                "runtime": runtime,
            }
            st.session_state["gen_idx"] = max(1, len(history))
            st.session_state["selected_solution_id"] = _knee_index(pareto_F)
            st.session_state["trace_idx"] = len(reproduction_traces) - 1
            st.session_state["rod_idx"] = len(selection_snapshots) - 1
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
        "Press **Run NSGA-II Optimization** in the sidebar to populate the "
        "operational tabs. The quick-demo button is useful for a fast preview. "
        "Tab 1 already works without a run so the algorithm mechanics can be "
        "demonstrated immediately."
    )

# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------
tab_explain, tab_evo, tab_chrom, tab_map, tab_telemetry = st.tabs(
    [
        "1. NSGA-II Step-by-Step Explainer",
        "2. NSGA-II Evolution Process",
        "3. Population & Chromosome Inspector",
        "4. Surakarta Route Map",
        "5. Driver Shift Telemetry & Log",
    ]
)

# ===========================================================================
# Tab 1 — glass-box explainer
# ===========================================================================
with tab_explain:
    st.markdown("### How NSGA-II solves the Surakarta EVRPTW")
    st.caption(
        "Five progressive stages. Use the selector to walk a professor through "
        "the exact mechanics — every number comes from the real simulator, not "
        "a mock-up."
    )

    steps = [
        "Step 1 · Problem & chromosome anatomy",
        "Step 2 · Initial population P₀ vs. final F₁",
        "Step 3 · Reproduction microscope (SBX + PM)",
        "Step 4 · Environmental selection (Rₜ → Pₜ₊₁)",
        "Step 5 · Pareto trade-off & knee point",
    ]
    step = st.radio(
        "Explainer stage",
        steps,
        horizontal=True,
        label_visibility="collapsed",
        key="explainer_step",
    )

    # Scenario context: the stored run when available, otherwise a live preview.
    if run is not None:
        scenario_cfg: SimConfig = run["config"]
        scenario_orders: pd.DataFrame = run["orders"]
        scenario_dist: np.ndarray = run["dist_matrix"]
        scenario_time: np.ndarray = run["time_matrix"]
        has_run = True
    else:
        scenario_cfg = SimConfig(battery_cap_kwh=float(battery_cap), seed=int(seed))
        scenario_orders = generate_orders(int(num_orders), scenario_cfg, seed=int(seed))
        scenario_dist, scenario_time = build_distance_matrices(
            scenario_orders, stations, scenario_cfg
        )
        has_run = False

    n_orders = len(scenario_orders)

    # ---------------------------------------------------------------- Step 1
    if step == steps[0]:
        _explainer_step_card(
            "Stage 1 — the chromosome is the driver's entire strategy",
            "The first <em>N</em> genes are <em>random keys</em> that rank the "
            "orders. The last three genes are charging <em>policy</em> rules: "
            "<code>accept_cutoff</code>, <code>θ_low</code>, and "
            "<code>θ_target</code>. Decoding is deterministic: the same "
            "chromosome always produces the same 16-hour shift.",
        )

        st.markdown("#### Tweak a manual chromosome")
        source_options = ["Random priority keys"]
        if has_run:
            source_options += ["Knee solution priorities", "Max-income priorities"]
        c_src, c_seed = st.columns([2, 1])
        with c_src:
            source = st.selectbox(
                "Priority-key source",
                source_options,
                key="ex1_source",
                help="The first N genes. Policy sliders below stay fully manual.",
            )
        with c_seed:
            priority_seed = st.slider(
                "Random-key seed",
                0,
                9999,
                42,
                1,
                key="ex1_priority_seed",
                disabled=(source != "Random priority keys"),
            )

        if source == "Random priority keys":
            priority = np.random.default_rng(int(priority_seed)).random(n_orders)
        elif source == "Knee solution priorities":
            priority = np.asarray(
                run["pareto_X"][_knee_index(run["pareto_F"])][:n_orders], dtype=float
            )
        else:
            priority = np.asarray(
                run["pareto_X"][int(np.argmax(-run["pareto_F"][:, 1]))][:n_orders],
                dtype=float,
            )

        p1, p2, p3 = st.columns(3)
        with p1:
            cutoff = st.slider(
                "accept_cutoff  x[N]",
                0.20,
                0.85,
                0.50,
                0.01,
                key="ex1_cutoff",
                help="An order is accepted when its priority key is at least this value.",
            )
        with p2:
            theta_low = st.slider(
                "θ_low  x[N+1]",
                0.15,
                0.45,
                0.30,
                0.01,
                key="ex1_theta_low",
                help="Start looking for an SPKLU when SoC drops to this threshold.",
            )
        with p3:
            theta_target = st.slider(
                "θ_target  x[N+2]",
                0.60,
                1.00,
                0.85,
                0.01,
                key="ex1_theta_target",
                help="Charge until this SoC is reached (decoder keeps it ≥ θ_low + 0.15).",
            )
        if theta_target < theta_low + 0.15:
            st.caption(
                f"⚠️ θ_target < θ_low + 0.15 — the decoder will automatically "
                f"raise it to {min(1.0, theta_low + 0.15):.2f}."
            )

        manual_x = np.concatenate(
            [priority, np.array([cutoff, theta_low, theta_target], dtype=float)]
        )
        manual_result = decode_and_simulate(
            manual_x,
            stations,
            scenario_orders,
            scenario_dist,
            scenario_time,
            scenario_cfg,
            record_events=True,
        )

        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Net income", f"{manual_result.net_income_idr:,.0f} IDR")
        k2.metric("Battery energy", f"{manual_result.obj1_battery_kwh:.3f} kWh")
        k3.metric("Orders served", f"{manual_result.served_orders} / {n_orders}")
        k4.metric("Charging stops", f"{manual_result.charge_stops}")
        k5.metric("Idle time", f"{manual_result.total_idle_min:,.0f} min")

        st.markdown("#### Anatomy and decoded shift")
        anatomy = plot_chromosome_anatomy(manual_x, n_orders)
        _show_static_figure(anatomy)
        timeline = plot_decoded_timeline(
            manual_result,
            scenario_cfg,
            theta_low=theta_low,
            theta_target=theta_target,
        )
        _show_static_figure(timeline)
        st.caption(
            "Slider moves re-run the deterministic decoder instantly. "
            "The schedule is the exact output that NSGA-II evaluates for this "
            "chromosome."
        )

    # ---------------------------------------------------------------- Step 2
    elif step == steps[1]:
        _explainer_step_card(
            "Stage 2 — from random guesses to an organised front",
            "Generation 0 samples 100 chromosomes uniformly inside the bounds. "
            "Most are poor, and some serve no order at all (the penalty point). "
            "After 150 generations the survivors concentrate on the trade-off "
            "curve: lower energy vs. higher net income.",
        )
        if run is None:
            _empty_tab(
                "Run an optimization to compare P₀ with the final Pareto front F₁."
            )
        else:
            snap0 = run["selection_snapshots"][0]
            F0 = np.asarray(snap0.P_F, dtype=float)
            fronts0 = fast_non_dominated_sort(F0)
            st.caption(
                f"P₀ contains {len(F0)} chromosomes · "
                f"{len(fronts0)} non-dominated front(s) internally · "
                f"{int(np.sum((F0[:, 0] >= 900) | (F0[:, 1] >= 900_000)))} penalty "
                "individual(s)."
            )
            left, right = st.columns(2)
            with left:
                st.plotly_chart(
                    plotly_population_comparison(F0, run["pareto_F"]),
                    width="stretch",
                    config={"displaylogo": False},
                )
            with right:
                st.plotly_chart(
                    plotly_gene_heatmap(
                        snap0.P_X,
                        snap0.P_F,
                        n_orders,
                        "Initial population P₀ — gene matrix",
                    ),
                    width="stretch",
                    config={"displaylogo": False},
                )
            st.plotly_chart(
                plotly_gene_heatmap(
                    run["pareto_X"],
                    run["pareto_F"],
                    n_orders,
                    "Final Pareto front F₁ — gene matrix",
                ),
                width="stretch",
                config={"displaylogo": False},
            )
            st.caption(
                "Compare the two heatmaps: the final rows are sorted by income "
                "and the three policy columns drift toward the aggressive end."
            )

    # ---------------------------------------------------------------- Step 3
    elif step == steps[2]:
        _explainer_step_card(
            "Stage 3 — binary tournament → SBX → polynomial mutation",
            "Two parents are chosen with the <em>crowded-comparison</em> "
            "operator (lower front rank wins; crowding distance breaks ties). "
            "SBX blends their genes, then PM perturbs a few genes to keep "
            "exploration alive. Every intermediate vector is recorded.",
        )
        if run is None:
            _empty_tab(
                "Run an optimization to inspect the recorded reproduction trace."
            )
        else:
            traces = run["reproduction_traces"]
            snaps = run["selection_snapshots"]
            trace_key = (
                f"trace_idx_{run['config'].seed}_{run['config'].n_gen}_"
                f"{run['config'].pop_size}"
            )
            st.session_state.setdefault(trace_key, len(traces) - 1)
            idx = st.slider(
                "Recorded generation",
                1,
                len(traces),
                key=trace_key,
                help="Each generation stores one explicit parent pair and its offspring.",
            ) - 1
            trace = traces[idx]
            snap = snaps[min(idx, len(snaps) - 1)]
            p1_rank = (
                int(snap.R_ranks[trace.parent1_idx])
                if trace.parent1_idx < len(snap.R_ranks)
                else -1
            )
            p2_rank = (
                int(snap.R_ranks[trace.parent2_idx])
                if trace.parent2_idx < len(snap.R_ranks)
                else -1
            )

            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Generation", trace.gen)
            m2.metric("Parent 1 / 2", f"#{trace.parent1_idx} / #{trace.parent2_idx}")
            m3.metric("Parent ranks", f"F{p1_rank + 1} / F{p2_rank + 1}")
            m4.metric("SBX-changed genes", int(trace.sbx_changed_mask.sum()))
            m5.metric("PM-changed genes", int(trace.pm_changed_mask.sum()))

            st.plotly_chart(
                plotly_reproduction_trace(trace),
                width="stretch",
                config={"displaylogo": False},
            )
            st.plotly_chart(
                plotly_objective_arrow(trace),
                width="stretch",
                config={"displaylogo": False},
            )
            if np.all(np.isfinite(trace.child1_F)) and np.all(np.isfinite(trace.parent1_F)):
                d_kwh = trace.child1_F[0] - trace.parent1_F[0]
                d_idr = -trace.child1_F[1] - (-trace.parent1_F[1])
                st.caption(
                    f"Child 1 vs. Parent 1: Δenergy = {d_kwh:+.3f} kWh, "
                    f"Δnet income = {d_idr:+,.0f} IDR. Offspring are not "
                    "guaranteed to improve — environmental selection decides."
                )

    # ---------------------------------------------------------------- Step 4
    elif step == steps[3]:
        _explainer_step_card(
            "Stage 4 — elitist environmental selection",
            "Parents Pₜ and offspring Qₜ are merged into Rₜ (2N candidates). "
            "Non-dominated sorting assigns F₁, F₂, … and the first fronts are "
            "copied whole. The boundary front is cut by <em>crowding "
            "distance</em>, which keeps the most isolated trade-offs.",
        )
        if run is None:
            _empty_tab(
                "Run an optimization to inspect a real Rₜ = Pₜ ∪ Qₜ survival event."
            )
        else:
            snaps = run["selection_snapshots"]
            rod_key = (
                f"rod_idx_{run['config'].seed}_{run['config'].n_gen}_"
                f"{run['config'].pop_size}"
            )
            st.session_state.setdefault(rod_key, len(snaps) - 1)
            gen_choice = st.slider(
                "Environmental-selection generation",
                1,
                len(snaps),
                key=rod_key,
            )
            snapshot = snaps[gen_choice - 1]
            toggle_survivors = st.toggle(
                "Highlight survivors (Pₜ₊₁)", value=True, key="rod_survivors"
            )
            toggle_eliminated = st.toggle(
                "Highlight eliminated candidates", value=True, key="rod_eliminated"
            )

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Pool |Rₜ|", len(snapshot.R_F))
            m2.metric("Survivors", int(snapshot.survived_mask.sum()))
            m3.metric(
                "Boundary front",
                f"F{snapshot.boundary_front_rank + 1}",
            )
            m4.metric("Hypervolume F₁", f"{snapshot.hypervolume:,.4g}")

            st.plotly_chart(
                plotly_environmental_selection(
                    snapshot,
                    show_survivors=toggle_survivors,
                    show_eliminated=toggle_eliminated,
                ),
                width="stretch",
                config={"displaylogo": False},
            )

            front_sizes = (
                pd.Series(snapshot.R_ranks)
                .value_counts()
                .sort_index()
                .rename_axis("Front")
                .reset_index(name="Individuals")
            )
            front_sizes["Front"] = front_sizes["Front"].map(lambda r: f"F{int(r) + 1}")
            st.caption("Front sizes in the current pool")
            st.dataframe(front_sizes, width="stretch", hide_index=True, height=220)

    # ---------------------------------------------------------------- Step 5
    else:
        _explainer_step_card(
            "Stage 5 — the Pareto front is a menu, not a single answer",
            "Every point is mutually non-dominated. The <em>knee point</em> is "
            "the closest compromise to the Utopia point after normalising both "
            "objectives; the extremes show the price of pure energy saving or "
            "pure income maximisation.",
        )
        if run is None:
            _empty_tab(
                "Run an optimization to explore the final Pareto front and knee point."
            )
        else:
            F = run["pareto_F"]
            X = run["pareto_X"]
            knee = _knee_index(F)
            idx_energy = int(np.argmin(F[:, 0]))
            idx_income = int(np.argmax(-F[:, 1]))
            st.plotly_chart(
                plotly_pareto_tradeoff(F, knee_idx=knee),
                width="stretch",
                config={"displaylogo": False},
            )

            st.markdown("#### Representative strategies")
            rows = []
            for name, idx in (
                ("Min energy", idx_energy),
                ("Balanced knee", knee),
                ("Max income", idx_income),
            ):
                result = _simulate_selected(run, idx)
                cutoff, theta_low, theta_target = decode_policy_genes(X[idx])
                rows.append(
                    {
                        "Strategy": name,
                        "Pareto #": idx,
                        "Energy (kWh)": result.obj1_battery_kwh,
                        "Net income (IDR)": result.net_income_idr,
                        "Orders served": result.served_orders,
                        "Charge stops": result.charge_stops,
                        "accept_cutoff": cutoff,
                        "θ_low": theta_low,
                        "θ_target": theta_target,
                    }
                )
            st.dataframe(
                pd.DataFrame(rows),
                width="stretch",
                hide_index=True,
            )

            selected = st.selectbox(
                "Inspect one Pareto solution",
                options=list(range(len(F))),
                index=knee,
                format_func=lambda i: _solution_label(i, F),
                key="ex5_solution",
            )
            result = _simulate_selected(run, int(selected))
            q1, q2, q3, q4 = st.columns(4)
            q1.metric("Net income", f"{result.net_income_idr:,.0f} IDR")
            q2.metric("Battery energy", f"{result.obj1_battery_kwh:.3f} kWh")
            q3.metric("Orders served", f"{result.served_orders} / {n_orders}")
            q4.metric("Charging stops", result.charge_stops)

# ===========================================================================
# Tab 2 — evolution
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
# Tab 3 — chromosomes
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
            "with the slider in the second tab."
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
# Tab 4 — map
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
# Tab 5 — telemetry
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

        st.caption(
            f"Showing {_solution_label(selected, F)} · policy "
            f"cutoff {cutoff:.2f}, θ_low {theta_low:.2f}, "
            f"θ_target {theta_target:.2f}"
        )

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
