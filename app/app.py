"""Zippto Night Owl interactive Streamlit dashboard (M5).

Reads only compact Parquet files from `app/data/` via `src/dashboard.py`.
Renders only the active view on each rerun for sub-2-second filter latency.
"""

from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.dashboard import (
    CITY_ORDER,
    DAY_COLOR,
    DEFAULT_WEEK_RANGE,
    EXP_GROUP_LABELS,
    EXP_GROUP_OPTIONS,
    HOUR_BAND_ORDER,
    LAUNCH_WEEK,
    MAX_WEEK,
    MIN_WEEK,
    NEUTRAL_COLOR,
    NIGHT_COLOR,
    PERIOD_SHORTCUT_OPTIONS,
    SMALL_SAMPLE_THRESHOLD,
    build_drilldown_headline,
    build_experiment_headline,
    build_overview_headline,
    build_unit_economics_headline,
    compute_city_hour_heatmap,
    compute_drilldown_city_table,
    compute_drilldown_store_table,
    compute_experiment_slice,
    compute_overview_metrics,
    compute_store_breakeven_table,
    compute_unit_economics_waterfall,
    compute_weekly_trend,
    filter_orders,
    fmt_int,
    fmt_p_value,
    fmt_pct,
    fmt_rs,
    fmt_rs_compact,
    hour_bands_to_shortcut,
    load_experiment_assigned_counts,
    load_experiment_bootstrap,
    load_orders_core,
    load_orders_drilldown,
    make_city_hour_heatmap_figure,
    make_waiver_decomp_figure,
    make_waterfall_figure,
    make_weekly_lift_figure,
    make_weekly_trend_figure,
    paginate_orders,
    shortcut_to_hour_bands,
    week_range_date_label,
)

VIEW_OPTIONS = ["Overview", "Unit Economics", "Experiment", "Drill-down"]
STORE_COST_MODES = ["Avoidable", "Fixed"]
TREND_METRIC_OPTIONS = ["Orders", "Contribution / order"]
PAGE_SIZE = 50

st.set_page_config(
    page_title="Zippto Night Owl",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------------------------
# Cached data loaders
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def get_orders_core() -> pd.DataFrame:
    return load_orders_core()


@st.cache_data(show_spinner=False)
def get_orders_drilldown() -> pd.DataFrame:
    return load_orders_drilldown()


@st.cache_data(show_spinner=False)
def get_experiment_assigned() -> pd.DataFrame:
    return load_experiment_assigned_counts()


@st.cache_data(show_spinner=False)
def get_experiment_bootstrap() -> pd.DataFrame:
    return load_experiment_bootstrap()


# ---------------------------------------------------------------------------
# Sidebar filter state & callbacks
# ---------------------------------------------------------------------------

def _init_state() -> None:
    defaults = {
        "nav_view": "Overview",
        "_prev_nav_view": "Overview",
        "filter_cities": list(CITY_ORDER),
        "filter_period_shortcut": "All",
        "_prev_filter_period_shortcut": "All",
        "filter_hour_bands": list(HOUR_BAND_ORDER),
        "filter_weeks": DEFAULT_WEEK_RANGE,
        "filter_exp_group": "All",
        "overview_trend_metric": "Orders",
        "_prev_overview_trend_metric": "Orders",
        "ue_store_cost_mode": "Avoidable",
        "_prev_ue_store_cost_mode": "Avoidable",
        "ue_waterfall_period": "Night",
        "_prev_ue_waterfall_period": "Night",
        "dd_city": "All selected cities",
        "dd_store": "All stores in selection",
        "dd_page": 1,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _keep_segmented_selected(key: str, fallback: str) -> None:
    """Prevent any segmented control from becoming None even on programmatic unselect."""
    prev_key = f"_prev_{key}"
    val = st.session_state.get(key)
    if val is None:
        st.session_state[key] = st.session_state.get(prev_key, fallback)
    else:
        st.session_state[prev_key] = val


def _on_shortcut_change() -> None:
    shortcut = st.session_state.get("filter_period_shortcut")
    if shortcut is None:
        shortcut = hour_bands_to_shortcut(
            st.session_state.get("filter_hour_bands", list(HOUR_BAND_ORDER))
        )
        st.session_state["filter_period_shortcut"] = shortcut
    st.session_state["_prev_filter_period_shortcut"] = shortcut
    if shortcut in ("All", "Night", "Day"):
        st.session_state["filter_hour_bands"] = shortcut_to_hour_bands(shortcut)
    st.session_state["dd_page"] = 1


def _on_hour_bands_change() -> None:
    bands = st.session_state.get("filter_hour_bands", [])
    shortcut = hour_bands_to_shortcut(bands)
    st.session_state["filter_period_shortcut"] = shortcut
    st.session_state["_prev_filter_period_shortcut"] = shortcut
    st.session_state["dd_page"] = 1


def _reset_filters() -> None:
    st.session_state["filter_cities"] = list(CITY_ORDER)
    st.session_state["filter_period_shortcut"] = "All"
    st.session_state["filter_hour_bands"] = list(HOUR_BAND_ORDER)
    st.session_state["filter_weeks"] = DEFAULT_WEEK_RANGE
    st.session_state["filter_exp_group"] = "All"
    st.session_state["dd_city"] = "All selected cities"
    st.session_state["dd_store"] = "All stores in selection"
    st.session_state["dd_page"] = 1


def _render_sidebar() -> dict[str, object]:
    st.sidebar.title("Filters")

    cities = st.sidebar.multiselect(
        "City",
        options=CITY_ORDER,
        key="filter_cities",
    )

    shortcut = (
        st.sidebar.segmented_control(
            "Period shortcut",
            options=PERIOD_SHORTCUT_OPTIONS,
            required=True,
            key="filter_period_shortcut",
            on_change=_on_shortcut_change,
        )
        or "All"
    )

    hour_bands = st.sidebar.multiselect(
        "Hour band",
        options=HOUR_BAND_ORDER,
        key="filter_hour_bands",
        on_change=_on_hour_bands_change,
    )

    week_range = st.sidebar.slider(
        "Week range (Launch = Week 9)",
        min_value=MIN_WEEK,
        max_value=MAX_WEEK,
        step=1,
        key="filter_weeks",
    )
    st.sidebar.caption(week_range_date_label(week_range[0], week_range[1]))

    exp_group = st.sidebar.selectbox(
        "Experiment group",
        options=EXP_GROUP_OPTIONS,
        format_func=lambda g: EXP_GROUP_LABELS[g],
        key="filter_exp_group",
    )
    if week_range[0] < LAUNCH_WEEK:
        st.sidebar.caption(
            "Retrospective group label in Weeks 1-8 (pre-launch: no fee difference)."
        )

    st.sidebar.button(
        "Reset filters",
        on_click=_reset_filters,
        width="stretch",
        key="btn_reset_filters",
    )
    st.sidebar.divider()
    st.sidebar.caption("Light / Dark: menu > Settings")

    return {
        "cities": list(cities),
        "shortcut": shortcut,
        "hour_bands": list(hour_bands),
        "week_range": (int(week_range[0]), int(week_range[1])),
        "exp_group": str(exp_group),
    }


def _render_common_banners(
    *,
    week_range: tuple[int, int],
    exp_group: str,
    small_sample: bool,
    has_night: bool,
    show_single_group_store_note: bool = False,
) -> None:
    if week_range[0] < LAUNCH_WEEK:
        st.info(
            "Pre-launch weeks (Weeks 1-8, before 28 Sep 2026) are included. "
            "Experiment group labels in Weeks 1-8 are retrospective (future assignment only; "
            "night delivery and the Rs 0 vs Rs 25 fee test began in Week 9)."
        )
    if show_single_group_store_note and exp_group != "All" and has_night:
        st.info(
            "Single experiment group selected: after-store contribution includes pre-allocated "
            "fixed store cost shared across both arms. Open the Experiment view for the "
            "fee-waiver effect."
        )
    if small_sample:
        st.warning(
            f"Small sample warning: fewer than {SMALL_SAMPLE_THRESHOLD} orders in this "
            "selection (or displayed period). Interpret averages and rates with caution."
        )


# ---------------------------------------------------------------------------
# View 1: Overview
# ---------------------------------------------------------------------------

def _render_period_card(
    title: str,
    bucket: dict[str, object] | None,
    show_share: bool,
) -> None:
    with st.container(border=True):
        st.markdown(f"**{title}**")
        if bucket is None:
            r1 = st.columns(3)
            r1[0].metric("Orders", "-")
            r1[1].metric("Gross GMV", "-")
            r1[2].metric("AOV", "-")
            r2 = st.columns(3)
            r2[0].metric("Contribution / order", "-")
            r2[1].metric("Repeat rate", "-")
            r2[2].metric("On-time %", "-")
            return

        orders_delta = (
            f"{bucket['share_pct']:.2f}% share" if show_share else None
        )
        r1 = st.columns(3)
        r1[0].metric("Orders", fmt_int(bucket["orders"]), delta=orders_delta, delta_color="off")
        r1[1].metric("Gross GMV", fmt_rs_compact(bucket["gross_gmv"]), help=fmt_rs(bucket["gross_gmv"]))
        r1[2].metric("AOV", fmt_rs(bucket["aov"]))

        r2 = st.columns(3)
        r2[0].metric(
            "Contribution / order",
            fmt_rs(bucket["contribution_per_order"], signed=True),
        )
        r2[1].metric("Repeat rate", fmt_pct(bucket["repeat_rate_pct"]))
        r2[2].metric("On-time %", fmt_pct(bucket["on_time_pct"]))


def render_overview(df_filtered: pd.DataFrame, filters: dict[str, object]) -> None:
    metrics = compute_overview_metrics(df_filtered)
    headline = build_overview_headline(
        metrics, filters["week_range"], filters["exp_group"]
    )
    st.subheader(headline)

    if metrics["total_orders"] == 0:
        st.info(
            "No delivered orders match the current filter selection. "
            "Adjust or reset filters in the sidebar."
        )
        return

    _render_common_banners(
        week_range=filters["week_range"],
        exp_group=filters["exp_group"],
        small_sample=metrics["small_sample"],
        has_night=metrics["night"] is not None,
        show_single_group_store_note=True,
    )

    both_present = metrics["night"] is not None and metrics["day"] is not None
    col_night, col_day = st.columns(2)
    with col_night:
        _render_period_card("Night (00:00-04:00 IST)", metrics["night"], both_present)
    with col_day:
        _render_period_card("Day (04:00-24:00 IST)", metrics["day"], both_present)

    st.caption(
        "Contribution / order uses pre-allocated night store cost (Rs 2,300 per store-night "
        "allocated before filtering). Repeat rate = customers with 2+ orders / customers with 1+ "
        "within each period and selection."
    )

    trend_metric = (
        st.segmented_control(
            "Weekly trend metric",
            options=TREND_METRIC_OPTIONS,
            required=True,
            key="overview_trend_metric",
            on_change=_keep_segmented_selected,
            args=("overview_trend_metric", "Orders"),
        )
        or "Orders"
    )
    weekly_df = compute_weekly_trend(df_filtered, filters["week_range"])
    fig = make_weekly_trend_figure(weekly_df, trend_metric, filters["week_range"])
    st.plotly_chart(fig, theme="streamlit", width="stretch")


# ---------------------------------------------------------------------------
# View 2: Unit Economics
# ---------------------------------------------------------------------------

def render_unit_economics(df_filtered: pd.DataFrame, filters: dict[str, object]) -> None:
    store_cost_mode = (
        st.segmented_control(
            "Night store cost treatment",
            options=STORE_COST_MODES,
            format_func=lambda m: (
                "Avoidable (after store cost)"
                if m == "Avoidable"
                else "Fixed (before store cost)"
            ),
            required=True,
            key="ue_store_cost_mode",
            on_change=_keep_segmented_selected,
            args=("ue_store_cost_mode", "Avoidable"),
        )
        or "Avoidable"
    )

    headline = build_unit_economics_headline(df_filtered, store_cost_mode)
    st.subheader(headline)

    if df_filtered.empty:
        st.info(
            "No delivered orders match the current filter selection. "
            "Adjust or reset filters in the sidebar."
        )
        return

    has_night = bool(df_filtered["is_night"].any())
    has_day = bool((~df_filtered["is_night"]).any())
    _render_common_banners(
        week_range=filters["week_range"],
        exp_group=filters["exp_group"],
        small_sample=len(df_filtered) < SMALL_SAMPLE_THRESHOLD,
        has_night=has_night,
        show_single_group_store_note=(store_cost_mode == "Avoidable"),
    )

    # Waterfall period selector (only shown when both Night and Day exist)
    if has_night and has_day:
        if st.session_state.get("ue_waterfall_period") not in (
            "Night",
            "Day",
            "All selected",
        ):
            st.session_state["ue_waterfall_period"] = "Night"
        wf_period = (
            st.segmented_control(
                "Waterfall slice",
                options=["Night", "Day", "All selected"],
                required=True,
                key="ue_waterfall_period",
                on_change=_keep_segmented_selected,
                args=("ue_waterfall_period", "Night"),
            )
            or "Night"
        )
    else:
        wf_period = "Night" if has_night else "Day"

    wf = compute_unit_economics_waterfall(df_filtered, store_cost_mode, wf_period)
    accent = (
        NIGHT_COLOR
        if wf_period == "Night"
        else (DAY_COLOR if wf_period == "Day" else NEUTRAL_COLOR)
    )

    col_wf, col_hm = st.columns([1.15, 1.0])
    with col_wf:
        st.markdown(f"**Per-order waterfall: {wf_period} ({wf['orders']:,} orders)**")
        st.plotly_chart(
            make_waterfall_figure(wf["table"], accent_color=accent),
            theme="streamlit",
            width="stretch",
        )
        s = wf["summary"]
        if store_cost_mode == "Fixed" and s.get("raw_store_cost_per_order", 0.0) > 0:
            st.caption(
                f"Fixed mode excludes {fmt_rs(s['raw_store_cost_per_order'])}/order "
                "in night store cost (primary avoidable contribution: "
                f"{fmt_rs(s['contrib_after_store_per_order'], signed=True)}/order)."
            )
        else:
            st.caption(
                "Primary formula excludes refunds (Rs 7 packaging; hourly rider cost; "
                "night store cost pre-allocated per store-night before filtering)."
            )

    with col_hm:
        st.markdown(
            f"**City x hour band contribution / order ({store_cost_mode} store cost)**"
        )
        val_pivot, cnt_pivot = compute_city_hour_heatmap(
            df_filtered,
            store_cost_mode=store_cost_mode,
            cities=filters["cities"],
            hour_bands=filters["hour_bands"],
        )
        st.plotly_chart(
            make_city_hour_heatmap_figure(val_pivot, cnt_pivot),
            theme="streamlit",
            width="stretch",
        )

    # Store break-even table: shown ONLY when experiment group == All and post-launch Night is selected
    st.markdown("**Store-level night break-even**")
    has_post_night = bool((df_filtered["is_night"] & df_filtered["since_launch"]).any())
    if filters["exp_group"] != "All":
        st.info(
            "Store break-even table is hidden when filtering to a single experiment group "
            "because the Rs 2,300/store-night cost is shared across all orders at each store. "
            "Switch Experiment group to All to view store break-even, or open the Experiment "
            "view for the fee-waiver effect."
        )
    elif not has_post_night:
        st.info(
            "Store break-even applies to post-launch Night (00:00-04:00) orders only. "
            "Include Night 00-04 in Weeks 9-16 to view store-level break-even."
        )
    else:
        store_be = compute_store_breakeven_table(df_filtered, store_cost_mode)
        display_be = pd.DataFrame(
            {
                "Store": store_be["store_id"].astype(str),
                "City": store_be["city"].astype(str),
                "Store-nights": store_be["store_nights"],
                "Night orders": store_be["night_orders"],
                "Orders / store-night": store_be["orders_per_store_night"].round(2),
                "Break-even / store-night": store_be[
                    "breakeven_orders_per_store_night"
                ].round(2),
                "Gap (actual - BE)": store_be["gap_to_breakeven"].round(2),
                "Contrib / order (Rs)": store_be["contribution_per_order"].round(2),
            }
        )
        st.dataframe(display_be, width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# View 3: Experiment
# ---------------------------------------------------------------------------

def render_experiment(orders_core: pd.DataFrame, filters: dict[str, object]) -> None:
    non_applicable: list[str] = []
    if set(filters["hour_bands"]) != set(HOUR_BAND_ORDER):
        non_applicable.append(
            "Hour band filter does not apply here (the experiment tests Rs 0 vs Rs 25 "
            "on Night 00-04 orders)."
        )
    if filters["exp_group"] != "All":
        non_applicable.append(
            "Experiment group filter does not apply here (this view always compares "
            "Free delivery vs Control)."
        )

    assigned_df = get_experiment_assigned()
    bootstrap_df = get_experiment_bootstrap()
    exp = compute_experiment_slice(
        orders_core,
        assigned_df,
        bootstrap_df,
        cities=filters["cities"],
        week_range=filters["week_range"],
    )

    headline = build_experiment_headline(exp)
    st.subheader(headline)

    if non_applicable:
        st.caption(" | ".join(non_applicable))

    if exp["status"] == "empty_cities":
        st.info("Select at least one city in the sidebar to view experiment results.")
        return
    if exp["status"] == "no_post_launch":
        st.info(
            "The free-delivery experiment launched in Week 9 (28 Sep 2026). "
            "Include Weeks 9-16 in the week slider to view experiment results."
        )
        return
    if exp["status"] == "empty_orders":
        st.info("No post-launch night orders match the selected cities and weeks.")
        return

    if exp["pre_excluded"]:
        st.info(
            f"Pre-launch weeks (1-8) are excluded from experiment inference; "
            f"showing post-launch Weeks {exp['eff_weeks'][0]}-{exp['eff_weeks'][1]}."
        )
    if exp["small_sample"]:
        st.warning(
            f"Small sample warning: fewer than {SMALL_SAMPLE_THRESHOLD} night orders "
            "in this experiment slice."
        )

    # Top KPI strip
    ord_row = exp["arm_table"].set_index("metric_key").loc["night_orders"]
    conv_row = exp["arm_table"].set_index("metric_key").loc["night_converted"]
    w = exp["waiver"]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        "Night orders / user (Free vs Ctrl)",
        f"{ord_row['free_mean']:.4f} vs {ord_row['control_mean']:.4f}",
        delta=fmt_pct(ord_row["lift_pct"], signed=True),
    )
    k2.metric(
        "Night conversion (Free vs Ctrl)",
        f"{100 * conv_row['free_mean']:.2f}% vs {100 * conv_row['control_mean']:.2f}%",
        delta=fmt_pct(conv_row["lift_pct"], signed=True),
    )
    k3.metric(
        "Waiver net effect (before store)",
        fmt_rs(w["net_contrib_effect_c_inr"], signed=True),
        delta=f"p = {fmt_p_value(w['net_contrib_p_value'])}",
        delta_color="off",
    )
    k4.metric(
        "Assigned users (ITT)",
        f"{exp['n_assigned_total']:,}",
        delta=f"{exp['n_free']:,} free / {exp['n_control']:,} ctrl",
        delta_color="off",
    )

    # Results by arm table
    st.markdown("**Intention-to-treat results by arm**")
    arm_rows = []
    for _, r in exp["arm_table"].iterrows():
        unit = r["unit"]
        if unit == "pct":
            f_str = fmt_pct(100.0 * r["free_mean"])
            c_str = fmt_pct(100.0 * r["control_mean"])
            d_str = f"{100.0 * r['diff']:+.2f} pp"
            ci_str = f"[{100.0 * r['ci_low']:+.2f}, {100.0 * r['ci_high']:+.2f}] pp"
        elif unit == "orders":
            f_str = f"{r['free_mean']:.4f}"
            c_str = f"{r['control_mean']:.4f}"
            d_str = f"{r['diff']:+.4f}"
            ci_str = f"[{r['ci_low']:+.4f}, {r['ci_high']:+.4f}]"
        else:
            f_str = fmt_rs(r["free_mean"])
            c_str = fmt_rs(r["control_mean"])
            d_str = fmt_rs(r["diff"], signed=True)
            ci_str = f"[{fmt_rs(r['ci_low'], signed=True)}, {fmt_rs(r['ci_high'], signed=True)}]"

        lift_str = (
            f"{fmt_pct(r['lift_pct'], signed=True)} "
            f"[{fmt_pct(r['lift_ci_low_pct'], signed=True)}, "
            f"{fmt_pct(r['lift_ci_high_pct'], signed=True)}]"
            if pd.notna(r["lift_pct"])
            else "-"
        )
        arm_rows.append(
            {
                "Metric": r["metric"],
                "Free (Rs 0)": f_str,
                "Control (Rs 25)": c_str,
                "Diff (Free - Ctrl)": d_str,
                "95% CI": ci_str,
                "Lift (95% CI)": lift_str,
                "p-value": fmt_p_value(r["p_value"]),
                "Method": r["method"],
            }
        )
    st.dataframe(pd.DataFrame(arm_rows), width="stretch", hide_index=True)
    st.caption(
        f"Ratio metrics (AOV and contribution/order) use: {exp['ratio_method_label']}. "
        "Night fees compared: Rs 0 (free_delivery) vs Rs 25 (control); day fee is Rs 15 in both arms."
    )

    col_lift, col_waiver = st.columns(2)
    with col_lift:
        st.markdown("**Weekly night order lift (95% CI)**")
        st.plotly_chart(
            make_weekly_lift_figure(exp["weekly_lift"]),
            theme="streamlit",
            width="stretch",
        )
    with col_waiver:
        st.markdown("**Waiver net effect on before-store contribution (free arm)**")
        st.plotly_chart(
            make_waiver_decomp_figure(w),
            theme="streamlit",
            width="stretch",
        )
        st.caption(
            f"Net effect (c) = {fmt_rs(w['net_contrib_effect_c_inr'], signed=True)} "
            f"(95% CI: {fmt_rs(w['net_contrib_ci_low_inr'], signed=True)} to "
            f"{fmt_rs(w['net_contrib_ci_high_inr'], signed=True)}). "
            f"Nominal waived fees: {fmt_rs(w['total_nominal_waived_fees_inr'])} "
            f"({fmt_rs(w['nominal_waived_per_inc_order'])}/incremental order; "
            f"{fmt_rs(w['inframarginal_fees_per_inc_order'])}/incremental order in "
            "inframarginal fees given up)."
        )


# ---------------------------------------------------------------------------
# View 4: Drill-down (City -> Store -> Orders)
# ---------------------------------------------------------------------------

def render_drilldown(df_core_filtered: pd.DataFrame, filters: dict[str, object]) -> None:
    if df_core_filtered.empty:
        st.subheader("No delivered orders match the current selection.")
        st.info(
            "No delivered orders match the current filter selection. "
            "Adjust or reset filters in the sidebar."
        )
        return

    city_tbl = compute_drilldown_city_table(df_core_filtered)
    available_cities = ["All selected cities"] + city_tbl["city"].astype(str).tolist()
    if st.session_state.get("dd_city") not in available_cities:
        st.session_state["dd_city"] = "All selected cities"
        st.session_state["dd_store"] = "All stores in selection"
        st.session_state["dd_page"] = 1

    # Sync store list based on current selected city
    selected_city_pre = st.session_state["dd_city"]
    store_tbl_pre = compute_drilldown_store_table(df_core_filtered, selected_city_pre)
    available_stores_pre = ["All stores in selection"] + store_tbl_pre[
        "store_id"
    ].astype(str).tolist()
    if st.session_state.get("dd_store") not in available_stores_pre:
        st.session_state["dd_store"] = "All stores in selection"
        st.session_state["dd_page"] = 1

    headline = build_drilldown_headline(
        df_core_filtered,
        selected_city=st.session_state["dd_city"],
        selected_store=st.session_state["dd_store"],
    )
    st.subheader(headline)

    _render_common_banners(
        week_range=filters["week_range"],
        exp_group=filters["exp_group"],
        small_sample=len(df_core_filtered) < SMALL_SAMPLE_THRESHOLD,
        has_night=bool(df_core_filtered["is_night"].any()),
        show_single_group_store_note=False,
    )

    # Level 1: City summary (includes Net GMV, ranked descending to match Q2)
    st.markdown("**1. City summary (ranked by Net GMV)**")
    display_city = pd.DataFrame(
        {
            "City": city_tbl["city"].astype(str),
            "Orders": city_tbl["orders"],
            "Night share %": city_tbl["night_share_pct"].round(2),
            "Gross GMV (Rs)": city_tbl["gross_gmv"].round(2),
            "Net GMV (Rs)": city_tbl["net_gmv"].round(2),
            "AOV (Rs)": city_tbl["aov"].round(2),
            "Contrib / order (Rs)": city_tbl["contribution_per_order"].round(2),
            "Repeat rate %": city_tbl["repeat_rate_pct"].round(2),
            "On-time %": city_tbl["on_time_pct"].round(2),
        }
    )
    st.dataframe(display_city, width="stretch", hide_index=True)

    # Level 2: Store summary
    st.markdown("**2. Store summary**")
    selected_city = st.selectbox(
        "Drill into city",
        options=available_cities,
        key="dd_city",
    )
    store_tbl = compute_drilldown_store_table(df_core_filtered, selected_city)
    display_store = pd.DataFrame(
        {
            "Store": store_tbl["store_id"].astype(str),
            "City": store_tbl["city"].astype(str),
            "Night enabled": store_tbl["night_enabled"],
            "Orders": store_tbl["orders"],
            "Gross GMV (Rs)": store_tbl["gross_gmv"].round(2),
            "Net GMV (Rs)": store_tbl["net_gmv"].round(2),
            "AOV (Rs)": store_tbl["aov"].round(2),
            "Contrib / order (Rs)": store_tbl["contribution_per_order"].round(2),
            "Repeat rate %": store_tbl["repeat_rate_pct"].round(2),
            "On-time %": store_tbl["on_time_pct"].round(2),
        }
    )
    st.dataframe(display_store, width="stretch", hide_index=True)

    # Level 3: Paginated orders + lazy CSV download
    st.markdown("**3. Order-level detail**")
    available_stores = ["All stores in selection"] + store_tbl["store_id"].astype(
        str
    ).tolist()
    if st.session_state.get("dd_store") not in available_stores:
        st.session_state["dd_store"] = "All stores in selection"
        st.session_state["dd_page"] = 1

    c_store, c_page, c_dl = st.columns([1.4, 1.0, 1.0], vertical_alignment="bottom")
    with c_store:
        selected_store = st.selectbox(
            "Drill into store",
            options=available_stores,
            key="dd_store",
        )

    orders_dd_all = get_orders_drilldown()
    orders_dd_filtered = filter_orders(
        orders_dd_all,
        cities=filters["cities"],
        hour_bands=filters["hour_bands"],
        week_range=filters["week_range"],
        exp_group=filters["exp_group"],
    )

    _, full_slice, total_rows, total_pages = paginate_orders(
        orders_dd_filtered,
        selected_city=selected_city,
        selected_store=selected_store,
        page=1,
        page_size=PAGE_SIZE,
    )
    if st.session_state.get("dd_page", 1) > total_pages:
        st.session_state["dd_page"] = 1

    with c_page:
        page_num = int(
            st.number_input(
                f"Page (1-{total_pages})",
                min_value=1,
                max_value=total_pages,
                step=1,
                key="dd_page",
            )
        )

    page_df, full_slice, total_rows, total_pages = paginate_orders(
        orders_dd_filtered,
        selected_city=selected_city,
        selected_store=selected_store,
        page=page_num,
        page_size=PAGE_SIZE,
    )

    with c_dl:
        dl_name = f"zippto_orders_{selected_city.lower().replace(' ', '_')}_{selected_store.lower().replace(' ', '_')}.csv"
        st.download_button(
            label=f"Download CSV ({total_rows:,} rows)",
            data=lambda: full_slice.to_csv(index=False).encode("utf-8"),
            file_name=dl_name,
            mime="text/csv",
            key="btn_download_orders_csv",
            width="stretch",
        )

    start_idx = (page_num - 1) * PAGE_SIZE + 1 if total_rows > 0 else 0
    end_idx = min(page_num * PAGE_SIZE, total_rows)
    st.caption(
        f"Showing rows {start_idx:,}-{end_idx:,} of {total_rows:,} matching orders "
        f"(page {page_num} of {total_pages}, sorted newest first)."
    )
    if total_rows < SMALL_SAMPLE_THRESHOLD:
        st.warning(
            f"Small sample warning: fewer than {SMALL_SAMPLE_THRESHOLD} orders in this "
            "drill-down slice."
        )

    display_orders = page_df[
        [
            "order_id",
            "created_at_ist",
            "city",
            "store_id",
            "hour_band",
            "experiment_group",
            "gmv",
            "discount",
            "delivery_fee",
            "net_revenue",
            "rider_cost",
            "night_store_cost",
            "contribution",
            "is_on_time",
            "refund_amount",
        ]
    ].copy()
    st.dataframe(display_orders, width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# Main entry point (active-view-only dispatch)
# ---------------------------------------------------------------------------

def main() -> None:
    _init_state()
    filters = _render_sidebar()

    st.title("Zippto Night Owl")
    active_view = (
        st.segmented_control(
            "View",
            options=VIEW_OPTIONS,
            required=True,
            label_visibility="collapsed",
            key="nav_view",
            on_change=_keep_segmented_selected,
            args=("nav_view", "Overview"),
        )
        or "Overview"
    )

    orders_core = get_orders_core()

    if active_view == "Experiment":
        render_experiment(orders_core, filters)
        return

    df_filtered = filter_orders(
        orders_core,
        cities=filters["cities"],
        hour_bands=filters["hour_bands"],
        week_range=filters["week_range"],
        exp_group=filters["exp_group"],
    )

    if active_view == "Overview":
        render_overview(df_filtered, filters)
    elif active_view == "Unit Economics":
        render_unit_economics(df_filtered, filters)
    elif active_view == "Drill-down":
        render_drilldown(df_filtered, filters)


if __name__ == "__main__":
    main()
