"""Zippto Night Owl interactive Streamlit dashboard (M5).

Editorial light-only presentation reading compact Parquet files from `app/data/`
via `src/dashboard.py`. Renders only the active view on each rerun.
"""

from __future__ import annotations

from html import escape
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.ask import (
    ASK_MAX_QUESTION_CHARS,
    ASK_MAX_SESSION_CALLS,
    ASK_PRESETS,
    answer_natural_language_question,
    create_locked_ask_connection,
    get_groq_config,
    run_preset_question,
)
from src.dashboard import (
    BG_COLOR,
    BORDER_COLOR,
    CITY_ORDER,
    DAY_COLOR,
    DEFAULT_WEEK_RANGE,
    EXP_GROUP_LABELS,
    EXP_GROUP_OPTIONS,
    HOURS_FILTER_LABELS,
    HOURS_FILTER_OPTIONS,
    LAUNCH_WEEK,
    MAX_WEEK,
    MIN_WEEK,
    MUTED_COLOR,
    NEGATIVE_COLOR,
    NIGHT_COLOR,
    POSITIVE_COLOR,
    SMALL_SAMPLE_THRESHOLD,
    SURFACE_COLOR,
    TEXT_COLOR,
    build_answer_headline,
    build_explore_headline,
    build_forecast_headline,
    build_why_headline,
    compute_city_hour_heatmap,
    compute_drilldown_city_table,
    compute_drilldown_store_table,
    compute_experiment_slice,
    compute_free_delivery_summary,
    compute_overview_metrics,
    compute_receipt_comparison,
    compute_store_breakeven_table,
    compute_weekly_trend,
    compute_why_city_table,
    filter_orders,
    fmt_inr,
    fmt_inr_compact,
    fmt_int,
    fmt_p_value,
    fmt_pct_1,
    fmt_receipt_num,
    hours_option_to_bands,
    load_experiment_assigned_counts,
    load_experiment_bootstrap,
    load_forecast_backtest,
    load_forecast_data,
    load_orders_core,
    load_orders_drilldown,
    make_city_hour_heatmap_figure,
    make_forecast_figure,
    make_weekly_lift_bar_figure,
    make_weekly_trend_figure,
    paginate_orders,
    period_table_label,
    week_range_date_label,
    week_range_pill_label,
)

VIEW_OPTIONS = ["The answer", "Why", "Free delivery", "Explore", "Forecast", "Ask"]
PAGE_SIZE = 50

st.set_page_config(
    page_title="Zippto Night Owl",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# ---------------------------------------------------------------------------
# Scoped editorial stylesheet (no pure white, no private APIs, tabular nums)
# ---------------------------------------------------------------------------

def _inject_styles() -> None:
    st.markdown(
        f"""
        <style>
        /* Hide unused sidebar; full-width up to 1500px with 32px side padding, clear of header */
        section[data-testid="stSidebar"],
        [data-testid="collapsedControl"] {{
            display: none !important;
        }}
        .stMainBlockContainer,
        .block-container {{
            width: 100% !important;
            max-width: 1500px !important;
            padding-top: 3.35rem !important;
            padding-bottom: 2rem !important;
            padding-left: 32px !important;
            padding-right: 32px !important;
        }}
        html, body, [class*="css"] {{
            font-family: 'IBM Plex Sans', -apple-system, BlinkMacSystemFont, sans-serif;
            color: {TEXT_COLOR};
            background-color: {BG_COLOR};
        }}

        /* Tighten default Streamlit vertical block spacing */
        div[data-testid="stVerticalBlock"] {{
            gap: 0.65rem;
        }}

        /* Ensure no pure white on widgets, inputs, expanders, or popovers */
        div[data-baseweb="select"] > div,
        div[data-testid="stPopover"] > button,
        button[data-testid="stBaseButton-secondary"],
        button[data-testid="stBaseButton-secondaryFormSubmit"],
        div[data-testid="stExpander"] {{
            background-color: {SURFACE_COLOR} !important;
            border-color: {BORDER_COLOR} !important;
            color: {TEXT_COLOR} !important;
        }}
        div[data-baseweb="popover"] > div,
        ul[role="listbox"] {{
            background-color: {SURFACE_COLOR} !important;
            border-color: {BORDER_COLOR} !important;
        }}
        div[data-testid="stExpander"] details {{
            background-color: {SURFACE_COLOR} !important;
            border: 1px solid {BORDER_COLOR} !important;
            border-radius: 6px !important;
        }}

        /* App title & dedicated full-width navigation row (never clipped or truncated) */
        .zno-brand {{
            font-size: 1.08rem;
            font-weight: 600;
            color: {TEXT_COLOR};
            letter-spacing: -0.01em;
            line-height: 1.3;
            margin: 0 0 0.1rem 0;
        }}
        .st-key-zno_nav_bar {{
            border-bottom: 1px solid {BORDER_COLOR};
            padding-bottom: 0;
            margin-bottom: 0.25rem;
        }}
        .st-key-zno_nav_bar > div,
        .st-key-zno_nav_bar [data-testid="stElementContainer"] {{
            flex: 0 0 auto !important;
            width: auto !important;
            max-width: none !important;
        }}
        .st-key-zno_nav_bar button {{
            white-space: nowrap !important;
            overflow: visible !important;
            text-overflow: clip !important;
            width: auto !important;
            min-width: max-content !important;
            padding: 0.35rem 0.2rem 0.5rem 0.2rem !important;
            min-height: 2.1rem !important;
            border-radius: 0 !important;
            background-color: transparent !important;
            box-shadow: none !important;
        }}
        .st-key-zno_nav_bar button p {{
            white-space: nowrap !important;
            overflow: visible !important;
            text-overflow: clip !important;
            font-size: 0.94rem !important;
        }}
        /* Prevent preset & city switcher buttons from truncating at 900px or 1280px */
        .st-key-zno_ask_presets > div,
        .st-key-zno_ask_presets [data-testid="stElementContainer"],
        .st-key-zno_forecast_cities > div,
        .st-key-zno_forecast_cities [data-testid="stElementContainer"] {{
            flex: 0 0 auto !important;
            width: auto !important;
            max-width: none !important;
        }}
        .st-key-zno_ask_presets button,
        .st-key-zno_ask_presets button p,
        .st-key-zno_forecast_cities button,
        .st-key-zno_forecast_cities button p {{
            white-space: nowrap !important;
            overflow: visible !important;
            text-overflow: clip !important;
            min-width: max-content !important;
        }}
        /* Ask text input surface */
        div[data-testid="stTextInput"] input {{
            background-color: {SURFACE_COLOR} !important;
            border-color: {BORDER_COLOR} !important;
            color: {TEXT_COLOR} !important;
        }}
        .zno-ask-scalar {{
            background-color: {SURFACE_COLOR};
            border: 1px solid {BORDER_COLOR};
            border-radius: 6px;
            padding: 0.85rem 1.15rem;
            margin: 0.35rem 0 0.65rem 0;
            display: inline-block;
            font-variant-numeric: tabular-nums;
        }}
        .zno-ask-scalar-label {{
            font-size: 0.84rem;
            color: {MUTED_COLOR};
            margin-bottom: 0.2rem;
        }}
        .zno-ask-scalar-val {{
            font-size: 1.7rem;
            font-weight: 600;
            color: {TEXT_COLOR};
            line-height: 1.2;
        }}
        .st-key-zno_nav_bar button[data-testid="stBaseButton-primary"] {{
            color: {TEXT_COLOR} !important;
            border: none !important;
            border-bottom: 2px solid {NIGHT_COLOR} !important;
            font-weight: 600 !important;
        }}
        .st-key-zno_nav_bar button[data-testid="stBaseButton-tertiary"] {{
            color: {MUTED_COLOR} !important;
            border: none !important;
            border-bottom: 2px solid transparent !important;
            font-weight: 400 !important;
        }}
        .st-key-zno_nav_bar button[data-testid="stBaseButton-tertiary"]:hover {{
            color: {TEXT_COLOR} !important;
        }}

        /* Filter bar: one row on wide screens, wraps cleanly to two on narrow screens */
        .st-key-zno_filter_bar {{
            align-items: center !important;
            margin-bottom: 0.2rem;
        }}
        .st-key-zno_filter_bar div[data-testid="stPopover"] > button {{
            white-space: nowrap !important;
            padding-left: 0.85rem !important;
            padding-right: 0.85rem !important;
        }}

        /* Active toggle button (e.g. Why store-cost switch, Explore city pill) */
        button[data-testid="stBaseButton-primary"] {{
            background-color: {SURFACE_COLOR} !important;
            color: {TEXT_COLOR} !important;
            border: 1.5px solid {NIGHT_COLOR} !important;
            font-weight: 600 !important;
        }}
        button[data-testid="stBaseButton-secondary"]:hover {{
            border-color: {NIGHT_COLOR} !important;
        }}

        /* Editorial typography */
        .zno-headline {{
            font-size: 1.95rem;
            font-weight: 600;
            line-height: 1.18;
            letter-spacing: -0.02em;
            color: {TEXT_COLOR};
            margin: 0.35rem 0 0.3rem 0;
        }}
        .zno-subline {{
            font-size: 0.95rem;
            line-height: 1.45;
            color: {MUTED_COLOR};
            margin: 0 0 0.85rem 0;
        }}
        .zno-note {{
            font-size: 0.88rem;
            line-height: 1.45;
            color: {MUTED_COLOR};
            margin: 0.35rem 0 0.6rem 0;
        }}
        .zno-alert {{
            background-color: {SURFACE_COLOR};
            border: 1px solid {BORDER_COLOR};
            border-left: 3px solid {DAY_COLOR};
            border-radius: 4px;
            padding: 0.5rem 0.85rem;
            font-size: 0.89rem;
            color: {TEXT_COLOR};
            margin: 0.35rem 0 0.65rem 0;
        }}
        .zno-alert-warn {{
            border-left-color: {NEGATIVE_COLOR};
        }}
        .zno-section-label {{
            font-size: 0.92rem;
            font-weight: 500;
            color: {MUTED_COLOR};
            margin: 0.25rem 0 0.4rem 0;
        }}
        .zno-breadcrumb {{
            font-size: 0.9rem;
            color: {MUTED_COLOR};
            margin: 0 0 0.65rem 0;
        }}

        /* Hairline tables with strict tabular numerals and NO vertical cell borders */
        table.zno-table,
        table.zno-table th,
        table.zno-table td {{
            border: none !important;
        }}
        table.zno-table {{
            width: 100%;
            border-collapse: collapse;
            font-variant-numeric: tabular-nums;
            margin-bottom: 0.75rem;
        }}
        table.zno-table th {{
            font-weight: 500;
            font-size: 0.85rem;
            color: {MUTED_COLOR};
            text-align: left;
            padding: 0.45rem 0.45rem 0.5rem 0;
            border-bottom: 1px solid {BORDER_COLOR} !important;
            white-space: nowrap;
        }}
        table.zno-table th.num,
        table.zno-table td.num {{
            text-align: right;
            padding-left: 0.65rem;
            padding-right: 0;
            white-space: nowrap;
        }}
        table.zno-table td {{
            font-size: 0.93rem;
            color: {TEXT_COLOR};
            padding: 0.55rem 0.45rem 0.55rem 0;
            border-bottom: 1px solid {BORDER_COLOR} !important;
            white-space: nowrap;
        }}
        table.zno-table tr.zno-active-row td:first-child {{
            font-weight: 600;
        }}
        table.zno-table tr.zno-active-row td {{
            background-color: {SURFACE_COLOR};
        }}
        .zno-night {{ color: {NIGHT_COLOR} !important; font-weight: 500; }}
        .zno-day {{ color: {DAY_COLOR} !important; font-weight: 500; }}
        .zno-loss {{ color: {NEGATIVE_COLOR} !important; font-weight: 600; }}
        .zno-gain {{ color: {POSITIVE_COLOR} !important; font-weight: 600; }}
        .zno-muted {{ color: {MUTED_COLOR} !important; }}

        /* Receipt card on The answer: zero vertical borders, dashed horizontal lines only */
        .zno-receipt {{
            background-color: {SURFACE_COLOR};
            border: 1px solid {BORDER_COLOR};
            border-radius: 6px;
            padding: 1.0rem 1.3rem 0.9rem 1.3rem;
            font-variant-numeric: tabular-nums;
        }}
        .zno-receipt table,
        .zno-receipt th,
        .zno-receipt td {{
            border: none !important;
            background-color: transparent !important;
        }}
        .zno-receipt table {{
            width: 100%;
            border-collapse: collapse;
            margin: 0 !important;
        }}
        .zno-receipt th {{
            font-weight: 500;
            font-size: 0.88rem;
            color: {MUTED_COLOR};
            text-align: left;
            padding: 0.1rem 0 0.55rem 0;
            border-bottom: 1px solid {BORDER_COLOR} !important;
        }}
        .zno-receipt th.num,
        .zno-receipt td.num {{
            text-align: right;
            white-space: nowrap;
            padding-left: 1rem;
        }}
        .zno-receipt td {{
            font-size: 0.94rem;
            color: {TEXT_COLOR};
            padding: 0.5rem 0;
            border-bottom: 1px dashed {BORDER_COLOR} !important;
        }}
        .zno-receipt tr.zno-receipt-total td {{
            border-top: 1px solid {BORDER_COLOR} !important;
            border-bottom: none !important;
            padding-top: 0.75rem;
            padding-bottom: 0.1rem;
            font-size: 1.2rem;
            font-weight: 600;
        }}

        /* Inline horizontal loss/gain bar in Why city table */
        .zno-bar-wrap {{
            display: inline-flex;
            align-items: center;
            justify-content: flex-end;
            gap: 0.65rem;
            width: 100%;
        }}
        .zno-bar-track {{
            display: inline-flex;
            align-items: center;
            justify-content: flex-end;
            width: 150px;
            height: 11px;
        }}
        .zno-bar-track-gain {{
            justify-content: flex-start;
        }}
        .zno-bar-fill-loss {{
            height: 11px;
            background-color: {NEGATIVE_COLOR};
            border-radius: 1px;
        }}
        .zno-bar-fill-gain {{
            height: 11px;
            background-color: {POSITIVE_COLOR};
            border-radius: 1px;
        }}
        .zno-bar-num {{
            display: inline-block;
            min-width: 62px;
            text-align: right;
        }}

        /* Compact Explore table sizing so 9 columns never scroll sideways at 1280px */
        table.zno-compact th {{
            font-size: 0.8rem;
            padding: 0.45rem 0.3rem 0.5rem 0.3rem;
        }}
        table.zno-compact td {{
            font-size: 0.86rem;
            padding: 0.55rem 0.3rem;
        }}
        table.zno-compact th:first-child,
        table.zno-compact td:first-child {{
            padding-left: 0.25rem;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Cached compact Parquet loaders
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


@st.cache_data(show_spinner=False)
def get_forecast_data() -> pd.DataFrame:
    return load_forecast_data()


@st.cache_data(show_spinner=False)
def get_forecast_backtest() -> pd.DataFrame:
    return load_forecast_backtest()


@st.cache_resource(show_spinner=False)
def get_ask_connection():
    return create_locked_ask_connection()


# ---------------------------------------------------------------------------
# State management & navigation callbacks
# ---------------------------------------------------------------------------

def _init_state() -> None:
    defaults = {
        "active_view": "The answer",
        "filter_city": "All",
        "filter_hours": "All",
        "filter_weeks": DEFAULT_WEEK_RANGE,
        "filter_exp_group": "All",
        "trend_metric": "Orders",
        "store_cost_mode": "Avoidable",
        "explore_city": CITY_ORDER[0],
        "explore_store": None,
        "explore_page": 1,
        "forecast_city": CITY_ORDER[0],
        "ask_question_input": "",
        "ask_result": None,
        "ask_api_calls": 0,
        "ask_verified_model": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _set_view(view: str) -> None:
    st.session_state["active_view"] = view


def _set_weeks(week_range: tuple[int, int]) -> None:
    st.session_state["filter_weeks"] = week_range
    st.session_state["explore_page"] = 1


def _set_store_cost_mode(mode: str) -> None:
    st.session_state["store_cost_mode"] = mode


def _set_trend_metric(metric: str) -> None:
    st.session_state["trend_metric"] = metric


def _set_explore_city(city: str) -> None:
    st.session_state["explore_city"] = city
    st.session_state["explore_store"] = None
    st.session_state["explore_page"] = 1


def _set_explore_store() -> None:
    chosen = st.session_state.get("explore_store_picker")
    if chosen:
        st.session_state["explore_store"] = chosen
        st.session_state["explore_page"] = 1


def _set_forecast_city(city: str) -> None:
    st.session_state["forecast_city"] = city


def _run_ask_preset(preset_id: str) -> None:
    con = get_ask_connection()
    st.session_state["ask_result"] = run_preset_question(con, preset_id)


def _clear_ask_result() -> None:
    st.session_state["ask_result"] = None
    st.session_state["ask_question_input"] = ""


def _reset_filters() -> None:
    st.session_state["filter_city"] = "All"
    st.session_state["filter_hours"] = "All"
    st.session_state["filter_weeks"] = DEFAULT_WEEK_RANGE
    st.session_state["filter_exp_group"] = "All"
    st.session_state["store_cost_mode"] = "Avoidable"
    st.session_state["explore_city"] = CITY_ORDER[0]
    st.session_state["explore_store"] = None
    st.session_state["explore_page"] = 1


# ---------------------------------------------------------------------------
# Top bar & single horizontal filter row
# ---------------------------------------------------------------------------

def _render_top_bar() -> str:
    active_view = st.session_state["active_view"]
    if active_view not in VIEW_OPTIONS:
        active_view = "The answer"
        st.session_state["active_view"] = active_view

    st.markdown('<div class="zno-brand">Zippto Night Owl</div>', unsafe_allow_html=True)

    nav_specs = [
        ("The answer", "nav_the_answer"),
        ("Why", "nav_why"),
        ("Free delivery", "nav_free_delivery"),
        ("Explore", "nav_explore"),
        ("Forecast", "nav_forecast"),
        ("Ask", "nav_ask"),
    ]
    with st.container(key="zno_nav_bar", horizontal=True, wrap=True, gap="medium"):
        for label, key in nav_specs:
            btn_type = "primary" if active_view == label else "tertiary"
            st.button(
                label,
                key=key,
                type=btn_type,
                on_click=_set_view,
                args=(label,),
                width="content",
            )

    return active_view


def _render_filter_row() -> dict[str, object]:
    cur_weeks = st.session_state.get("filter_weeks", DEFAULT_WEEK_RANGE)
    pill_label = week_range_pill_label(int(cur_weeks[0]), int(cur_weeks[1]))

    with st.container(
        key="zno_filter_bar",
        horizontal=True,
        wrap=True,
        gap="small",
        vertical_alignment="center",
    ):
        city_val = st.selectbox(
            "City",
            options=["All"] + CITY_ORDER,
            format_func=lambda c: f"City: {c}",
            label_visibility="collapsed",
            key="filter_city",
            width=185,
        )

        hours_val = st.selectbox(
            "Hours",
            options=HOURS_FILTER_OPTIONS,
            format_func=lambda h: HOURS_FILTER_LABELS[h],
            label_visibility="collapsed",
            key="filter_hours",
            width=225,
        )

        with st.popover(pill_label, width="content"):
            p1, p2, p3 = st.columns(3)
            p1.button(
                "Weeks 9–16",
                key="preset_post",
                on_click=_set_weeks,
                args=((9, 16),),
                width="stretch",
            )
            p2.button(
                "Weeks 1–8",
                key="preset_pre",
                on_click=_set_weeks,
                args=((1, 8),),
                width="stretch",
            )
            p3.button(
                "All (1–16)",
                key="preset_all",
                on_click=_set_weeks,
                args=((1, 16),),
                width="stretch",
            )
            week_range = st.slider(
                "Week range (Launch = Week 9)",
                min_value=MIN_WEEK,
                max_value=MAX_WEEK,
                step=1,
                key="filter_weeks",
            )
            st.caption(week_range_date_label(int(week_range[0]), int(week_range[1])))

        exp_group = st.selectbox(
            "Group",
            options=EXP_GROUP_OPTIONS,
            format_func=lambda g: f"Group: {EXP_GROUP_LABELS[g]}",
            label_visibility="collapsed",
            key="filter_exp_group",
            width=205,
        )

        st.button(
            "Reset",
            type="tertiary",
            on_click=_reset_filters,
            key="btn_reset_filters",
            width="content",
        )

    cities = list(CITY_ORDER) if city_val == "All" else [str(city_val)]
    hour_bands = hours_option_to_bands(str(hours_val))
    w_tuple = (int(week_range[0]), int(week_range[1]))
    return {
        "city_val": str(city_val),
        "cities": cities,
        "hours_val": str(hours_val),
        "hour_bands": hour_bands,
        "week_range": w_tuple,
        "exp_group": str(exp_group),
    }


def _render_guardrails(
    *,
    week_range: tuple[int, int],
    exp_group: str,
    small_sample: bool,
    has_night: bool,
    show_single_group_note: bool = False,
) -> None:
    if week_range[0] < LAUNCH_WEEK:
        st.markdown(
            '<div class="zno-alert">'
            "Weeks 1–8 are pre-launch (before 28 Sep 2026). Experiment group labels in "
            "pre-launch weeks are retrospective and reflect future assignment only."
            "</div>",
            unsafe_allow_html=True,
        )
    if show_single_group_note and exp_group != "All" and has_night:
        st.markdown(
            '<div class="zno-alert">'
            "One experiment group is selected: after-store numbers include pre-allocated "
            "fixed store cost shared across both arms. Open Free delivery for the waiver effect."
            "</div>",
            unsafe_allow_html=True,
        )
    if small_sample:
        st.markdown(
            '<div class="zno-alert zno-alert-warn">'
            f"Small sample: fewer than {SMALL_SAMPLE_THRESHOLD} orders in this selection. "
            "Treat averages and rates with caution."
            "</div>",
            unsafe_allow_html=True,
        )


def _render_headline(headline: str, subline: str = "") -> None:
    st.markdown(f'<h1 class="zno-headline">{escape(headline)}</h1>', unsafe_allow_html=True)
    if subline:
        st.markdown(f'<p class="zno-subline">{escape(subline)}</p>', unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# View 1: The answer (Mockup 1)
# ---------------------------------------------------------------------------

def _render_receipt_html(receipt: dict[str, dict[str, float] | None]) -> str:
    n = receipt["night"]
    d = receipt["day"]

    def _cell(bucket: dict[str, float] | None, key: str, signed: bool = True) -> str:
        if bucket is None:
            return "-"
        return fmt_receipt_num(bucket[key], signed=signed)

    def _store_cls(bucket: dict[str, float] | None) -> str:
        if bucket is not None and bucket["night_store_cost"] < 0:
            return "num zno-loss"
        return "num"

    def _total_cls(bucket: dict[str, float] | None) -> str:
        if bucket is None:
            return "num zno-muted"
        return "num zno-loss" if bucket["left_over"] < 0 else "num zno-gain"

    rows_html = [
        ("Order value", _cell(n, "order_value", False), _cell(d, "order_value", False), "num", "num"),
        ("Discount", _cell(n, "discount", True), _cell(d, "discount", True), "num", "num"),
        ("Cost of goods", _cell(n, "cost_of_goods", True), _cell(d, "cost_of_goods", True), "num", "num"),
        ("Delivery fee", _cell(n, "delivery_fee", True), _cell(d, "delivery_fee", True), "num", "num"),
        ("Rider", _cell(n, "rider", True), _cell(d, "rider", True), "num", "num"),
        ("Packaging", _cell(n, "packaging", True), _cell(d, "packaging", True), "num", "num"),
        (
            "Night store cost",
            _cell(n, "night_store_cost", True),
            _cell(d, "night_store_cost", True),
            _store_cls(n),
            _store_cls(d),
        ),
    ]

    body = "".join(
        f'<tr><td>{escape(lbl)}</td><td class="{nc}">{escape(nv)}</td>'
        f'<td class="{dc}">{escape(dv)}</td></tr>'
        for lbl, nv, dv, nc, dc in rows_html
    )
    total_row = (
        f'<tr class="zno-receipt-total">'
        f'<td>Left over</td>'
        f'<td class="{_total_cls(n)}">{escape(_cell(n, "left_over", True))}</td>'
        f'<td class="{_total_cls(d)}">{escape(_cell(d, "left_over", True))}</td>'
        f"</tr>"
    )
    return (
        '<div class="zno-receipt">'
        "<table>"
        "<thead><tr>"
        "<th>One average order, ₹</th>"
        '<th class="num zno-night">Night</th>'
        '<th class="num zno-day">Day</th>'
        "</tr></thead>"
        f"<tbody>{body}{total_row}</tbody>"
        "</table>"
        "</div>"
    )


def render_the_answer(df_filtered: pd.DataFrame, filters: dict[str, object]) -> None:
    metrics = compute_overview_metrics(df_filtered)
    headline, subline = build_answer_headline(metrics)

    if metrics["total_orders"] == 0:
        _render_headline(headline, subline)
        st.markdown(
            '<div class="zno-alert">'
            "No delivered orders match the current selection. Change or reset the filters above."
            "</div>",
            unsafe_allow_html=True,
        )
        return

    _render_guardrails(
        week_range=filters["week_range"],
        exp_group=filters["exp_group"],
        small_sample=metrics["small_sample"],
        has_night=metrics["night"] is not None,
        show_single_group_note=True,
    )

    col_left, col_right = st.columns([1.05, 1.0], gap="large")

    with col_left:
        _render_headline(headline, subline)
        n = metrics["night"]
        d = metrics["day"]
        w_start, w_end = filters["week_range"]
        tbl_title = period_table_label(w_start, w_end)

        summary_rows = [
            ("Orders", fmt_int(n["orders"]) if n else "-", fmt_int(d["orders"]) if d else "-"),
            ("GMV", fmt_inr_compact(n["gross_gmv"]) if n else "-", fmt_inr_compact(d["gross_gmv"]) if d else "-"),
            ("Average order value", fmt_inr(n["aov"]) if n else "-", fmt_inr(d["aov"]) if d else "-"),
            ("Repeat rate", fmt_pct_1(n["repeat_rate_pct"]) if n else "-", fmt_pct_1(d["repeat_rate_pct"]) if d else "-"),
            ("On-time", fmt_pct_1(n["on_time_pct"]) if n else "-", fmt_pct_1(d["on_time_pct"]) if d else "-"),
        ]
        rows_html = "".join(
            f'<tr><td>{escape(lbl)}</td><td class="num">{escape(nv)}</td>'
            f'<td class="num">{escape(dv)}</td></tr>'
            for lbl, nv, dv in summary_rows
        )
        st.markdown(
            f'<table class="zno-table">'
            f"<thead><tr>"
            f"<th>{escape(tbl_title)}</th>"
            f'<th class="num zno-night">Night</th>'
            f'<th class="num zno-day">Day</th>'
            f"</tr></thead>"
            f"<tbody>{rows_html}</tbody>"
            f"</table>",
            unsafe_allow_html=True,
        )

        why_btn_label = (
            "See why nights lose"
            if (n is not None and n["contribution_per_order"] < 0)
            else ("See why nights earn" if n is not None else "See unit economics")
        )
        with st.container(horizontal=True, wrap=True, gap="small"):
            st.button(
                why_btn_label,
                key="cta_to_why",
                on_click=_set_view,
                args=("Why",),
                width="content",
            )
            st.button(
                "Did free delivery help?",
                key="cta_to_free_delivery",
                on_click=_set_view,
                args=("Free delivery",),
                width="content",
            )

    with col_right:
        receipt = compute_receipt_comparison(df_filtered)
        st.markdown(_render_receipt_html(receipt), unsafe_allow_html=True)

    with st.expander("Weekly trend", expanded=False):
        with st.container(horizontal=True, wrap=True, gap="small"):
            cur_tm = st.session_state["trend_metric"]
            st.button(
                "Orders",
                key="btn_trend_orders",
                type="primary" if cur_tm == "Orders" else "secondary",
                on_click=_set_trend_metric,
                args=("Orders",),
                width="content",
            )
            st.button(
                "Left over per order",
                key="btn_trend_contrib",
                type="primary" if cur_tm != "Orders" else "secondary",
                on_click=_set_trend_metric,
                args=("Left over per order",),
                width="content",
            )
        weekly_df = compute_weekly_trend(df_filtered, filters["week_range"])
        st.plotly_chart(
            make_weekly_trend_figure(weekly_df, cur_tm, filters["week_range"]),
            theme=None,
            width="stretch",
        )


# ---------------------------------------------------------------------------
# View 2: Why (Mockup 3)
# ---------------------------------------------------------------------------

def render_why(df_filtered: pd.DataFrame, filters: dict[str, object]) -> None:
    store_cost_mode = st.session_state["store_cost_mode"]
    why_data = compute_why_city_table(df_filtered, store_cost_mode)
    headline, subline = build_why_headline(why_data, df_filtered, store_cost_mode)

    _render_headline(headline, subline)

    if df_filtered.empty:
        st.markdown(
            '<div class="zno-alert">'
            "No delivered orders match the current selection. Change or reset the filters above."
            "</div>",
            unsafe_allow_html=True,
        )
        return

    has_night = bool(df_filtered["is_night"].any())
    has_post_night = bool((df_filtered["is_night"] & df_filtered["since_launch"]).any())
    _render_guardrails(
        week_range=filters["week_range"],
        exp_group=filters["exp_group"],
        small_sample=len(df_filtered) < SMALL_SAMPLE_THRESHOLD,
        has_night=has_night,
        show_single_group_note=(store_cost_mode == "Avoidable"),
    )

    # Inline "Count night store cost?" switch (Yes / No buttons, never wraps/truncates)
    with st.container(horizontal=True, wrap=True, gap="small", vertical_alignment="center"):
        st.markdown(
            '<div class="zno-section-label" style="margin:0 0.35rem 0 0;">Count night store cost?</div>',
            unsafe_allow_html=True,
        )
        st.button(
            "Yes, it can be avoided",
            key="btn_store_cost_avoidable",
            type="primary" if store_cost_mode == "Avoidable" else "secondary",
            on_click=_set_store_cost_mode,
            args=("Avoidable",),
            width="content",
        )
        st.button(
            "No, it is fixed",
            key="btn_store_cost_fixed",
            type="primary" if store_cost_mode == "Fixed" else "secondary",
            on_click=_set_store_cost_mode,
            args=("Fixed",),
            width="content",
        )

    # City table with inline proportional loss/gain bar and Orders per store-night
    tbl = why_data["table"]
    show_sn_col = (
        why_data["is_night_focus"]
        and has_post_night
        and filters["exp_group"] == "All"
    )
    val_col_header = (
        "Left over per night order, ₹"
        if why_data["is_night_focus"]
        else "Left over per order, ₹"
    )

    max_abs = float(np.nanmax(np.abs(tbl["contribution_per_order"].to_numpy(dtype=float)))) if not tbl.empty else 1.0
    max_abs = max(max_abs, 1.0)

    body_rows = []
    for _, r in tbl.iterrows():
        val = float(r["contribution_per_order"])
        pct_w = max(2.0, min(100.0, 100.0 * abs(val) / max_abs))
        num_str = fmt_receipt_num(val, signed=(val > 0))
        if val < 0:
            bar_html = (
                f'<div class="zno-bar-wrap">'
                f'<span class="zno-bar-track">'
                f'<span class="zno-bar-fill-loss" style="width:{pct_w:.1f}%;"></span>'
                f"</span>"
                f'<span class="zno-bar-num">{escape(num_str)}</span>'
                f"</div>"
            )
        else:
            bar_html = (
                f'<div class="zno-bar-wrap">'
                f'<span class="zno-bar-track zno-bar-track-gain">'
                f'<span class="zno-bar-fill-gain" style="width:{pct_w:.1f}%;"></span>'
                f"</span>"
                f'<span class="zno-bar-num">{escape(num_str)}</span>'
                f"</div>"
            )
        sn_cell = (
            f'<td class="num">{fmt_int(r["orders_per_store_night"])}</td>'
            if show_sn_col
            else ""
        )
        body_rows.append(
            f'<tr><td>{escape(str(r["city"]))}</td>'
            f'<td class="num">{bar_html}</td>'
            f"{sn_cell}</tr>"
        )

    sn_header = '<th class="num">Orders per store-night</th>' if show_sn_col else ""
    st.markdown(
        f'<table class="zno-table">'
        f"<thead><tr>"
        f"<th>City</th>"
        f'<th class="num">{escape(val_col_header)}</th>'
        f"{sn_header}"
        f"</tr></thead>"
        f'<tbody>{"".join(body_rows)}</tbody>'
        f"</table>",
        unsafe_allow_html=True,
    )

    # Break-even note: shown ONLY when Group == All and post-launch Night orders exist
    if show_sn_col and pd.notna(why_data["overall_breakeven"]):
        be_rounded = int(round(why_data["overall_breakeven"]))
        st.markdown(
            f'<p class="zno-note">A store needs about {be_rounded} orders a night '
            "to break even at the fees charged.</p>",
            unsafe_allow_html=True,
        )
    elif filters["exp_group"] != "All":
        st.markdown(
            '<p class="zno-note">'
            "Break-even orders per store-night requires Group = All users because the "
            "₹2,300 store-night cost is shared across both arms. Open Free delivery for the waiver effect."
            "</p>",
            unsafe_allow_html=True,
        )
    elif not has_post_night:
        st.markdown(
            '<p class="zno-note">'
            "Break-even orders per store-night applies to post-launch night orders (Weeks 9–16, 00:00–04:00)."
            "</p>",
            unsafe_allow_html=True,
        )

    # Two closed expanders: stores and hour bands
    store_be = (
        compute_store_breakeven_table(df_filtered, store_cost_mode)
        if show_sn_col
        else pd.DataFrame()
    )
    store_label = (
        f"Show all {len(store_be)} stores"
        if not store_be.empty
        else "Show night stores"
    )

    exp_c1, exp_c2 = st.columns(2, gap="medium")
    with exp_c1:
        with st.expander(store_label, expanded=False):
            if not show_sn_col:
                st.markdown(
                    '<p class="zno-note">'
                    "Store-level break-even is shown only when Group = All users and post-launch "
                    "night orders are selected."
                    "</p>",
                    unsafe_allow_html=True,
                )
            else:
                s_rows = "".join(
                    f"<tr>"
                    f"<td>{escape(str(r['store_id']))}</td>"
                    f"<td>{escape(str(r['city']))}</td>"
                    f'<td class="num">{r["orders_per_store_night"]:.1f}</td>'
                    f'<td class="num">{r["breakeven_orders_per_store_night"]:.1f}</td>'
                    f'<td class="num {("zno-loss" if r["contribution_per_order"] < 0 else "zno-gain")}">'
                    f'{escape(fmt_inr(r["contribution_per_order"], signed=True))}</td>'
                    f"</tr>"
                    for _, r in store_be.iterrows()
                )
                st.markdown(
                    '<table class="zno-table zno-compact">'
                    "<thead><tr>"
                    "<th>Store</th><th>City</th>"
                    '<th class="num">Orders / night</th>'
                    '<th class="num">Break-even</th>'
                    '<th class="num">Left over</th>'
                    "</tr></thead>"
                    f"<tbody>{s_rows}</tbody></table>",
                    unsafe_allow_html=True,
                )

    with exp_c2:
        with st.expander("Show by hour band", expanded=False):
            val_pivot, cnt_pivot = compute_city_hour_heatmap(
                df_filtered,
                store_cost_mode=store_cost_mode,
                cities=filters["cities"],
                hour_bands=filters["hour_bands"],
            )
            st.plotly_chart(
                make_city_hour_heatmap_figure(val_pivot, cnt_pivot),
                theme=None,
                width="stretch",
            )


# ---------------------------------------------------------------------------
# View 3: Free delivery (Mockup 2)
# ---------------------------------------------------------------------------

def render_free_delivery(orders_core: pd.DataFrame, filters: dict[str, object]) -> None:
    assigned_df = get_experiment_assigned()
    bootstrap_df = get_experiment_bootstrap()
    exp = compute_experiment_slice(
        orders_core,
        assigned_df,
        bootstrap_df,
        cities=filters["cities"],
        week_range=filters["week_range"],
    )
    summary = compute_free_delivery_summary(
        exp, orders_core, assigned_df, filters["cities"]
    )

    _render_headline(summary["headline"])

    if exp["status"] == "no_post_launch":
        st.markdown(
            '<div class="zno-alert">'
            "The free-delivery test started in week 9 (28 Sep 2026). "
            "Move the week filter into weeks 9–16 to see experiment results."
            "</div>",
            unsafe_allow_html=True,
        )
        return
    if exp["status"] != "ok":
        st.markdown(
            '<div class="zno-alert">'
            "No post-launch night orders match this city and week selection."
            "</div>",
            unsafe_allow_html=True,
        )
        return

    if exp["pre_excluded"]:
        st.markdown(
            '<div class="zno-alert">'
            f"Pre-launch weeks 1–8 are excluded here; showing post-launch weeks "
            f"{exp['eff_weeks'][0]}–{exp['eff_weeks'][1]}."
            "</div>",
            unsafe_allow_html=True,
        )
    if exp["small_sample"]:
        st.markdown(
            '<div class="zno-alert zno-alert-warn">'
            f"Small sample: fewer than {SMALL_SAMPLE_THRESHOLD} night orders in this slice."
            "</div>",
            unsafe_allow_html=True,
        )

    col_left, col_right = st.columns([1.22, 1.0], gap="large")

    with col_left:
        st.markdown(
            '<div class="zno-section-label">Extra night orders from free delivery, by week</div>',
            unsafe_allow_html=True,
        )
        st.plotly_chart(
            make_weekly_lift_bar_figure(exp["weekly_lift"]),
            theme=None,
            width="stretch",
        )
        st.markdown(
            '<p class="zno-note" style="margin-top:-0.4rem;">'
            "Thin vertical lines show 95% confidence intervals around each week's lift.<br>"
            "City and week apply here. Hours and group do not."
            "</p>",
            unsafe_allow_html=True,
        )

        with st.expander("Show full statistics", expanded=False):
            arm_rows_html = []
            for _, r in exp["arm_table"].iterrows():
                u = r["unit"]
                if u == "pct":
                    f_s = fmt_pct_1(100.0 * r["free_mean"])
                    c_s = fmt_pct_1(100.0 * r["control_mean"])
                    d_s = f"{100.0 * r['diff']:+.1f} pp"
                    ci_s = f"[{100.0 * r['ci_low']:+.1f}, {100.0 * r['ci_high']:+.1f}] pp"
                elif u == "orders":
                    f_s = f"{r['free_mean']:.4f}"
                    c_s = f"{r['control_mean']:.4f}"
                    d_s = f"{r['diff']:+.4f}"
                    ci_s = f"[{r['ci_low']:+.4f}, {r['ci_high']:+.4f}]"
                else:
                    f_s = fmt_inr(r["free_mean"])
                    c_s = fmt_inr(r["control_mean"])
                    d_s = fmt_inr(r["diff"], signed=True)
                    ci_s = f"[{fmt_inr(r['ci_low'], signed=True)}, {fmt_inr(r['ci_high'], signed=True)}]"

                arm_rows_html.append(
                    f"<tr>"
                    f"<td>{escape(str(r['metric']))}</td>"
                    f'<td class="num">{escape(f_s)}</td>'
                    f'<td class="num">{escape(c_s)}</td>'
                    f'<td class="num">{escape(d_s)}</td>'
                    f'<td class="num">{escape(ci_s)}</td>'
                    f'<td class="num">{escape(fmt_p_value(r["p_value"]))}</td>'
                    f"</tr>"
                )
            st.markdown(
                '<table class="zno-table zno-compact">'
                "<thead><tr>"
                "<th>Metric</th>"
                '<th class="num">Free (₹0)</th>'
                '<th class="num">Paid (₹25)</th>'
                '<th class="num">Diff</th>'
                '<th class="num">95% CI</th>'
                '<th class="num">p-value</th>'
                "</tr></thead>"
                f'<tbody>{"".join(arm_rows_html)}</tbody></table>',
                unsafe_allow_html=True,
            )
            st.markdown(
                f'<p class="zno-note">'
                f"Intention-to-treat across {exp['n_assigned_total']:,} assigned users "
                f"({exp['n_free']:,} free, {exp['n_control']:,} paid). "
                f"Ratio metrics use: {escape(exp['ratio_method_label'])}."
                "</p>",
                unsafe_allow_html=True,
            )

            w = exp["waiver"]
            w_rows = [
                ("(a) Fees given up on baseline orders", fmt_inr(w["inframarginal_fees_given_up_a_inr"], signed=True)),
                ("(b) Pre-store margin from extra orders", fmt_inr(w["incremental_orders_contrib_b_inr"], signed=True)),
                ("(mix) Non-fee per-order mix residual", fmt_inr(w["non_fee_mix_residual_inr"], signed=True)),
                ("(c) Net before-store effect (95% CI)", f"{fmt_inr(w['net_contrib_effect_c_inr'], signed=True)} [{fmt_inr(w['net_contrib_ci_low_inr'], signed=True)}, {fmt_inr(w['net_contrib_ci_high_inr'], signed=True)}]"),
                ("Nominal waived fees (all free orders × ₹25)", fmt_inr(w["total_nominal_waived_fees_inr"])),
            ]
            w_html = "".join(
                f'<tr><td>{escape(lbl)}</td><td class="num">{escape(val)}</td></tr>'
                for lbl, val in w_rows
            )
            st.markdown(
                '<div class="zno-section-label">Waiver breakdown (free-delivery arm)</div>'
                '<table class="zno-table zno-compact">'
                f"<tbody>{w_html}</tbody></table>",
                unsafe_allow_html=True,
            )

    with col_right:
        plain_rows = "".join(
            f'<tr><td>{escape(r["label"])}</td><td class="num">{escape(r["value"])}</td></tr>'
            for r in summary["rows"]
        )
        st.markdown(
            '<table class="zno-table">'
            '<thead><tr><th>Free vs paid (₹25)</th><th class="num"></th></tr></thead>'
            f"<tbody>{plain_rows}</tbody>"
            "</table>",
            unsafe_allow_html=True,
        )
        if summary["decay_caption"]:
            st.markdown(
                f'<p class="zno-note">{escape(summary["decay_caption"])}</p>',
                unsafe_allow_html=True,
            )


# ---------------------------------------------------------------------------
# View 4: Explore (Mockup 4: Cities -> Stores -> One store's orders)
# ---------------------------------------------------------------------------

def render_explore(df_core_filtered: pd.DataFrame, filters: dict[str, object]) -> None:
    headline = build_explore_headline(df_core_filtered)
    _render_headline(headline)

    if df_core_filtered.empty:
        st.markdown(
            '<div class="zno-alert">'
            "No delivered orders match the current selection. Change or reset the filters above."
            "</div>",
            unsafe_allow_html=True,
        )
        return

    _render_guardrails(
        week_range=filters["week_range"],
        exp_group=filters["exp_group"],
        small_sample=len(df_core_filtered) < SMALL_SAMPLE_THRESHOLD,
        has_night=bool(df_core_filtered["is_night"].any()),
        show_single_group_note=False,
    )

    city_tbl = compute_drilldown_city_table(df_core_filtered)
    available_cities = city_tbl["city"].astype(str).tolist()
    if st.session_state.get("explore_city") not in available_cities:
        st.session_state["explore_city"] = available_cities[0]
        st.session_state["explore_store"] = None
        st.session_state["explore_page"] = 1

    active_city = str(st.session_state["explore_city"])
    active_store = st.session_state.get("explore_store")

    # Breadcrumb
    crumbs = ["All cities", active_city]
    if active_store is not None:
        crumbs.append(str(active_store))
    st.markdown(
        f'<div class="zno-breadcrumb">{escape(" › ".join(crumbs))}</div>',
        unsafe_allow_html=True,
    )

    # Level 1: City table (all required metrics, compact so zero sideways scroll at 1280px)
    city_rows = []
    for _, r in city_tbl.iterrows():
        c_name = str(r["city"])
        row_cls = ' class="zno-active-row"' if c_name == active_city else ""
        night_po = r["night_contribution_per_order"]
        night_str = fmt_inr(night_po, signed=True) if pd.notna(night_po) else "-"
        city_rows.append(
            f"<tr{row_cls}>"
            f"<td>{escape(c_name)}</td>"
            f'<td class="num">{fmt_int(r["orders"])}</td>'
            f'<td class="num">{escape(fmt_inr_compact(r["gross_gmv"]))}</td>'
            f'<td class="num">{escape(fmt_inr_compact(r["net_gmv"]))}</td>'
            f'<td class="num">{escape(fmt_inr(r["aov"]))}</td>'
            f'<td class="num">{escape(fmt_inr(r["contribution_per_order"]))}</td>'
            f'<td class="num">{escape(night_str)}</td>'
            f'<td class="num">{escape(fmt_pct_1(r["repeat_rate_pct"]))}</td>'
            f'<td class="num">{escape(fmt_pct_1(r["on_time_pct"]))}</td>'
            f"</tr>"
        )
    st.markdown(
        '<table class="zno-table zno-compact">'
        "<thead><tr>"
        "<th>City</th>"
        '<th class="num">Orders</th>'
        '<th class="num">GMV</th>'
        '<th class="num">Net GMV</th>'
        '<th class="num">AOV</th>'
        '<th class="num">Left over / order</th>'
        '<th class="num">Left over / night</th>'
        '<th class="num">Repeat</th>'
        '<th class="num">On-time</th>'
        "</tr></thead>"
        f'<tbody>{"".join(city_rows)}</tbody>'
        "</table>",
        unsafe_allow_html=True,
    )

    # Compact 1-click city switcher directly below the city table
    if len(available_cities) > 1:
        with st.container(horizontal=True, wrap=True, gap="small", vertical_alignment="center"):
            st.markdown(
                '<div class="zno-section-label" style="margin:0 0.35rem 0 0;">Inspect city</div>',
                unsafe_allow_html=True,
            )
            for c_name in available_cities:
                st.button(
                    c_name,
                    key=f"btn_explore_city_{c_name}",
                    type="primary" if c_name == active_city else "secondary",
                    on_click=_set_explore_city,
                    args=(c_name,),
                    width="content",
                )

    # Level 2: Store table for active_city
    store_tbl = compute_drilldown_store_table(df_core_filtered, active_city)
    available_stores = store_tbl["store_id"].astype(str).tolist()
    if active_store is not None and active_store not in available_stores:
        st.session_state["explore_store"] = None
        active_store = None
        st.session_state["explore_page"] = 1

    store_rows = []
    for _, r in store_tbl.iterrows():
        s_id = str(r["store_id"])
        row_cls = ' class="zno-active-row"' if s_id == active_store else ""
        night_po = r["night_contribution_per_order"]
        night_str = fmt_inr(night_po, signed=True) if pd.notna(night_po) else "-"
        store_rows.append(
            f"<tr{row_cls}>"
            f"<td>{escape(s_id)}</td>"
            f'<td class="num">{fmt_int(r["orders"])}</td>'
            f'<td class="num">{escape(fmt_inr_compact(r["gross_gmv"]))}</td>'
            f'<td class="num">{escape(fmt_inr(r["aov"]))}</td>'
            f'<td class="num">{escape(fmt_inr(r["contribution_per_order"]))}</td>'
            f'<td class="num">{escape(night_str)}</td>'
            f'<td class="num">{escape(fmt_pct_1(r["repeat_rate_pct"]))}</td>'
            f'<td class="num">{escape(fmt_pct_1(r["on_time_pct"]))}</td>'
            f"</tr>"
        )
    st.markdown(
        '<table class="zno-table zno-compact">'
        "<thead><tr>"
        f"<th>Store in {escape(active_city)}</th>"
        '<th class="num">Orders</th>'
        '<th class="num">GMV</th>'
        '<th class="num">AOV</th>'
        '<th class="num">Left over / order</th>'
        '<th class="num">Left over / night</th>'
        '<th class="num">Repeat</th>'
        '<th class="num">On-time</th>'
        "</tr></thead>"
        f'<tbody>{"".join(store_rows)}</tbody>'
        "</table>",
        unsafe_allow_html=True,
    )
    st.markdown(
        '<p class="zno-note" style="margin-top:-0.5rem;">'
        "Store repeat rate counts customers with 2+ orders within that store."
        "</p>",
        unsafe_allow_html=True,
    )

    # Compact store picker + View orders action
    s_pick_col, s_btn_col, _ = st.columns([1.45, 0.9, 3.2], vertical_alignment="bottom")
    with s_pick_col:
        default_idx = (
            available_stores.index(active_store)
            if active_store in available_stores
            else 0
        )
        chosen_store = st.selectbox(
            f"Choose a store in {active_city}",
            options=available_stores,
            index=default_idx,
            key="explore_store_picker",
        )
    with s_btn_col:
        st.button(
            "View orders",
            key="btn_view_store_orders",
            on_click=_set_explore_store,
            width="stretch",
        )

    if active_store is None:
        st.markdown(
            '<p class="zno-note">Orders appear after you choose a store.</p>',
            unsafe_allow_html=True,
        )
        return

    # Level 3: One store's orders (paginated, plain column names, lazy CSV download)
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
        selected_city=active_city,
        selected_store=str(active_store),
        page=1,
        page_size=PAGE_SIZE,
    )
    if st.session_state.get("explore_page", 1) > total_pages:
        st.session_state["explore_page"] = 1

    st.markdown(
        f'<div class="zno-section-label">Orders in {escape(str(active_store))} ({escape(active_city)})</div>',
        unsafe_allow_html=True,
    )
    c_pg, c_dl, _ = st.columns([1.1, 1.35, 3.0], vertical_alignment="bottom")
    with c_pg:
        page_num = int(
            st.number_input(
                f"Page (1–{total_pages})",
                min_value=1,
                max_value=total_pages,
                step=1,
                key="explore_page",
            )
        )
    page_df, full_slice, total_rows, total_pages = paginate_orders(
        orders_dd_filtered,
        selected_city=active_city,
        selected_store=str(active_store),
        page=page_num,
        page_size=PAGE_SIZE,
    )
    with c_dl:
        dl_name = f"zippto_{active_city.lower()}_{str(active_store).lower()}_orders.csv"
        st.download_button(
            label=f"Download CSV ({total_rows:,} rows)",
            data=lambda: full_slice.to_csv(index=False).encode("utf-8"),
            file_name=dl_name,
            mime="text/csv",
            key="btn_download_orders_csv",
            width="stretch",
        )

    if total_rows < SMALL_SAMPLE_THRESHOLD:
        st.markdown(
            '<div class="zno-alert zno-alert-warn">'
            f"Small sample: fewer than {SMALL_SAMPLE_THRESHOLD} orders in this store slice."
            "</div>",
            unsafe_allow_html=True,
        )

    start_idx = (page_num - 1) * PAGE_SIZE + 1 if total_rows > 0 else 0
    end_idx = min(page_num * PAGE_SIZE, total_rows)
    st.markdown(
        f'<p class="zno-note">Showing orders {start_idx:,}–{end_idx:,} of {total_rows:,} '
        f"(page {page_num} of {total_pages}, newest first).</p>",
        unsafe_allow_html=True,
    )

    display_orders = pd.DataFrame(
        {
            "Order": page_df["order_id"].astype(str),
            "Time (IST)": pd.to_datetime(page_df["created_at_ist"]).dt.strftime("%d %b %H:%M"),
            "Hours": page_df["hour_band"].astype(str),
            "Group": page_df["experiment_group"].astype(str).map(EXP_GROUP_LABELS),
            "Order value (₹)": page_df["gmv"].round(2),
            "Fee (₹)": page_df["delivery_fee"].round(2),
            "Rider (₹)": page_df["rider_cost"].round(2),
            "Store cost (₹)": page_df["night_store_cost"].round(2),
            "Left over (₹)": page_df["contribution"].round(2),
            "On-time": page_df["is_on_time"].map({True: "Yes", False: "No"}),
            "Refund (₹)": page_df["refund_amount"].round(2),
        }
    )
    st.dataframe(display_orders, width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# View 5: Forecast (28-day precomputed night demand forecast by city)
# ---------------------------------------------------------------------------

def render_forecast() -> None:
    forecast_df = get_forecast_data()
    backtest_df = get_forecast_backtest()

    available_cities = [
        c for c in CITY_ORDER if c in set(forecast_df["city"].astype(str).unique())
    ]
    if not available_cities:
        _render_headline("No forecast data available.")
        st.markdown(
            '<div class="zno-alert">'
            "Run scripts/run_pipeline.py to precompute forecast.parquet and forecast_backtest.parquet."
            "</div>",
            unsafe_allow_html=True,
        )
        return

    if st.session_state.get("forecast_city") not in available_cities:
        st.session_state["forecast_city"] = available_cities[0]
    active_city = str(st.session_state["forecast_city"])

    headline, subline = build_forecast_headline(forecast_df, backtest_df, active_city)
    _render_headline(headline, subline)

    st.markdown(
        '<p class="zno-note">'
        "Global filters do not apply here. Forecast is precomputed from all 56 post-launch "
        "days (28 Sep – 22 Nov 2026) of delivered night orders assuming current fees and stores."
        "</p>",
        unsafe_allow_html=True,
    )

    with st.container(
        key="zno_forecast_cities",
        horizontal=True,
        wrap=True,
        gap="small",
        vertical_alignment="center",
    ):
        st.markdown(
            '<div class="zno-section-label" style="margin:0 0.35rem 0 0;">City</div>',
            unsafe_allow_html=True,
        )
        for c_name in available_cities:
            st.button(
                c_name,
                key=f"btn_forecast_city_{c_name}",
                type="primary" if c_name == active_city else "secondary",
                on_click=_set_forecast_city,
                args=(c_name,),
                width="content",
            )

    st.plotly_chart(
        make_forecast_figure(forecast_df, active_city),
        theme=None,
        width="stretch",
    )

    # Weekly point totals for active_city (no summed intervals)
    city_fc = forecast_df[
        (forecast_df["city"] == active_city) & (forecast_df["kind"] == "forecast")
    ].sort_values("date")
    if not city_fc.empty:
        wk_rows_html = []
        for idx in range(0, len(city_fc), 7):
            chunk = city_fc.iloc[idx : idx + 7]
            wk_num = 17 + idx // 7
            d_start = pd.Timestamp(chunk["date"].iloc[0]).strftime("%d %b")
            d_end = pd.Timestamp(chunk["date"].iloc[-1]).strftime("%d %b %Y")
            pt_total = float(chunk["value"].sum())
            mean_day = float(chunk["value"].mean())
            wk_rows_html.append(
                f"<tr>"
                f"<td>Week {wk_num} ({escape(d_start)} – {escape(d_end)})</td>"
                f'<td class="num">{mean_day:.1f}</td>'
                f'<td class="num">{pt_total:,.0f}</td>'
                f"</tr>"
            )
        st.markdown(
            '<div class="zno-section-label">4-week point totals (daily 95% intervals are shown above and in the daily table)</div>'
            '<table class="zno-table zno-compact">'
            "<thead><tr>"
            "<th>Forecast week</th>"
            '<th class="num">Mean / day</th>'
            '<th class="num">Weekly point total</th>'
            "</tr></thead>"
            f'<tbody>{"".join(wk_rows_html)}</tbody>'
            "</table>",
            unsafe_allow_html=True,
        )

    # 14-day holdout backtest comparison table (all cities + pooled)
    if not backtest_df.empty:
        h_start = pd.Timestamp(backtest_df["holdout_start"].iloc[0]).strftime("%d %b")
        h_end = pd.Timestamp(backtest_df["holdout_end"].iloc[0]).strftime("%d %b %Y")
        bt_rows_html = []
        for _, r in backtest_df.iterrows():
            is_sel = bool(r["is_selected"])
            is_all = str(r["city"]) == "All cities"
            row_cls = ' class="zno-active-row"' if (is_all and is_sel) else ""
            sel_tag = " (chosen)" if is_sel else ""
            bt_rows_html.append(
                f"<tr{row_cls}>"
                f"<td>{escape(str(r['city']))}</td>"
                f"<td>{escape(str(r['model_label']) + sel_tag)}</td>"
                f'<td class="num">{float(r["mae"]):.2f}</td>'
                f'<td class="num">{float(r["mape_pct"]):.2f}%</td>'
                f'<td class="num">{float(r["coverage_95_pct"]):.1f}%</td>'
                f"</tr>"
            )
        st.markdown(
            f'<div class="zno-section-label">14-day holdout backtest ({escape(h_start)} – {escape(h_end)}; one model chosen on pooled MAE)</div>'
            '<table class="zno-table zno-compact">'
            "<thead><tr>"
            "<th>City</th>"
            "<th>Model</th>"
            '<th class="num">MAE (orders/day)</th>'
            '<th class="num">MAPE</th>'
            '<th class="num">95% coverage</th>'
            "</tr></thead>"
            f'<tbody>{"".join(bt_rows_html)}</tbody>'
            "</table>",
            unsafe_allow_html=True,
        )

    # Collapsed daily forecast table with dates and 95% daily bounds
    with st.expander(f"Show daily forecast for {active_city} ({len(city_fc)} days)", expanded=False):
        day_rows_html = []
        for _, r in city_fc.iterrows():
            dt = pd.Timestamp(r["date"])
            day_rows_html.append(
                f"<tr>"
                f"<td>{escape(dt.strftime('%d %b %Y'))}</td>"
                f"<td>{escape(dt.strftime('%a'))}</td>"
                f'<td class="num">{float(r["value"]):.1f}</td>'
                f'<td class="num">{float(r["lo95"]):.1f}</td>'
                f'<td class="num">{float(r["hi95"]):.1f}</td>'
                f"</tr>"
            )
        st.markdown(
            '<table class="zno-table zno-compact">'
            "<thead><tr>"
            "<th>Date</th>"
            "<th>Day</th>"
            '<th class="num">Forecast</th>'
            '<th class="num">95% low</th>'
            '<th class="num">95% high</th>'
            "</tr></thead>"
            f'<tbody>{"".join(day_rows_html)}</tbody>'
            "</table>",
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------------
# View 6: Ask ("Ask the data" via Groq + locked in-memory DuckDB)
# ---------------------------------------------------------------------------

def _format_scalar_value(val: object) -> str:
    if val is None or pd.isna(val):
        return "-"
    if isinstance(val, bool):
        return "Yes" if val else "No"
    if isinstance(val, (int, np.integer)):
        return f"{int(val):,}"
    if isinstance(val, (float, np.floating)):
        if abs(float(val)) >= 1000:
            return f"{float(val):,.2f}"
        return f"{float(val):.4f}".rstrip("0").rstrip(".")
    return str(val)


def render_ask() -> None:
    _render_headline(
        "Ask the data",
        "Ask a plain-English question to generate one read-only DuckDB SELECT query, "
        "or pick a preset below.",
    )
    st.markdown(
        '<p class="zno-note">'
        "Global filters do not apply here. Queries run in memory against cleaned delivered "
        "orders (Weeks 1–16) and all 42,000 assigned users. Only schema, definitions, and "
        "your question are sent to Groq — never data rows or query results."
        "</p>",
        unsafe_allow_html=True,
    )

    api_key, groq_model = get_groq_config(st.secrets)
    if not api_key or not groq_model:
        st.markdown(
            '<div class="zno-alert">'
            "Free-text questions are unavailable because GROQ_API_KEY or GROQ_MODEL is not "
            "configured in Streamlit secrets. The six preset questions below still work."
            "</div>",
            unsafe_allow_html=True,
        )

    # Six offline presets (fixed SQL, no API key needed)
    st.markdown(
        '<div class="zno-section-label">Preset questions (no API required)</div>',
        unsafe_allow_html=True,
    )
    with st.container(key="zno_ask_presets", horizontal=True, wrap=True, gap="small"):
        for preset in ASK_PRESETS:
            st.button(
                preset["label"],
                key=f"btn_ask_preset_{preset['id']}",
                on_click=_run_ask_preset,
                args=(preset["id"],),
                width="content",
            )

    # Free-text question form
    with st.form("zno_ask_form", border=False):
        q_col, btn_col = st.columns([5.2, 1.0], vertical_alignment="bottom")
        with q_col:
            question_text = st.text_input(
                "Ask a question",
                placeholder="e.g. Which hour band has the highest average order value since launch?",
                max_chars=ASK_MAX_QUESTION_CHARS,
                key="ask_question_input",
            )
        with btn_col:
            submitted = st.form_submit_button("Ask", width="stretch")

    if submitted:
        calls_used = int(st.session_state.get("ask_api_calls", 0))
        if calls_used >= ASK_MAX_SESSION_CALLS and api_key and groq_model:
            st.session_state["ask_result"] = {
                "status": "error",
                "error_kind": "session_limit",
                "message": (
                    f"Session limit reached ({ASK_MAX_SESSION_CALLS} API questions). "
                    "Use the preset questions above or reload the page."
                ),
                "question": question_text,
            }
        else:
            con = get_ask_connection()
            need_check = st.session_state.get("ask_verified_model") != groq_model
            res = answer_natural_language_question(
                con,
                question_text,
                api_key,
                groq_model,
                check_model=need_check,
            )
            if api_key and groq_model and res.get("error_kind") not in (
                "invalid_input",
                "missing_config",
            ):
                st.session_state["ask_api_calls"] = calls_used + 1
                if res.get("error_kind") not in ("auth_error", "model_not_found", "network_error"):
                    st.session_state["ask_verified_model"] = groq_model
            st.session_state["ask_result"] = res

    res = st.session_state.get("ask_result")
    if res is None:
        return

    status = res.get("status")
    if status == "unanswerable":
        st.markdown(
            f'<div class="zno-alert">'
            f"<strong>Not answerable from this dataset:</strong> {escape(str(res.get('message') or ''))}"
            f"</div>",
            unsafe_allow_html=True,
        )
        return

    if status == "error":
        st.markdown(
            f'<div class="zno-alert zno-alert-warn">'
            f"{escape(str(res.get('message') or 'Could not run the query.'))}"
            f"</div>",
            unsafe_allow_html=True,
        )
        if res.get("sql"):
            st.markdown('<div class="zno-section-label">SQL (not executed / failed)</div>', unsafe_allow_html=True)
            st.code(str(res["sql"]), language="sql")
        return

    # Successful query result
    df = res["df"]
    if res.get("explanation"):
        st.markdown(
            f'<p class="zno-note">{escape(str(res["explanation"]))}</p>',
            unsafe_allow_html=True,
        )

    if res["row_count"] == 0:
        st.markdown(
            '<div class="zno-alert">The query ran, but no rows matched.</div>',
            unsafe_allow_html=True,
        )
    elif df.shape == (1, 1):
        col_lbl = str(df.columns[0])
        val_str = _format_scalar_value(df.iloc[0, 0])
        st.markdown(
            f'<div class="zno-ask-scalar">'
            f'<div class="zno-ask-scalar-label">{escape(col_lbl)}</div>'
            f'<div class="zno-ask-scalar-val">{escape(val_str)}</div>'
            f"</div>",
            unsafe_allow_html=True,
        )
    else:
        st.dataframe(df, width="stretch", hide_index=True)

    if res.get("truncated"):
        st.markdown(
            f'<div class="zno-alert">'
            f"Showing the first {int(res['max_rows'])} rows (output capped at {int(res['max_rows'])} rows)."
            f"</div>",
            unsafe_allow_html=True,
        )

    st.markdown('<div class="zno-section-label">SQL executed</div>', unsafe_allow_html=True)
    st.code(str(res["sql"]), language="sql")


# ---------------------------------------------------------------------------
# Main entry point (active-view-only dispatch)
# ---------------------------------------------------------------------------

def main() -> None:
    _init_state()
    _inject_styles()
    active_view = _render_top_bar()

    if active_view == "Forecast":
        render_forecast()
        return

    if active_view == "Ask":
        render_ask()
        return

    filters = _render_filter_row()
    orders_core = get_orders_core()

    if active_view == "Free delivery":
        render_free_delivery(orders_core, filters)
        return

    df_filtered = filter_orders(
        orders_core,
        cities=filters["cities"],
        hour_bands=filters["hour_bands"],
        week_range=filters["week_range"],
        exp_group=filters["exp_group"],
    )

    if active_view == "The answer":
        render_the_answer(df_filtered, filters)
    elif active_view == "Why":
        render_why(df_filtered, filters)
    elif active_view == "Explore":
        render_explore(df_filtered, filters)


if __name__ == "__main__":
    main()
