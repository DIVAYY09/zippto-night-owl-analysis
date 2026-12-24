"""Shared dashboard data loaders, metric calculations, headlines, and Plotly charts (M5).

All metric logic lives here so `app/app.py` and `tests/test_dashboard.py` share one
source of truth. Reads only compact Parquet files in `app/data/` (never raw `data/`).
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parent.parent
APP_DATA_DIR = REPO_ROOT / "app" / "data"
ORDERS_FACT_PATH = APP_DATA_DIR / "orders_fact.parquet"
ASSIGNED_COUNTS_PATH = APP_DATA_DIR / "experiment_assigned_counts.parquet"
BOOTSTRAP_PATH = APP_DATA_DIR / "experiment_bootstrap.parquet"
FORECAST_PATH = APP_DATA_DIR / "forecast.parquet"
FORECAST_BACKTEST_PATH = APP_DATA_DIR / "forecast_backtest.parquet"

CITY_ORDER = ["Bengaluru", "Mumbai", "Gurugram", "Hyderabad"]
HOUR_BAND_ORDER = [
    "Night 00-04",
    "Morning 04-12",
    "Afternoon 12-17",
    "Evening 17-21",
    "Late 21-24",
]
NIGHT_BANDS = ["Night 00-04"]
DAY_BANDS = ["Morning 04-12", "Afternoon 12-17", "Evening 17-21", "Late 21-24"]
PERIOD_SHORTCUT_OPTIONS = ["All", "Night", "Day", "Custom"]
HOURS_FILTER_OPTIONS = [
    "All",
    "Night",
    "Day",
    "Morning 04-12",
    "Afternoon 12-17",
    "Evening 17-21",
    "Late 21-24",
]
HOURS_FILTER_LABELS = {
    "All": "Hours: All",
    "Night": "Hours: Night (00–04)",
    "Day": "Hours: Day (04–24)",
    "Morning 04-12": "Hours: Morning 04–12",
    "Afternoon 12-17": "Hours: Afternoon 12–17",
    "Evening 17-21": "Hours: Evening 17–21",
    "Late 21-24": "Hours: Late 21–24",
}
EXP_GROUP_OPTIONS = ["All", "free_delivery", "control"]
EXP_GROUP_LABELS = {
    "All": "All users",
    "free_delivery": "Free delivery",
    "control": "Control (₹25)",
}

WEEK_1_START = date(2026, 8, 3)
LAUNCH_WEEK = 9
MIN_WEEK = 1
MAX_WEEK = 16
DEFAULT_WEEK_RANGE = (9, 16)
SMALL_SAMPLE_THRESHOLD = 30
NIGHT_STORE_COST_PER_NIGHT = 2300.0
CONTROL_NIGHT_FEE_INR = 25.0
GROSS_MARGIN_RATE = 0.22

# Editorial light-only palette (no pure white anywhere).
BG_COLOR = "#E9EBEE"
SURFACE_COLOR = "#F5F6F8"
TEXT_COLOR = "#2B303A"
MUTED_COLOR = "#5C6470"
BORDER_COLOR = "#D3D7DE"
NIGHT_COLOR = "#454E9E"
DAY_COLOR = "#80591C"
POSITIVE_COLOR = "#3F6B52"
NEGATIVE_COLOR = "#A3463A"
NEUTRAL_COLOR = "#6B7280"

CORE_COLUMNS = [
    "customer_id",
    "store_id",
    "city",
    "night_enabled",
    "experiment_group",
    "order_date",
    "hour_band",
    "is_night",
    "since_launch",
    "week",
    "gmv",
    "discount",
    "delivery_fee",
    "is_on_time",
    "refund_amount",
    "net_gmv",
    "net_revenue",
    "rider_cost",
    "packaging_cost",
    "night_store_cost",
    "contribution",
]

DRILLDOWN_COLUMNS = [
    "order_id",
    "created_at_ist",
    "customer_id",
    "store_id",
    "city",
    "night_enabled",
    "hour_band",
    "is_night",
    "week",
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
    "net_gmv",
]


def _sql_path(path: Path) -> str:
    return str(path.resolve()).replace("\\", "/").replace("'", "''")


# ---------------------------------------------------------------------------
# Compact Parquet loaders (projection via DuckDB, no pyarrow dependency)
# ---------------------------------------------------------------------------

def load_orders_core(path: Path = ORDERS_FACT_PATH) -> pd.DataFrame:
    """Load only columns needed by Overview, Unit Economics, Experiment, and City/Store rollups."""
    con = duckdb.connect(":memory:")
    try:
        cols_sql = ", ".join(CORE_COLUMNS)
        df = con.execute(
            f"SELECT {cols_sql} FROM read_parquet('{_sql_path(path)}')"
        ).fetchdf()
    finally:
        con.close()

    # Compact dtypes for fast filtering and repeat-rate calculation.
    df["customer_code"] = pd.Categorical(df["customer_id"]).codes.astype(np.int32)
    df = df.drop(columns=["customer_id"])
    for col, cats in [
        ("city", CITY_ORDER),
        ("hour_band", HOUR_BAND_ORDER),
        ("experiment_group", ["free_delivery", "control"]),
    ]:
        df[col] = pd.Categorical(df[col], categories=cats, ordered=True)
    df["store_id"] = df["store_id"].astype("category")
    df["week"] = df["week"].astype(np.int16)
    df["contrib_before_store"] = (
        df["net_revenue"] - df["rider_cost"] - df["packaging_cost"]
    )
    return df


def load_orders_drilldown(path: Path = ORDERS_FACT_PATH) -> pd.DataFrame:
    """Load order-level display and CSV export columns (lazy-loaded in Drill-down view only)."""
    con = duckdb.connect(":memory:")
    try:
        cols_sql = ", ".join(DRILLDOWN_COLUMNS)
        df = con.execute(
            f"SELECT {cols_sql} FROM read_parquet('{_sql_path(path)}') "
            f"ORDER BY created_at_ist DESC, order_id DESC"
        ).fetchdf()
    finally:
        con.close()

    for col, cats in [
        ("city", CITY_ORDER),
        ("hour_band", HOUR_BAND_ORDER),
        ("experiment_group", ["free_delivery", "control"]),
    ]:
        df[col] = pd.Categorical(df[col], categories=cats, ordered=True)
    df["store_id"] = df["store_id"].astype("category")
    df["week"] = df["week"].astype(np.int16)
    return df


def load_experiment_assigned_counts(
    path: Path = ASSIGNED_COUNTS_PATH,
) -> pd.DataFrame:
    """Load compact 8-row city x experiment_group assigned user counts."""
    con = duckdb.connect(":memory:")
    try:
        return con.execute(
            f"SELECT city, experiment_group, assigned_users "
            f"FROM read_parquet('{_sql_path(path)}')"
        ).fetchdf()
    finally:
        con.close()


def load_experiment_bootstrap(path: Path = BOOTSTRAP_PATH) -> pd.DataFrame:
    """Load precomputed default-slice (all cities, Weeks 9-16) cluster-bootstrap stats."""
    con = duckdb.connect(":memory:")
    try:
        return con.execute(
            f"SELECT * FROM read_parquet('{_sql_path(path)}')"
        ).fetchdf()
    finally:
        con.close()


def load_forecast_data(path: Path = FORECAST_PATH) -> pd.DataFrame:
    """Load precomputed daily night-order actuals and 28-day forecasts by city."""
    con = duckdb.connect(":memory:")
    try:
        df = con.execute(
            f"SELECT city, date, kind, value, lo95, hi95, model "
            f"FROM read_parquet('{_sql_path(path)}') ORDER BY city, date"
        ).fetchdf()
    finally:
        con.close()
    df["date"] = pd.to_datetime(df["date"])
    return df


def load_forecast_backtest(path: Path = FORECAST_BACKTEST_PATH) -> pd.DataFrame:
    """Load precomputed 14-day holdout backtest summary by city and model."""
    con = duckdb.connect(":memory:")
    try:
        df = con.execute(
            f"SELECT * FROM read_parquet('{_sql_path(path)}')"
        ).fetchdf()
    finally:
        con.close()
    for dcol in ["train_start", "train_end", "holdout_start", "holdout_end"]:
        if dcol in df.columns:
            df[dcol] = pd.to_datetime(df[dcol])
    return df


# ---------------------------------------------------------------------------
# Filter helpers & formatting
# ---------------------------------------------------------------------------

def shortcut_to_hour_bands(shortcut: str) -> list[str]:
    """Map All/Night/Day shortcut to canonical hour bands."""
    if shortcut == "Night":
        return list(NIGHT_BANDS)
    if shortcut == "Day":
        return list(DAY_BANDS)
    return list(HOUR_BAND_ORDER)


def hour_bands_to_shortcut(hour_bands: list[str]) -> str:
    """Map an arbitrary hour-band selection back to All/Night/Day/Custom."""
    s = set(hour_bands)
    if s == set(HOUR_BAND_ORDER):
        return "All"
    if s == set(NIGHT_BANDS):
        return "Night"
    if s == set(DAY_BANDS):
        return "Day"
    return "Custom"


def week_range_date_label(week_start: int, week_end: int) -> str:
    """Return human-readable IST date range and launch-period tag for a week span."""
    start_dt = WEEK_1_START + timedelta(days=(week_start - 1) * 7)
    end_dt = WEEK_1_START + timedelta(days=week_end * 7 - 1)
    if week_end < LAUNCH_WEEK:
        tag = "Pre-launch"
    elif week_start >= LAUNCH_WEEK:
        tag = "Post-launch"
    else:
        tag = "Pre & post-launch"
    return (
        f"Weeks {week_start}-{week_end}: "
        f"{start_dt.strftime('%d %b')} - {end_dt.strftime('%d %b %Y')} ({tag})"
    )


def filter_orders(
    df: pd.DataFrame,
    cities: list[str],
    hour_bands: list[str],
    week_range: tuple[int, int],
    exp_group: str = "All",
) -> pd.DataFrame:
    """Filter orders_fact by city, hour band, week range, and experiment group."""
    if not cities or not hour_bands:
        return df.iloc[0:0]
    w_start, w_end = week_range
    mask = (
        df["week"].between(w_start, w_end)
        & df["city"].isin(cities)
        & df["hour_band"].isin(hour_bands)
    )
    if exp_group != "All":
        mask = mask & (df["experiment_group"] == exp_group)
    return df.loc[mask]


def fmt_int(val: int | float | None) -> str:
    return "-" if val is None or pd.isna(val) else f"{int(round(val)):,}"


def fmt_rs(val: float | None, decimals: int = 2, signed: bool = False) -> str:
    if val is None or pd.isna(val):
        return "-"
    if signed:
        sign = "+" if val > 0 else ("-" if val < 0 else "")
        return f"{sign}Rs {abs(val):,.{decimals}f}"
    if val < 0:
        return f"-Rs {abs(val):,.{decimals}f}"
    return f"Rs {val:,.{decimals}f}"


def fmt_rs_compact(val: float | None) -> str:
    if val is None or pd.isna(val):
        return "-"
    av = abs(val)
    sign = "-" if val < 0 else ""
    if av >= 1e7:
        return f"{sign}Rs {av / 1e7:,.2f} Cr"
    if av >= 1e5:
        return f"{sign}Rs {av / 1e5:,.2f} L"
    return f"{sign}Rs {av:,.0f}"


def fmt_pct(val: float | None, decimals: int = 2, signed: bool = False) -> str:
    if val is None or pd.isna(val):
        return "-"
    return f"{val:+.{decimals}f}%" if signed else f"{val:.{decimals}f}%"


def hours_option_to_bands(option: str) -> list[str]:
    """Map the compact Hours dropdown value (All, Night, Day, or one band) to hour bands."""
    if option == "All":
        return list(HOUR_BAND_ORDER)
    if option in ("Night", "Night 00-04"):
        return list(NIGHT_BANDS)
    if option == "Day":
        return list(DAY_BANDS)
    if option in HOUR_BAND_ORDER:
        return [option]
    return list(HOUR_BAND_ORDER)


def week_range_pill_label(week_start: int, week_end: int) -> str:
    """Compact filter-row label matching mockup phrasing."""
    if (week_start, week_end) == (9, 16):
        return "Weeks 9–16, since launch"
    if (week_start, week_end) == (1, 8):
        return "Weeks 1–8, pre-launch"
    if (week_start, week_end) == (1, 16):
        return "Weeks 1–16, all weeks"
    if week_start == week_end:
        return f"Week {week_start}"
    return f"Weeks {week_start}–{week_end}"


def period_table_label(week_start: int, week_end: int) -> str:
    """Short left header for the Night/Day summary table on The answer."""
    if (week_start, week_end) == (9, 16):
        return "Since launch"
    if (week_start, week_end) == (1, 8):
        return "Pre-launch"
    if (week_start, week_end) == (1, 16):
        return "All 16 weeks"
    if week_start == week_end:
        return f"Week {week_start}"
    return f"Weeks {week_start}–{week_end}"


def fmt_inr(val: float | None, decimals: int = 2, signed: bool = False) -> str:
    """Format currency with Rupee symbol (₹) and typographic minus (−)."""
    if val is None or pd.isna(val):
        return "-"
    if signed:
        prefix = "+" if val > 0 else ("−" if val < 0 else "")
        return f"{prefix}₹{abs(val):,.{decimals}f}"
    if val < 0:
        return f"−₹{abs(val):,.{decimals}f}"
    return f"₹{val:,.{decimals}f}"


def fmt_inr_compact(val: float | None, unit_style: str = "short") -> str:
    """Format large INR amounts in Indian crore/lakh units (short: Cr/L; prose: crore/lakh)."""
    if val is None or pd.isna(val):
        return "-"
    av = abs(val)
    sign = "−" if val < 0 else ""
    cr_unit = "Cr" if unit_style == "short" else "crore"
    lakh_unit = "L" if unit_style == "short" else "lakh"
    if av >= 1e7:
        return f"{sign}₹{av / 1e7:,.2f} {cr_unit}"
    if av >= 1e5:
        dec = 1 if (unit_style == "short" and av >= 1e6) else 2
        return f"{sign}₹{av / 1e5:,.{dec}f} {lakh_unit}"
    return f"{sign}₹{av:,.0f}"


def fmt_receipt_num(val: float | None, signed: bool = False) -> str:
    """Format a per-order receipt number without repeating ₹ (e.g., 475.08, −10.84, +11.58)."""
    if val is None or pd.isna(val):
        return "-"
    if abs(val) < 1e-9:
        return "0.00"
    if signed:
        prefix = "+" if val > 0 else "−"
        return f"{prefix}{abs(val):,.2f}"
    if val < 0:
        return f"−{abs(val):,.2f}"
    return f"{val:,.2f}"


def fmt_pct_1(val: float | None, signed: bool = False) -> str:
    """Format percentage to 1 decimal place."""
    if val is None or pd.isna(val):
        return "-"
    if signed:
        if abs(val) < 0.05:
            return "0.0%"
        prefix = "+" if val > 0 else "−"
        return f"{prefix}{abs(val):.1f}%"
    return f"{val:.1f}%"


def fmt_p_value(p: float | None) -> str:
    if p is None or pd.isna(p):
        return "-"
    if p < 0.0001:
        return "< 0.0001"
    return f"{p:.4f}"


# ---------------------------------------------------------------------------
# Repeat rate & View 1: Overview
# ---------------------------------------------------------------------------

def _repeat_stats_from_codes(codes: np.ndarray) -> tuple[int, int, float]:
    """Compute (total_customers, repeat_customers, repeat_rate_pct) from integer customer codes."""
    if len(codes) == 0:
        return 0, 0, float("nan")
    counts = np.bincount(codes)
    active = counts[counts > 0]
    total_cust = int(len(active))
    repeat_cust = int((active >= 2).sum())
    rate = 100.0 * repeat_cust / total_cust if total_cust > 0 else float("nan")
    return total_cust, repeat_cust, rate


def _summarize_period_bucket(sub: pd.DataFrame, total_orders: int) -> dict[str, Any] | None:
    """Compute the 6 Overview KPIs for one bucket (Night or Day); None when empty."""
    n = len(sub)
    if n == 0:
        return None
    gross_gmv = float(sub["gmv"].sum())
    net_gmv = float(sub["net_gmv"].sum())
    contrib_total = float(sub["contribution"].sum())
    contrib_pre_total = float(sub["contrib_before_store"].sum())
    total_cust, repeat_cust, repeat_pct = _repeat_stats_from_codes(
        sub["customer_code"].to_numpy()
    )
    return {
        "orders": int(n),
        "share_pct": 100.0 * n / total_orders if total_orders > 0 else float("nan"),
        "gross_gmv": gross_gmv,
        "net_gmv": net_gmv,
        "aov": gross_gmv / n,
        "contribution_total": contrib_total,
        "contribution_per_order": contrib_total / n,
        "contrib_before_store_per_order": contrib_pre_total / n,
        "customers": total_cust,
        "repeat_customers": repeat_cust,
        "repeat_rate_pct": repeat_pct,
        "on_time_pct": 100.0 * float(sub["is_on_time"].mean()),
    }


def compute_overview_metrics(df: pd.DataFrame) -> dict[str, Any]:
    """Compute Night vs Day KPI cards and guardrail flags for the Overview view."""
    total_orders = len(df)
    if total_orders == 0:
        return {
            "total_orders": 0,
            "night": None,
            "day": None,
            "small_sample": False,
        }

    is_night_mask = df["is_night"].to_numpy(dtype=bool)
    night = _summarize_period_bucket(df.loc[is_night_mask], total_orders)
    day = _summarize_period_bucket(df.loc[~is_night_mask], total_orders)

    small_sample = (
        (0 < total_orders < SMALL_SAMPLE_THRESHOLD)
        or (night is not None and night["orders"] < SMALL_SAMPLE_THRESHOLD)
        or (day is not None and day["orders"] < SMALL_SAMPLE_THRESHOLD)
    )
    return {
        "total_orders": int(total_orders),
        "night": night,
        "day": day,
        "small_sample": bool(small_sample),
    }


def compute_weekly_trend(
    df: pd.DataFrame, week_range: tuple[int, int]
) -> pd.DataFrame:
    """Compute weekly orders and contribution/order split by Night vs Day."""
    if df.empty:
        return pd.DataFrame(
            columns=["week", "period", "orders", "contribution_per_order"]
        )
    grouped = (
        df.groupby(["week", "is_night"], observed=True)
        .agg(
            orders=("gmv", "size"),
            contribution_total=("contribution", "sum"),
        )
        .reset_index()
    )
    grouped["period"] = np.where(grouped["is_night"], "Night", "Day")
    grouped["contribution_per_order"] = (
        grouped["contribution_total"] / grouped["orders"]
    )
    w_start, w_end = week_range
    grouped = grouped[grouped["week"].between(w_start, w_end)].sort_values(
        ["week", "period"]
    )
    return grouped[["week", "period", "orders", "contribution_per_order"]].reset_index(
        drop=True
    )


def compute_receipt_comparison(df: pd.DataFrame) -> dict[str, dict[str, float] | None]:
    """Build per-order receipt breakdowns for Night and Day (None when absent)."""
    out: dict[str, dict[str, float] | None] = {"night": None, "day": None}
    for key, scope in [("night", "Night"), ("day", "Day")]:
        wf = compute_unit_economics_waterfall(df, "Avoidable", scope)
        if wf["orders"] == 0:
            continue
        tbl = wf["table"].set_index("step")["amount"]
        out[key] = {
            "order_value": float(tbl["GMV"]),
            "discount": float(tbl["Discount"]),
            "cost_of_goods": float(tbl["Goods cost (78%)"]),
            "delivery_fee": float(tbl["Delivery fee"]),
            "rider": float(tbl["Rider cost"]),
            "packaging": float(tbl["Packaging"]),
            "night_store_cost": float(tbl["Night store cost"]),
            "left_over": float(tbl["Contribution"]),
        }
    return out


def build_answer_headline(metrics: dict[str, Any]) -> tuple[str, str]:
    """Return (headline <=12 words & 1 figure, concise subline) for The answer view."""
    if metrics["total_orders"] == 0:
        return ("No orders match this selection.", "Adjust or reset the filters above.")

    night = metrics["night"]
    day = metrics["day"]
    if night is not None and day is not None:
        nc = night["contribution_per_order"]
        verb = "loses" if nc < 0 else "earns"
        headline = f"Each night order {verb} {fmt_inr(abs(nc))}."
        dc = day["contribution_per_order"]
        d_verb = "earn" if dc >= 0 else "lose"
        subline = (
            f"Day orders {d_verb} {fmt_inr(abs(dc))}. "
            "The receipt shows where the night money goes."
        )
        return headline, subline

    if night is not None:
        nc = night["contribution_per_order"]
        verb = "loses" if nc < 0 else "earns"
        return (
            f"Each night order {verb} {fmt_inr(abs(nc))}.",
            "Night hours only. Day is shown as '-' below.",
        )

    assert day is not None
    dc = day["contribution_per_order"]
    verb = "earns" if dc >= 0 else "loses"
    return (
        f"Each day order {verb} {fmt_inr(abs(dc))}.",
        "Day hours only. Night is shown as '-' below.",
    )


def compute_why_city_table(
    df: pd.DataFrame,
    store_cost_mode: str = "Avoidable",
) -> dict[str, Any]:
    """Compute city-level night (or day-only fallback) breakdown + overall break-even orders/store-night."""
    if df.empty:
        return {
            "is_night_focus": True,
            "table": pd.DataFrame(),
            "overall_breakeven": float("nan"),
            "night_contrib_before_store": float("nan"),
            "night_store_cost_per_order": float("nan"),
            "night_contrib_after_store": float("nan"),
        }

    night_df = df.loc[df["is_night"]]
    is_night_focus = not night_df.empty
    target = night_df if is_night_focus else df
    contrib_col = (
        "contribution" if store_cost_mode == "Avoidable" else "contrib_before_store"
    )

    rows: list[dict[str, Any]] = []
    for city, sub in target.groupby("city", observed=True):
        n = len(sub)
        if n == 0:
            continue
        sn = int(sub.groupby(["store_id", "order_date"], observed=True).ngroups) if is_night_focus else 0
        orders_per_sn = float(n) / sn if sn > 0 else float("nan")
        rows.append(
            {
                "city": str(city),
                "orders": int(n),
                "store_nights": sn,
                "orders_per_store_night": orders_per_sn,
                "contribution_per_order": float(sub[contrib_col].sum()) / n,
                "contrib_before_store_per_order": float(sub["contrib_before_store"].sum()) / n,
                "store_cost_per_order": float(sub["night_store_cost"].sum()) / n,
            }
        )
    tbl = pd.DataFrame(rows)
    if not tbl.empty:
        tbl = tbl.sort_values(
            ["contribution_per_order", "city"], ascending=[False, True]
        ).reset_index(drop=True)

    if is_night_focus:
        n_tot = len(night_df)
        pre_sc = float(night_df["contrib_before_store"].sum()) / n_tot
        sc_po = float(night_df["night_store_cost"].sum()) / n_tot
        after_sc = float(night_df["contribution"].sum()) / n_tot
        be = NIGHT_STORE_COST_PER_NIGHT / pre_sc if pre_sc > 0 else float("nan")
    else:
        pre_sc = float("nan")
        sc_po = 0.0
        after_sc = float("nan")
        be = float("nan")

    return {
        "is_night_focus": is_night_focus,
        "table": tbl,
        "overall_breakeven": be,
        "night_contrib_before_store": pre_sc,
        "night_store_cost_per_order": sc_po,
        "night_contrib_after_store": after_sc,
    }


def build_why_headline(
    why_data: dict[str, Any],
    df: pd.DataFrame,
    store_cost_mode: str = "Avoidable",
) -> tuple[str, str]:
    """Return (headline <=12 words & 1 figure, subline) for the Why view."""
    if df.empty:
        return ("No orders match this selection.", "Adjust or reset the filters above.")

    if why_data["is_night_focus"]:
        pre_sc = why_data["night_contrib_before_store"]
        sc_po = why_data["night_store_cost_per_order"]
        after_sc = why_data["night_contrib_after_store"]
        if store_cost_mode == "Avoidable":
            if after_sc < 0:
                headline = f"Night store cost leaves each night order losing {fmt_inr(abs(after_sc))}."
            else:
                headline = f"Night orders earn {fmt_inr(after_sc)} each after store cost."
            subline = (
                f"Before store cost a night order earns {fmt_inr(pre_sc)}, "
                f"against {fmt_inr(sc_po)} in store cost."
            )
            return headline, subline
        verb = "earns" if pre_sc >= 0 else "loses"
        return (
            f"Without store cost, each night order {verb} {fmt_inr(abs(pre_sc))}.",
            f"Fixed night store cost ({fmt_inr(sc_po)} per order) is excluded.",
        )

    day_c = float(df["contribution"].sum()) / len(df)
    verb = "earn" if day_c >= 0 else "lose"
    return (
        f"Selected day orders {verb} {fmt_inr(abs(day_c))} each.",
        "Night store cost applies only to night orders (00:00–04:00).",
    )


def build_overview_headline(
    metrics: dict[str, Any],
    week_range: tuple[int, int],
    exp_group: str = "All",
) -> str:
    """Generate a dynamic one-line executive answer for the Overview view."""
    if metrics["total_orders"] == 0:
        return "No delivered orders match the current selection."

    w_label = f"Weeks {week_range[0]}-{week_range[1]}"
    grp_suffix = (
        f" ({EXP_GROUP_LABELS[exp_group]})" if exp_group != "All" else ""
    )
    night = metrics["night"]
    day = metrics["day"]

    if night is not None and day is not None:
        n_c = night["contribution_per_order"]
        n_verb = "lose" if n_c < 0 else "earn"
        n_val = fmt_rs(abs(n_c)) if n_c < 0 else fmt_rs(n_c, signed=True)
        return (
            f"Night orders ({night['orders']:,}; {night['share_pct']:.2f}% share) "
            f"{n_verb} {n_val}/order after store cost vs "
            f"{fmt_rs(day['contribution_per_order'], signed=True)}/order for Day "
            f"({day['orders']:,} orders) across {w_label}{grp_suffix}."
        )
    if night is not None:
        n_c = night["contribution_per_order"]
        n_verb = "lose" if n_c < 0 else "earn"
        n_val = fmt_rs(abs(n_c)) if n_c < 0 else fmt_rs(n_c, signed=True)
        return (
            f"Night orders ({night['orders']:,}) {n_verb} {n_val}/order after store cost "
            f"(AOV {fmt_rs(night['aov'])}, {night['on_time_pct']:.2f}% on-time, "
            f"{night['repeat_rate_pct']:.2f}% repeat) across {w_label}{grp_suffix}."
        )
    assert day is not None
    d_c = day["contribution_per_order"]
    d_verb = "earn" if d_c >= 0 else "lose"
    d_val = fmt_rs(d_c, signed=True) if d_c >= 0 else fmt_rs(abs(d_c))
    return (
        f"Day orders ({day['orders']:,}) {d_verb} {d_val}/order "
        f"(AOV {fmt_rs(day['aov'])}, {day['on_time_pct']:.2f}% on-time, "
        f"{day['repeat_rate_pct']:.2f}% repeat) across {w_label}{grp_suffix}."
    )


# ---------------------------------------------------------------------------
# View 2: Unit Economics
# ---------------------------------------------------------------------------

def compute_unit_economics_waterfall(
    df: pd.DataFrame,
    store_cost_mode: str = "Avoidable",
    period_scope: str = "Night",
) -> dict[str, Any]:
    """Compute exact per-order GMV-to-contribution waterfall for the selected scope.

    Identity verified to the paisa:
        GMV - Discount - 0.78*(GMV - Discount) + Delivery fee = Net revenue
        Net revenue - Rider - Packaging - Applied store cost = Contribution
    """
    if period_scope == "Night":
        sub = df.loc[df["is_night"]]
    elif period_scope == "Day":
        sub = df.loc[~df["is_night"]]
    else:
        sub = df

    n = len(sub)
    if n == 0:
        return {"orders": 0, "table": pd.DataFrame(), "summary": {}}

    gmv = float(sub["gmv"].sum()) / n
    discount = float(sub["discount"].sum()) / n
    goods_cost = (1.0 - GROSS_MARGIN_RATE) * (gmv - discount)
    delivery_fee = float(sub["delivery_fee"].sum()) / n
    net_rev = float(sub["net_revenue"].sum()) / n
    rider = float(sub["rider_cost"].sum()) / n
    packaging = float(sub["packaging_cost"].sum()) / n
    raw_store_cost = float(sub["night_store_cost"].sum()) / n
    applied_store_cost = raw_store_cost if store_cost_mode == "Avoidable" else 0.0
    contrib_before_store = float(sub["contrib_before_store"].sum()) / n
    contrib_after_store = float(sub["contribution"].sum()) / n
    applied_contrib = (
        contrib_after_store if store_cost_mode == "Avoidable" else contrib_before_store
    )

    steps = [
        {"step": "GMV", "amount": gmv, "measure": "absolute"},
        {"step": "Discount", "amount": -discount, "measure": "relative"},
        {"step": "Goods cost (78%)", "amount": -goods_cost, "measure": "relative"},
        {"step": "Delivery fee", "amount": delivery_fee, "measure": "relative"},
        {"step": "Net revenue", "amount": net_rev, "measure": "total"},
        {"step": "Rider cost", "amount": -rider, "measure": "relative"},
        {"step": "Packaging", "amount": -packaging, "measure": "relative"},
        {
            "step": "Night store cost",
            "amount": -applied_store_cost,
            "measure": "relative",
        },
        {"step": "Contribution", "amount": applied_contrib, "measure": "total"},
    ]
    return {
        "orders": int(n),
        "table": pd.DataFrame(steps),
        "summary": {
            "gmv_per_order": gmv,
            "net_revenue_per_order": net_rev,
            "rider_cost_per_order": rider,
            "packaging_cost_per_order": packaging,
            "raw_store_cost_per_order": raw_store_cost,
            "applied_store_cost_per_order": applied_store_cost,
            "contrib_before_store_per_order": contrib_before_store,
            "contrib_after_store_per_order": contrib_after_store,
            "contribution_per_order": applied_contrib,
        },
    }


def compute_city_hour_heatmap(
    df: pd.DataFrame,
    store_cost_mode: str = "Avoidable",
    cities: list[str] | None = None,
    hour_bands: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (contribution_per_order_pivot, order_count_pivot) for City x Hour band."""
    row_order = [c for c in CITY_ORDER if cities is None or c in cities]
    col_order = [h for h in HOUR_BAND_ORDER if hour_bands is None or h in hour_bands]

    if df.empty or not row_order or not col_order:
        empty = pd.DataFrame(index=row_order, columns=col_order, dtype=float)
        return empty, empty.copy()

    contrib_col = (
        "contribution" if store_cost_mode == "Avoidable" else "contrib_before_store"
    )
    agg = (
        df.groupby(["city", "hour_band"], observed=True)
        .agg(orders=("gmv", "size"), contrib_sum=(contrib_col, "sum"))
        .reset_index()
    )
    agg["contrib_per_order"] = agg["contrib_sum"] / agg["orders"]

    val_pivot = agg.pivot(
        index="city", columns="hour_band", values="contrib_per_order"
    ).reindex(index=row_order, columns=col_order)
    cnt_pivot = agg.pivot(
        index="city", columns="hour_band", values="orders"
    ).reindex(index=row_order, columns=col_order)
    return val_pivot, cnt_pivot


def compute_store_breakeven_table(
    df: pd.DataFrame,
    store_cost_mode: str = "Avoidable",
) -> pd.DataFrame:
    """Compute store-level night orders, contribution/order, and break-even orders/store-night.

    Callers should only display this table when experiment_group == 'All' and Night orders
    are present, because the Rs 2,300/store-night fixed cost is shared across all orders
    at the store.
    """
    night_df = df.loc[df["is_night"] & df["since_launch"]]
    if night_df.empty:
        return pd.DataFrame()

    agg = (
        night_df.groupby(["store_id", "city"], observed=True)
        .agg(
            store_nights=("order_date", "nunique"),
            night_orders=("gmv", "size"),
            contrib_before_store_total=("contrib_before_store", "sum"),
            night_store_cost_total=("night_store_cost", "sum"),
            contrib_after_store_total=("contribution", "sum"),
        )
        .reset_index()
    )
    agg["orders_per_store_night"] = agg["night_orders"] / agg["store_nights"]
    agg["contrib_before_store_per_order"] = (
        agg["contrib_before_store_total"] / agg["night_orders"]
    )
    agg["store_cost_per_order"] = (
        agg["night_store_cost_total"] / agg["night_orders"]
        if store_cost_mode == "Avoidable"
        else 0.0
    )
    agg["contribution_per_order"] = (
        agg["contrib_after_store_total"] / agg["night_orders"]
        if store_cost_mode == "Avoidable"
        else agg["contrib_before_store_per_order"]
    )
    agg["breakeven_orders_per_store_night"] = np.where(
        agg["contrib_before_store_per_order"] > 0,
        NIGHT_STORE_COST_PER_NIGHT / agg["contrib_before_store_per_order"],
        np.nan,
    )
    agg["gap_to_breakeven"] = (
        agg["orders_per_store_night"] - agg["breakeven_orders_per_store_night"]
    )
    return agg.sort_values(
        ["contribution_per_order", "store_id"], ascending=[False, True]
    ).reset_index(drop=True)


def build_unit_economics_headline(
    df: pd.DataFrame,
    store_cost_mode: str = "Avoidable",
) -> str:
    """Generate a dynamic one-line answer for the Unit Economics view."""
    if df.empty:
        return "No delivered orders match the current selection."

    night_df = df.loc[df["is_night"]]
    if not night_df.empty:
        n = len(night_df)
        after_sc = float(night_df["contribution"].sum()) / n
        before_sc = float(night_df["contrib_before_store"].sum()) / n
        sc = float(night_df["night_store_cost"].sum()) / n
        if store_cost_mode == "Avoidable":
            verb = "lose" if after_sc < 0 else "earn"
            val = fmt_rs(abs(after_sc)) if after_sc < 0 else fmt_rs(after_sc, signed=True)
            return (
                f"With night store cost treated as avoidable ({fmt_rs(sc)}/order), "
                f"night orders {verb} {val}/order; treating store cost as fixed "
                f"flips night contribution to {fmt_rs(before_sc, signed=True)}/order."
            )
        return (
            f"With night store cost treated as fixed (excluded), night orders earn "
            f"{fmt_rs(before_sc, signed=True)}/order before store cost; including "
            f"{fmt_rs(sc)}/order avoidable store cost brings night to "
            f"{fmt_rs(after_sc, signed=True)}/order."
        )

    n = len(df)
    day_c = float(df["contribution"].sum()) / n
    return (
        f"Selected day orders ({n:,}) earn {fmt_rs(day_c, signed=True)}/order "
        f"(night store cost does not apply to day hour bands)."
    )


# ---------------------------------------------------------------------------
# View 3: Experiment (fast ITT inference + default precomputed bootstrap)
# ---------------------------------------------------------------------------

def _welch_from_active(
    active_free: np.ndarray,
    n_free: int,
    active_ctrl: np.ndarray,
    n_ctrl: int,
    alpha: float = 0.05,
    compute_lift: bool = True,
) -> dict[str, float]:
    """Exact two-sample Welch's t-test across all assigned users (active + zero-order users)."""
    sum_f = float(np.sum(active_free))
    sum_f2 = float(np.sum(active_free * active_free))
    sum_c = float(np.sum(active_ctrl))
    sum_c2 = float(np.sum(active_ctrl * active_ctrl))

    mf = sum_f / n_free
    mc = sum_c / n_ctrl
    vf = max(0.0, (sum_f2 - (sum_f * sum_f) / n_free) / (n_free - 1))
    vc = max(0.0, (sum_c2 - (sum_c * sum_c) / n_ctrl) / (n_ctrl - 1))
    sef = float(np.sqrt(vf / n_free))
    sec = float(np.sqrt(vc / n_ctrl))

    diff = mf - mc
    se_diff = float(np.sqrt(vf / n_free + vc / n_ctrl))
    if se_diff == 0.0:
        p_val = 1.0
        ci_low = diff
        ci_high = diff
    else:
        num = (vf / n_free + vc / n_ctrl) ** 2
        den = (vf / n_free) ** 2 / (n_free - 1) + (vc / n_ctrl) ** 2 / (n_ctrl - 1)
        dof = float(num / den)
        t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, dof))
        p_val = float(2.0 * stats.t.sf(abs(diff / se_diff), dof))
        ci_low = diff - t_crit * se_diff
        ci_high = diff + t_crit * se_diff

    if compute_lift and mc > 0.0:
        lift = mf / mc - 1.0
        se_lift = float(np.sqrt((sef / mc) ** 2 + ((mf * sec) / (mc * mc)) ** 2))
        z_crit = float(stats.norm.ppf(1.0 - alpha / 2.0))
        lift_pct = 100.0 * lift
        lift_ci_low_pct = 100.0 * (lift - z_crit * se_lift)
        lift_ci_high_pct = 100.0 * (lift + z_crit * se_lift)
    else:
        lift_pct = float("nan")
        lift_ci_low_pct = float("nan")
        lift_ci_high_pct = float("nan")

    return {
        "free_mean": mf,
        "control_mean": mc,
        "diff": diff,
        "se_diff": se_diff,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "p_value": p_val,
        "lift_pct": lift_pct,
        "lift_ci_low_pct": lift_ci_low_pct,
        "lift_ci_high_pct": lift_ci_high_pct,
    }


def _analytical_clustered_ratio(
    num_free: np.ndarray,
    den_free: np.ndarray,
    n_free: int,
    num_ctrl: np.ndarray,
    den_ctrl: np.ndarray,
    n_ctrl: int,
    alpha: float = 0.05,
    compute_lift: bool = True,
) -> dict[str, float]:
    """Analytical user-clustered ratio SE (Taylor linearization over assigned-user clusters)."""
    df_sum = float(np.sum(den_free))
    dc_sum = float(np.sum(den_ctrl))
    if df_sum <= 0.0 or dc_sum <= 0.0:
        return {
            "free_mean": float("nan"),
            "control_mean": float("nan"),
            "diff": float("nan"),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "p_value": float("nan"),
            "lift_pct": float("nan"),
            "lift_ci_low_pct": float("nan"),
            "lift_ci_high_pct": float("nan"),
        }

    rf = float(np.sum(num_free)) / df_sum
    rc = float(np.sum(num_ctrl)) / dc_sum
    zf = num_free - rf * den_free
    zc = num_ctrl - rc * den_ctrl

    var_rf = (n_free / (n_free - 1)) * float(np.sum(zf * zf)) / (df_sum * df_sum)
    var_rc = (n_ctrl / (n_ctrl - 1)) * float(np.sum(zc * zc)) / (dc_sum * dc_sum)
    sef = float(np.sqrt(max(0.0, var_rf)))
    sec = float(np.sqrt(max(0.0, var_rc)))

    diff = rf - rc
    se_diff = float(np.sqrt(max(0.0, var_rf + var_rc)))
    z_crit = float(stats.norm.ppf(1.0 - alpha / 2.0))
    if se_diff == 0.0:
        p_val = 1.0
        ci_low = diff
        ci_high = diff
    else:
        p_val = float(2.0 * stats.norm.sf(abs(diff) / se_diff))
        ci_low = diff - z_crit * se_diff
        ci_high = diff + z_crit * se_diff

    if compute_lift and rc > 0.0:
        lift = rf / rc - 1.0
        se_lift = float(np.sqrt((sef / rc) ** 2 + ((rf * sec) / (rc * rc)) ** 2))
        lift_pct = 100.0 * lift
        lift_ci_low_pct = 100.0 * (lift - z_crit * se_lift)
        lift_ci_high_pct = 100.0 * (lift + z_crit * se_lift)
    else:
        lift_pct = float("nan")
        lift_ci_low_pct = float("nan")
        lift_ci_high_pct = float("nan")

    return {
        "free_mean": rf,
        "control_mean": rc,
        "diff": diff,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "p_value": p_val,
        "lift_pct": lift_pct,
        "lift_ci_low_pct": lift_ci_low_pct,
        "lift_ci_high_pct": lift_ci_high_pct,
    }


def compute_experiment_slice(
    orders_df: pd.DataFrame,
    assigned_df: pd.DataFrame,
    bootstrap_df: pd.DataFrame,
    cities: list[str],
    week_range: tuple[int, int],
) -> dict[str, Any]:
    """Compute ITT arm comparison, weekly lift with CI, and waiver net effect.

    Uses precomputed 2,000-rep user-cluster bootstrap ONLY for the default slice
    (all 4 cities, Weeks 9-16); uses analytical user-clustered SE for other slices
    and labels the method explicitly.
    """
    if not cities:
        return {"status": "empty_cities"}

    w_start, w_end = week_range
    if w_end < LAUNCH_WEEK:
        return {"status": "no_post_launch"}

    eff_start = max(LAUNCH_WEEK, w_start)
    eff_end = min(MAX_WEEK, w_end)
    pre_excluded = w_start < LAUNCH_WEEK

    a_sub = assigned_df[assigned_df["city"].isin(cities)]
    counts_by_arm = a_sub.groupby("experiment_group")["assigned_users"].sum().to_dict()
    n_free = int(counts_by_arm.get("free_delivery", 0))
    n_ctrl = int(counts_by_arm.get("control", 0))
    if n_free < 2 or n_ctrl < 2:
        return {"status": "empty_cities"}

    night_sub = orders_df.loc[
        orders_df["since_launch"]
        & orders_df["is_night"]
        & orders_df["city"].isin(cities)
        & orders_df["week"].between(eff_start, eff_end)
    ]

    if night_sub.empty:
        return {"status": "empty_orders", "eff_weeks": (eff_start, eff_end)}

    # User-level aggregation over active night buyers in the selected slice.
    user_agg = (
        night_sub.groupby(["experiment_group", "customer_code"], observed=True)
        .agg(
            night_orders=("gmv", "size"),
            night_gmv=("gmv", "sum"),
            night_contrib_pre=("contrib_before_store", "sum"),
            night_contrib_post=("contribution", "sum"),
        )
        .reset_index()
    )
    uf = user_agg[user_agg["experiment_group"] == "free_delivery"]
    uc = user_agg[user_agg["experiment_group"] == "control"]

    is_default_slice = (
        set(cities) == set(CITY_ORDER)
        and eff_start == LAUNCH_WEEK
        and eff_end == MAX_WEEK
    )
    boot_lookup = (
        bootstrap_df.set_index("metric_key").to_dict("index")
        if is_default_slice and not bootstrap_df.empty
        else {}
    )
    ratio_method_label = (
        "Precomputed 2,000-rep user-cluster bootstrap"
        if is_default_slice and boot_lookup
        else "Analytical user-clustered SE"
    )

    arm_rows: list[dict[str, Any]] = []
    # 1. Per-user ITT metrics (exact Welch's t-test across all assigned users)
    user_specs = [
        (
            "night_orders",
            "Night orders / assigned user (Primary)",
            "orders",
            uf["night_orders"].to_numpy(dtype=float),
            uc["night_orders"].to_numpy(dtype=float),
            True,
        ),
        (
            "night_converted",
            "Night conversion (1+ night order)",
            "pct",
            np.ones(len(uf), dtype=float),
            np.ones(len(uc), dtype=float),
            True,
        ),
        (
            "night_contrib_pre_store",
            "Night contribution / user (before store)",
            "rs",
            uf["night_contrib_pre"].to_numpy(dtype=float),
            uc["night_contrib_pre"].to_numpy(dtype=float),
            True,
        ),
        (
            "night_contrib_post_store",
            "Night contribution / user (after store)",
            "rs",
            uf["night_contrib_post"].to_numpy(dtype=float),
            uc["night_contrib_post"].to_numpy(dtype=float),
            False,
        ),
    ]
    for key, label, unit, af, ac, show_lift in user_specs:
        st = _welch_from_active(af, n_free, ac, n_ctrl, compute_lift=show_lift)
        arm_rows.append(
            {
                "metric_key": key,
                "metric": label,
                "unit": unit,
                "method": "Welch's t-test (ITT)",
                **st,
            }
        )

    # 2. Order-level ratio metrics (default slice = precomputed bootstrap; other = analytical)
    ratio_specs = [
        ("night_aov", "Night AOV (GMV / night order)", "night_gmv", True),
        (
            "night_contrib_pre_per_order",
            "Night contribution / order (before store)",
            "night_contrib_pre",
            True,
        ),
        (
            "night_contrib_post_per_order",
            "Night contribution / order (after store)",
            "night_contrib_post",
            False,
        ),
    ]
    for key, label, num_col, show_lift in ratio_specs:
        if key in boot_lookup:
            b = boot_lookup[key]
            st = {
                "free_mean": float(b["free_mean"]),
                "control_mean": float(b["control_mean"]),
                "diff": float(b["diff"]),
                "ci_low": float(b["ci_low"]),
                "ci_high": float(b["ci_high"]),
                "p_value": float(b["p_value"]),
                "lift_pct": float(b["lift_pct"]),
                "lift_ci_low_pct": float(b["lift_ci_low_pct"]),
                "lift_ci_high_pct": float(b["lift_ci_high_pct"]),
            }
        else:
            st = _analytical_clustered_ratio(
                uf[num_col].to_numpy(dtype=float),
                uf["night_orders"].to_numpy(dtype=float),
                n_free,
                uc[num_col].to_numpy(dtype=float),
                uc["night_orders"].to_numpy(dtype=float),
                n_ctrl,
                compute_lift=show_lift,
            )
        arm_rows.append(
            {
                "metric_key": key,
                "metric": label,
                "unit": "rs",
                "method": ratio_method_label,
                **st,
            }
        )

    arm_df = pd.DataFrame(arm_rows)

    # 3. Weekly lift with 95% CI across post-launch weeks in selection
    wk_user = (
        night_sub.groupby(["week", "experiment_group", "customer_code"], observed=True)
        .size()
        .rename("orders")
        .reset_index()
    )
    weekly_rows: list[dict[str, Any]] = []
    for wk in range(eff_start, eff_end + 1):
        w_sub = wk_user[wk_user["week"] == wk]
        wf = w_sub.loc[
            w_sub["experiment_group"] == "free_delivery", "orders"
        ].to_numpy(dtype=float)
        wc = w_sub.loc[w_sub["experiment_group"] == "control", "orders"].to_numpy(
            dtype=float
        )
        st = _welch_from_active(wf, n_free, wc, n_ctrl, compute_lift=True)
        weekly_rows.append(
            {
                "week": wk,
                "free_orders": int(wf.sum()),
                "control_orders": int(wc.sum()),
                "free_rate": st["free_mean"],
                "control_rate": st["control_mean"],
                "diff": st["diff"],
                "lift_pct": st["lift_pct"],
                "lift_ci_low_pct": st["lift_ci_low_pct"],
                "lift_ci_high_pct": st["lift_ci_high_pct"],
                "p_value": st["p_value"],
            }
        )
    weekly_lift_df = pd.DataFrame(weekly_rows)

    # 4. Waiver net effect decomposition (scaled to free_delivery arm, exact rupee identity)
    ord_row = arm_df.set_index("metric_key").loc["night_orders"]
    contrib_row = arm_df.set_index("metric_key").loc["night_contrib_pre_store"]
    free_orders = float(uf["night_orders"].sum())
    ctrl_orders = float(uc["night_orders"].sum())
    m_free = (
        float(uf["night_contrib_pre"].sum()) / free_orders
        if free_orders > 0
        else float("nan")
    )
    m_ctrl = (
        float(uc["night_contrib_pre"].sum()) / ctrl_orders
        if ctrl_orders > 0
        else float("nan")
    )

    inframarginal_orders = float(ord_row["control_mean"]) * n_free
    incremental_orders = float(ord_row["diff"]) * n_free
    inframarginal_fees_a = -inframarginal_orders * CONTROL_NIGHT_FEE_INR
    incremental_contrib_b = incremental_orders * m_free
    non_fee_mix_residual = inframarginal_orders * (
        m_free - (m_ctrl - CONTROL_NIGHT_FEE_INR)
    )
    net_effect_c = float(contrib_row["diff"]) * n_free
    net_ci_low = float(contrib_row["ci_low"]) * n_free
    net_ci_high = float(contrib_row["ci_high"]) * n_free
    nominal_waived_fees = free_orders * CONTROL_NIGHT_FEE_INR

    waiver = {
        "n_free_users": n_free,
        "n_control_users": n_ctrl,
        "free_night_orders": int(free_orders),
        "control_night_orders": int(ctrl_orders),
        "incremental_night_orders": incremental_orders,
        "inframarginal_fees_given_up_a_inr": inframarginal_fees_a,
        "incremental_orders_contrib_b_inr": incremental_contrib_b,
        "non_fee_mix_residual_inr": non_fee_mix_residual,
        "net_contrib_effect_c_inr": net_effect_c,
        "net_contrib_ci_low_inr": net_ci_low,
        "net_contrib_ci_high_inr": net_ci_high,
        "net_contrib_p_value": float(contrib_row["p_value"]),
        "total_nominal_waived_fees_inr": nominal_waived_fees,
        "nominal_waived_per_inc_order": (
            nominal_waived_fees / incremental_orders
            if incremental_orders > 0
            else float("nan")
        ),
        "inframarginal_fees_per_inc_order": (
            abs(inframarginal_fees_a) / incremental_orders
            if incremental_orders > 0
            else float("nan")
        ),
    }

    return {
        "status": "ok",
        "eff_weeks": (eff_start, eff_end),
        "pre_excluded": pre_excluded,
        "is_default_slice": is_default_slice,
        "ratio_method_label": ratio_method_label,
        "n_assigned_total": n_free + n_ctrl,
        "n_free": n_free,
        "n_control": n_ctrl,
        "night_orders_total": int(len(night_sub)),
        "small_sample": len(night_sub) < SMALL_SAMPLE_THRESHOLD,
        "arm_table": arm_df,
        "weekly_lift": weekly_lift_df,
        "waiver": waiver,
    }


def ci_excludes_zero(low: float | None, high: float | None) -> bool:
    """True strictly when a 95% confidence interval does not contain zero."""
    if low is None or high is None or pd.isna(low) or pd.isna(high):
        return False
    return bool(low > 0.0 or high < 0.0)


def compute_free_delivery_summary(
    exp: dict[str, Any],
    orders_df: pd.DataFrame,
    assigned_df: pd.DataFrame,
    cities: list[str],
) -> dict[str, Any]:
    """Build CI-strict headline, 4 plain summary rows, and early-vs-late decay text."""
    if exp.get("status") == "no_post_launch":
        return {
            "headline": "Free delivery started in week 9; no post-launch orders.",
            "rows": [],
            "decay_caption": "",
        }
    if exp.get("status") != "ok":
        return {
            "headline": "No orders match this selection.",
            "rows": [],
            "decay_caption": "",
        }

    arm = exp["arm_table"].set_index("metric_key")
    w = exp["waiver"]

    ord_r = arm.loc["night_orders"]
    conv_r = arm.loc["night_converted"]
    aov_r = arm.loc["night_aov"]

    lift_lo = float(ord_r["lift_ci_low_pct"])
    lift_hi = float(ord_r["lift_ci_high_pct"])
    lift_val = float(ord_r["lift_pct"])
    lift_pos = pd.notna(lift_lo) and lift_lo > 0.0
    lift_neg = pd.notna(lift_hi) and lift_hi < 0.0

    conv_clear = ci_excludes_zero(conv_r["ci_low"], conv_r["ci_high"])
    aov_clear = ci_excludes_zero(aov_r["ci_low"], aov_r["ci_high"])

    net_c = float(w["net_contrib_effect_c_inr"])
    net_lo = float(w["net_contrib_ci_low_inr"])
    net_hi = float(w["net_contrib_ci_high_inr"])
    net_loss = pd.notna(net_hi) and net_hi < 0.0
    net_gain = pd.notna(net_lo) and net_lo > 0.0

    money_prose = fmt_inr_compact(abs(net_c), unit_style="prose")

    # CI-strict 1-sentence headline (<=12 words, <=1 figure)
    if lift_pos and net_loss:
        headline = f"Free delivery added night orders but lost {money_prose}."
    elif lift_pos and net_gain:
        headline = f"Free delivery added night orders and earned {money_prose}."
    elif lift_pos:
        headline = (
            f"Free delivery lifted night orders {fmt_pct_1(lift_val, signed=True)}; "
            "no clear money change."
        )
    elif lift_neg and net_loss:
        headline = f"Free delivery cut night orders and lost {money_prose}."
    elif lift_neg and net_gain:
        headline = f"Free delivery cut night orders and earned {money_prose}."
    elif lift_neg:
        headline = (
            f"Free delivery cut night orders {fmt_pct_1(abs(lift_val))}; "
            "no clear money change."
        )
    elif net_loss:
        headline = f"Free delivery lost {money_prose}, with no clear order change."
    elif net_gain:
        headline = f"Free delivery earned {money_prose}, with no clear order change."
    else:
        headline = "Free delivery shows no clear change in orders or money."

    # 4 plain rows strictly following 95% confidence intervals
    row_orders_val = (
        fmt_pct_1(lift_val, signed=True)
        if (lift_pos or lift_neg)
        else "No clear change"
    )
    row_users_val = (
        fmt_pct_1(float(conv_r["lift_pct"]), signed=True)
        if conv_clear and pd.notna(conv_r["lift_pct"])
        else "No clear change"
    )
    row_aov_val = (
        fmt_inr(float(aov_r["diff"]), decimals=2, signed=True)
        if aov_clear
        else "No clear change"
    )
    if net_loss:
        money_label = "Money lost"
        money_val = money_prose
    elif net_gain:
        money_label = "Money earned"
        money_val = money_prose
    else:
        money_label = "Money impact"
        money_val = "No clear change"

    rows = [
        {"label": "Night orders", "value": row_orders_val},
        {"label": "Users who ordered at night", "value": row_users_val},
        {"label": "Order value", "value": row_aov_val},
        {"label": money_label, "value": money_val},
    ]

    # Dynamic early (Weeks 9-10) vs late (Weeks 13-16) pooled lift caption when both are in range
    eff_s, eff_e = exp["eff_weeks"]
    decay_caption = ""
    if eff_s <= 9 and eff_e >= 16:
        n_free = exp["n_free"]
        n_ctrl = exp["n_control"]
        sub = orders_df.loc[
            orders_df["since_launch"]
            & orders_df["is_night"]
            & orders_df["city"].isin(cities)
        ]
        early_sub = sub[sub["week"].isin([9, 10])]
        late_sub = sub[sub["week"].isin([13, 14, 15, 16])]
        ef = early_sub.loc[early_sub["experiment_group"] == "free_delivery"].groupby("customer_code").size().to_numpy(dtype=float) / 2.0
        ec = early_sub.loc[early_sub["experiment_group"] == "control"].groupby("customer_code").size().to_numpy(dtype=float) / 2.0
        lf = late_sub.loc[late_sub["experiment_group"] == "free_delivery"].groupby("customer_code").size().to_numpy(dtype=float) / 4.0
        lc = late_sub.loc[late_sub["experiment_group"] == "control"].groupby("customer_code").size().to_numpy(dtype=float) / 4.0
        e_st = _welch_from_active(ef, n_free, ec, n_ctrl, compute_lift=True)
        l_st = _welch_from_active(lf, n_free, lc, n_ctrl, compute_lift=True)
        if pd.notna(e_st["lift_pct"]) and pd.notna(l_st["lift_pct"]):
            decay_caption = (
                f"The extra orders faded from {e_st['lift_pct']:.1f}% in weeks 9–10 "
                f"to {l_st['lift_pct']:.1f}% in weeks 13–16."
            )

    return {
        "headline": headline,
        "rows": rows,
        "decay_caption": decay_caption,
        "lift_above_zero": lift_pos,
        "lift_below_zero": lift_neg,
        "net_below_zero": net_loss,
        "net_above_zero": net_gain,
    }


def build_explore_headline(df: pd.DataFrame) -> str:
    """Return a 1-sentence <=12-word headline with 1 figure for Explore."""
    n = len(df)
    if n == 0:
        return "No orders match this selection."
    c = float(df["contribution"].sum()) / n
    verb = "earn" if c >= 0 else "lose"
    return f"Selected orders {verb} {fmt_inr(abs(c))} each; pick a city below."


def build_experiment_headline(exp: dict[str, Any]) -> str:
    """Generate a dynamic one-line executive answer for the Experiment view."""
    if exp.get("status") != "ok":
        return "Experiment results require at least one city and post-launch weeks (Weeks 9-16)."

    ord_row = exp["arm_table"].set_index("metric_key").loc["night_orders"]
    w = exp["waiver"]
    eff_s, eff_e = exp["eff_weeks"]
    net_c = w["net_contrib_effect_c_inr"]
    verb = "reduces" if net_c < 0 else "increases"
    return (
        f"Free night delivery lifts night orders by {fmt_pct(ord_row['lift_pct'], signed=True)} "
        f"(95% CI: {fmt_pct(ord_row['lift_ci_low_pct'], signed=True)} to "
        f"{fmt_pct(ord_row['lift_ci_high_pct'], signed=True)}, p {fmt_p_value(ord_row['p_value'])}) "
        f"across {exp['n_assigned_total']:,} assigned users in Weeks {eff_s}-{eff_e}, "
        f"but {verb} before-store contribution by {fmt_rs(net_c, signed=True)}."
    )


# ---------------------------------------------------------------------------
# View 4: Drill-down (City -> Store -> Orders)
# ---------------------------------------------------------------------------

def _group_drilldown_summary(
    df: pd.DataFrame, group_cols: list[str]
) -> pd.DataFrame:
    """Shared aggregator for Level-1 City and Level-2 Store drill-down tables."""
    if df.empty:
        return pd.DataFrame()

    rows: list[dict[str, Any]] = []
    for keys, sub in df.groupby(group_cols, observed=True):
        if not isinstance(keys, tuple):
            keys = (keys,)
        n = len(sub)
        gross_gmv = float(sub["gmv"].sum())
        net_gmv = float(sub["net_gmv"].sum())
        contrib = float(sub["contribution"].sum())
        night_sub = sub.loc[sub["is_night"]]
        night_contrib_po = (
            float(night_sub["contribution"].sum()) / len(night_sub)
            if len(night_sub) > 0
            else float("nan")
        )
        _, _, repeat_pct = _repeat_stats_from_codes(
            sub["customer_code"].to_numpy()
        )
        row = dict(zip(group_cols, keys))
        row.update(
            {
                "orders": int(n),
                "night_share_pct": 100.0 * float(sub["is_night"].mean()),
                "gross_gmv": gross_gmv,
                "net_gmv": net_gmv,
                "aov": gross_gmv / n,
                "contribution_per_order": contrib / n,
                "night_contribution_per_order": night_contrib_po,
                "repeat_rate_pct": repeat_pct,
                "on_time_pct": 100.0 * float(sub["is_on_time"].mean()),
            }
        )
        rows.append(row)
    return pd.DataFrame(rows)


def compute_drilldown_city_table(df: pd.DataFrame) -> pd.DataFrame:
    """Level 1 drill-down: City summary ranked by Net GMV descending (matches Q2)."""
    tbl = _group_drilldown_summary(df, ["city"])
    if tbl.empty:
        return tbl
    return tbl.sort_values("net_gmv", ascending=False).reset_index(drop=True)


def compute_drilldown_store_table(
    df: pd.DataFrame, selected_city: str = "All selected cities"
) -> pd.DataFrame:
    """Level 2 drill-down: Store summary within selected city (or all selected cities)."""
    sub = (
        df
        if selected_city == "All selected cities"
        else df.loc[df["city"] == selected_city]
    )
    tbl = _group_drilldown_summary(sub, ["store_id", "city", "night_enabled"])
    if tbl.empty:
        return tbl
    return tbl.sort_values(
        ["orders", "store_id"], ascending=[False, True]
    ).reset_index(drop=True)


def paginate_orders(
    df: pd.DataFrame,
    selected_city: str = "All selected cities",
    selected_store: str = "All stores in selection",
    page: int = 1,
    page_size: int = 50,
) -> tuple[pd.DataFrame, pd.DataFrame, int, int]:
    """Level 3 drill-down: filter to city/store and return (page_df, full_slice, total_rows, total_pages)."""
    sub = df
    if selected_city != "All selected cities":
        sub = sub.loc[sub["city"] == selected_city]
    if selected_store != "All stores in selection":
        sub = sub.loc[sub["store_id"] == selected_store]

    total_rows = len(sub)
    total_pages = max(1, (total_rows + page_size - 1) // page_size)
    safe_page = max(1, min(page, total_pages))
    start = (safe_page - 1) * page_size
    end = start + page_size
    return sub.iloc[start:end], sub, total_rows, total_pages


def build_drilldown_headline(
    df: pd.DataFrame,
    selected_city: str = "All selected cities",
    selected_store: str = "All stores in selection",
) -> str:
    """Generate a dynamic one-line answer for the Drill-down view."""
    sub = df
    scope = "All selected cities"
    if selected_city != "All selected cities":
        sub = sub.loc[sub["city"] == selected_city]
        scope = selected_city
    if selected_store != "All stores in selection":
        sub = sub.loc[sub["store_id"] == selected_store]
        scope = f"Store {selected_store} ({selected_city})" if selected_city != "All selected cities" else f"Store {selected_store}"

    n = len(sub)
    if n == 0:
        return f"No delivered orders match {scope} under the active filters."
    net_gmv = float(sub["net_gmv"].sum())
    contrib = float(sub["contribution"].sum()) / n
    return (
        f"{scope}: {n:,} delivered orders, {fmt_rs(net_gmv)} net GMV, "
        f"{fmt_rs(contrib, signed=True)}/order contribution."
    )


# ---------------------------------------------------------------------------
# Theme-safe Plotly chart builders (no hard-coded text or surface colors)
# ---------------------------------------------------------------------------

def _apply_clean_layout(
    fig: go.Figure,
    *,
    y_title: str = "",
    x_title: str = "",
    height: int = 320,
    show_legend: bool = True,
) -> go.Figure:
    """Apply minimal light-only editorial styling matching #E9EBEE canvas and IBM Plex Sans."""
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="IBM Plex Sans, sans-serif", color=TEXT_COLOR, size=12),
        height=height,
        margin=dict(l=8, r=8, t=28, b=24),
        showlegend=show_legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        xaxis=dict(title=x_title, showgrid=False, linecolor=BORDER_COLOR),
        yaxis=dict(
            title=y_title,
            gridcolor=BORDER_COLOR,
            zeroline=True,
            zerolinecolor=BORDER_COLOR,
        ),
        hovermode="x unified",
    )
    return fig


def make_weekly_trend_figure(
    weekly_df: pd.DataFrame,
    metric_mode: str,
    week_range: tuple[int, int],
) -> go.Figure:
    """Weekly Night vs Day trend chart with vertical Launch (Week 9) marker."""
    fig = go.Figure()
    y_col = "orders" if metric_mode == "Orders" else "contribution_per_order"
    y_title = "Delivered orders" if metric_mode == "Orders" else "Left over per order (₹)"
    hover_fmt = "%{y:,}" if metric_mode == "Orders" else "₹%{y:,.2f}"

    for period, color in [("Night", NIGHT_COLOR), ("Day", DAY_COLOR)]:
        sub = weekly_df[weekly_df["period"] == period]
        if sub.empty:
            continue
        fig.add_trace(
            go.Scatter(
                x=sub["week"],
                y=sub[y_col],
                mode="lines+markers",
                name=period,
                line=dict(color=color, width=2.4),
                marker=dict(size=6, color=color),
                hovertemplate=f"{period}: {hover_fmt}<extra></extra>",
            )
        )

    w_start, w_end = week_range
    if w_start <= LAUNCH_WEEK <= w_end:
        fig.add_vline(
            x=LAUNCH_WEEK,
            line_dash="dash",
            line_color=MUTED_COLOR,
            line_width=1.3,
            annotation_text="Launch (Week 9)",
            annotation_position="top right",
            annotation_font_color=MUTED_COLOR,
        )

    _apply_clean_layout(fig, y_title=y_title, x_title="Week", height=300)
    fig.update_xaxes(dtick=1)
    return fig


def make_weekly_lift_bar_figure(weekly_lift_df: pd.DataFrame) -> go.Figure:
    """Vertical weekly lift bars in Night indigo with thin 95% CI whiskers and 1-dec labels."""
    x_labels = [f"Week {int(w)}" for w in weekly_lift_df["week"]]
    y_vals = weekly_lift_df["lift_pct"].to_numpy(dtype=float)
    ci_lo = weekly_lift_df["lift_ci_low_pct"].to_numpy(dtype=float)
    ci_hi = weekly_lift_df["lift_ci_high_pct"].to_numpy(dtype=float)
    err_plus = np.maximum(0.0, ci_hi - y_vals)
    err_minus = np.maximum(0.0, y_vals - ci_lo)

    fig = go.Figure(
        go.Bar(
            x=x_labels,
            y=y_vals,
            marker=dict(color=NIGHT_COLOR, line=dict(width=0)),
            error_y=dict(
                type="data",
                symmetric=False,
                array=err_plus,
                arrayminus=err_minus,
                color=MUTED_COLOR,
                thickness=1.2,
                width=4,
            ),
            customdata=np.stack(
                [ci_lo, ci_hi, weekly_lift_df["p_value"].to_numpy(dtype=float)],
                axis=-1,
            ),
            hovertemplate=(
                "%{x}<br>Extra orders: %{y:+.1f}%<br>"
                "95% CI: [%{customdata[0]:+.1f}%, %{customdata[1]:+.1f}%]<br>"
                "p = %{customdata[2]:.4f}<extra></extra>"
            ),
        )
    )

    # Place 1-decimal percentage labels cleanly above the upper whisker (or below negative bars)
    y_max_top = float(np.nanmax(np.maximum(y_vals, ci_hi))) if len(y_vals) else 40.0
    y_min_bot = float(np.nanmin(np.minimum(y_vals, ci_lo))) if len(y_vals) else 0.0
    span = max(y_max_top - min(0.0, y_min_bot), 10.0)
    pad = 0.06 * span

    for lbl, yv, hi, lo in zip(x_labels, y_vals, ci_hi, ci_lo):
        if np.isnan(yv):
            continue
        text_str = f"{0.0:.1f}%" if abs(yv) < 0.05 else f"{yv:.1f}%"
        y_pos = max(yv, hi if np.isfinite(hi) else yv) + pad
        fig.add_annotation(
            x=lbl,
            y=y_pos,
            text=text_str,
            showarrow=False,
            font=dict(family="IBM Plex Sans, sans-serif", size=11, color=MUTED_COLOR),
            yanchor="bottom",
        )

    fig.add_hline(y=0.0, line_color=BORDER_COLOR, line_width=1.2)
    _apply_clean_layout(fig, height=290, show_legend=False)
    fig.update_layout(
        margin=dict(l=4, r=4, t=22, b=28),
        hovermode="closest",
        bargap=0.22,
    )
    fig.update_xaxes(showline=False, tickfont=dict(size=12, color=MUTED_COLOR))
    fig.update_yaxes(
        visible=False,
        range=[min(-2.0, y_min_bot - pad), y_max_top + 2.4 * pad],
    )
    return fig


def make_waterfall_figure(
    waterfall_df: pd.DataFrame,
    accent_color: str = NIGHT_COLOR,
) -> go.Figure:
    """GMV-to-contribution per-order waterfall chart."""
    vals = waterfall_df["amount"].tolist()
    labels = [
        f"Rs {v:,.1f}" if m in ("absolute", "total") else f"{v:+,.1f}"
        for v, m in zip(vals, waterfall_df["measure"])
    ]
    fig = go.Figure(
        go.Waterfall(
            x=waterfall_df["step"],
            y=vals,
            measure=waterfall_df["measure"],
            text=labels,
            textposition="outside",
            increasing=dict(marker=dict(color=POSITIVE_COLOR)),
            decreasing=dict(marker=dict(color=NEGATIVE_COLOR)),
            totals=dict(marker=dict(color=accent_color)),
            connector=dict(line=dict(color=NEUTRAL_COLOR, width=1, dash="dot")),
            hovertemplate="%{x}: Rs %{y:,.2f}<extra></extra>",
        )
    )
    _apply_clean_layout(
        fig,
        y_title="Rs per order",
        height=370,
        show_legend=False,
    )
    fig.update_layout(hovermode="closest")
    fig.update_yaxes(automargin=True)
    return fig


def make_city_hour_heatmap_figure(
    val_pivot: pd.DataFrame,
    cnt_pivot: pd.DataFrame,
) -> go.Figure:
    """City x Hour band contribution/order diverging heatmap centered at Rs 0."""
    z = val_pivot.to_numpy(dtype=float)
    cnts = cnt_pivot.to_numpy(dtype=float)

    text_grid: list[list[str]] = []
    hover_grid: list[list[str]] = []
    for i, city in enumerate(val_pivot.index):
        t_row: list[str] = []
        h_row: list[str] = []
        for j, band in enumerate(val_pivot.columns):
            v = z[i, j]
            c = cnts[i, j]
            if np.isnan(v):
                t_row.append("-")
                h_row.append(f"{city} | {band}<br>No orders")
            else:
                t_row.append(f"{v:+.0f}")
                h_row.append(
                    f"{city} | {band}<br>Contribution: {fmt_rs(v, signed=True)}/order"
                    f"<br>Orders: {int(c):,}"
                )
        text_grid.append(t_row)
        hover_grid.append(h_row)

    finite_vals = z[np.isfinite(z)]
    max_abs = float(np.max(np.abs(finite_vals))) if len(finite_vals) > 0 else 100.0
    max_abs = max(max_abs, 1.0)

    fig = go.Figure(
        go.Heatmap(
            z=z,
            x=list(val_pivot.columns),
            y=list(val_pivot.index),
            text=text_grid,
            texttemplate="%{text}",
            customdata=hover_grid,
            hovertemplate="%{customdata}<extra></extra>",
            colorscale=[
                [0.0, "#A3463A"],
                [0.35, "#D99B93"],
                [0.5, "#E9EBEE"],
                [0.65, "#93B8A2"],
                [1.0, "#3F6B52"],
            ],
            zmid=0.0,
            zmin=-max_abs,
            zmax=max_abs,
            colorbar=dict(title="₹ / order"),
        )
    )
    _apply_clean_layout(fig, height=320, show_legend=False)
    fig.update_layout(hovermode="closest")
    fig.update_yaxes(autorange="reversed")
    return fig


def make_weekly_lift_figure(weekly_lift_df: pd.DataFrame) -> go.Figure:
    """Weekly experiment % lift in night orders per assigned user with 95% CI bars."""
    err_plus = (
        weekly_lift_df["lift_ci_high_pct"] - weekly_lift_df["lift_pct"]
    ).to_numpy(dtype=float)
    err_minus = (
        weekly_lift_df["lift_pct"] - weekly_lift_df["lift_ci_low_pct"]
    ).to_numpy(dtype=float)

    fig = go.Figure(
        go.Scatter(
            x=weekly_lift_df["week"],
            y=weekly_lift_df["lift_pct"],
            mode="lines+markers",
            name="Lift % (Free vs Control)",
            line=dict(color=NIGHT_COLOR, width=2.5),
            marker=dict(size=7, color=NIGHT_COLOR),
            error_y=dict(
                type="data",
                symmetric=False,
                array=err_plus,
                arrayminus=err_minus,
                color=NIGHT_COLOR,
                thickness=1.5,
                width=5,
            ),
            customdata=np.stack(
                [
                    weekly_lift_df["lift_ci_low_pct"],
                    weekly_lift_df["lift_ci_high_pct"],
                    weekly_lift_df["p_value"],
                ],
                axis=-1,
            ),
            hovertemplate=(
                "Week %{x}<br>Lift: %{y:+.2f}%<br>"
                "95% CI: [%{customdata[0]:+.2f}%, %{customdata[1]:+.2f}%]<br>"
                "p = %{customdata[2]:.4f}<extra></extra>"
            ),
        )
    )
    fig.add_hline(y=0.0, line_dash="dash", line_color=NEUTRAL_COLOR, line_width=1.5)
    _apply_clean_layout(
        fig,
        y_title="Night orders / user lift (%)",
        x_title="Post-launch week",
        height=330,
        show_legend=False,
    )
    fig.update_xaxes(dtick=1)
    return fig


def make_waiver_decomp_figure(waiver: dict[str, Any]) -> go.Figure:
    """Algebraic decomposition of waiver net effect: (a) + (b) + (mix) = (c)."""
    steps = [
        "(a) Fees given up<br>(baseline orders)",
        "(b) Incremental<br>order margin",
        "(mix) Non-fee<br>mix residual",
        "(c) Net before-store<br>effect",
    ]
    vals = [
        waiver["inframarginal_fees_given_up_a_inr"],
        waiver["incremental_orders_contrib_b_inr"],
        waiver["non_fee_mix_residual_inr"],
        waiver["net_contrib_effect_c_inr"],
    ]
    measures = ["relative", "relative", "relative", "total"]
    labels = [fmt_rs(v, decimals=0, signed=True) for v in vals]

    fig = go.Figure(
        go.Waterfall(
            x=steps,
            y=vals,
            measure=measures,
            text=labels,
            textposition="outside",
            increasing=dict(marker=dict(color=POSITIVE_COLOR)),
            decreasing=dict(marker=dict(color=NEGATIVE_COLOR)),
            totals=dict(marker=dict(color=NIGHT_COLOR)),
            connector=dict(line=dict(color=NEUTRAL_COLOR, width=1, dash="dot")),
            hovertemplate="%{x}: Rs %{y:,.2f}<extra></extra>",
        )
    )
    fig.add_hline(y=0.0, line_dash="dot", line_color=NEUTRAL_COLOR, line_width=1.0)
    _apply_clean_layout(
        fig,
        y_title="Total Rs (free_delivery arm)",
        height=330,
        show_legend=False,
    )
    fig.update_layout(hovermode="closest")
    return fig


def build_forecast_headline(
    forecast_df: pd.DataFrame,
    backtest_df: pd.DataFrame,
    city: str,
) -> tuple[str, str]:
    """Generate an editorial <=12-word headline and subline for the Forecast view."""
    sub = forecast_df[(forecast_df["city"] == city) & (forecast_df["kind"] == "forecast")]
    if sub.empty:
        return (f"No forecast available for {city}.", "")

    mean_daily = float(sub["value"].mean())
    total_28d = float(sub["value"].sum())
    start_dt = pd.Timestamp(sub["date"].min())
    end_dt = pd.Timestamp(sub["date"].max())
    sel_rows = backtest_df[
        (backtest_df["city"] == "All cities") & (backtest_df["is_selected"].astype(bool))
    ]
    model_label = (
        str(sel_rows["model_label"].iloc[0])
        if not sel_rows.empty
        else str(sub["model"].iloc[0])
    )
    pooled_mae = float(sel_rows["mae"].iloc[0]) if not sel_rows.empty else float("nan")

    headline = f"{city}: about {int(round(mean_daily)):,} night orders a day expected"
    subline = (
        f"28-day forecast ({start_dt.strftime('%d %b')} – {end_dt.strftime('%d %b %Y')}), "
        f"{total_28d:,.0f} point total. Model: {model_label} "
        f"(selected on pooled 14-day holdout MAE: {pooled_mae:.2f} orders/day)."
    )
    return headline, subline


def make_forecast_figure(forecast_df: pd.DataFrame, city: str) -> go.Figure:
    """Actual daily night orders + 28-day forecast with 95% shaded prediction band."""
    sub = forecast_df[forecast_df["city"] == city].sort_values("date")
    actual = sub[sub["kind"] == "actual"]
    fc = sub[sub["kind"] == "forecast"]

    fig = go.Figure()

    if not fc.empty:
        # Shaded 95% daily prediction interval band
        fig.add_trace(
            go.Scatter(
                x=fc["date"],
                y=fc["hi95"],
                mode="lines",
                line=dict(width=0),
                showlegend=False,
                hoverinfo="skip",
                name="95% upper",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=fc["date"],
                y=fc["lo95"],
                mode="lines",
                line=dict(width=0),
                fill="tonexty",
                fillcolor="rgba(69, 78, 158, 0.16)",
                name="95% daily interval",
                hoverinfo="skip",
            )
        )

    if not actual.empty:
        fig.add_trace(
            go.Scatter(
                x=actual["date"],
                y=actual["value"],
                mode="lines",
                name="Actual",
                line=dict(color=TEXT_COLOR, width=2.0),
                hovertemplate="%{x|%d %b %Y}<br>Actual: %{y:.0f} night orders<extra></extra>",
            )
        )

    if not fc.empty:
        fig.add_trace(
            go.Scatter(
                x=fc["date"],
                y=fc["value"],
                mode="lines",
                name="Forecast",
                line=dict(color=NIGHT_COLOR, width=2.4),
                customdata=np.stack(
                    [
                        fc["lo95"].to_numpy(dtype=float),
                        fc["hi95"].to_numpy(dtype=float),
                    ],
                    axis=-1,
                ),
                hovertemplate=(
                    "%{x|%d %b %Y}<br>Forecast: %{y:.1f} night orders<br>"
                    "95% interval: [%{customdata[0]:.0f}, %{customdata[1]:.0f}]"
                    "<extra></extra>"
                ),
            )
        )

    if not actual.empty:
        cutoff = pd.Timestamp(actual["date"].max())
        cutoff_iso = cutoff.strftime("%Y-%m-%d")
        fig.add_shape(
            type="line",
            x0=cutoff_iso,
            x1=cutoff_iso,
            y0=0,
            y1=1,
            yref="paper",
            line=dict(color=MUTED_COLOR, width=1.3, dash="dash"),
        )
        fig.add_annotation(
            x=cutoff_iso,
            y=1.0,
            yref="paper",
            text=f"Last data ({cutoff.strftime('%d %b')})",
            showarrow=False,
            xanchor="right",
            xshift=-6,
            yanchor="top",
            font=dict(family="IBM Plex Sans, sans-serif", size=11, color=MUTED_COLOR),
        )

    _apply_clean_layout(
        fig,
        y_title="Delivered night orders / day",
        x_title="",
        height=340,
        show_legend=True,
    )
    fig.update_yaxes(rangemode="tozero")
    return fig
