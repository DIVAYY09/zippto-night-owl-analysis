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
EXP_GROUP_OPTIONS = ["All", "free_delivery", "control"]
EXP_GROUP_LABELS = {
    "All": "All groups",
    "free_delivery": "Free delivery (Rs 0 night)",
    "control": "Control (Rs 25 night)",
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

# Two accents legible in both Light and Dark themes (no hard-coded text/surface colors).
NIGHT_COLOR = "#6366F1"
DAY_COLOR = "#D97706"
POSITIVE_COLOR = "#0D9488"
NEGATIVE_COLOR = "#DC2626"
NEUTRAL_COLOR = "#64748B"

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
    height: int = 340,
    show_legend: bool = True,
) -> go.Figure:
    """Apply minimal transparent styling so Streamlit's native Light/Dark theme styles text & grids."""
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=height,
        margin=dict(l=12, r=12, t=36, b=16),
        showlegend=show_legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        xaxis=dict(title=x_title, showgrid=False),
        yaxis=dict(title=y_title, zeroline=True),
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
    y_title = "Delivered orders" if metric_mode == "Orders" else "Contribution / order (Rs)"
    hover_fmt = "%{y:,}" if metric_mode == "Orders" else "Rs %{y:,.2f}"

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
                line=dict(color=color, width=2.5),
                marker=dict(size=6, color=color),
                hovertemplate=f"{period}: {hover_fmt}<extra></extra>",
            )
        )

    w_start, w_end = week_range
    if w_start <= LAUNCH_WEEK <= w_end:
        fig.add_vline(
            x=LAUNCH_WEEK,
            line_dash="dash",
            line_color=NEUTRAL_COLOR,
            line_width=1.5,
            annotation_text="Launch (Wk 9)",
            annotation_position="top right",
        )

    _apply_clean_layout(fig, y_title=y_title, x_title="Week (Launch = Week 9)")
    fig.update_xaxes(dtick=1)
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
                [0.0, "#B91C1C"],
                [0.35, "#F87171"],
                [0.5, "#94A3B8"],
                [0.65, "#2DD4BF"],
                [1.0, "#0F766E"],
            ],
            zmid=0.0,
            zmin=-max_abs,
            zmax=max_abs,
            colorbar=dict(title="Rs / order"),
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
