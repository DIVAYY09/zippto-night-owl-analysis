"""Unit economics, break-even, robustness, and counterfactual metrics (Phase 2).

All functions operate on the cleaned DuckDB connection created by
`src.pipeline.load_raw_tables` + `src.pipeline.run_cleaning`, sourcing order-level
rows from `orders_fact` and night store fixed costs from `store_nights` (so any
empty store-nights are always included in totals).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

HOUR_BAND_ORDER = [
    "Night 00-04",
    "Morning 04-12",
    "Afternoon 12-17",
    "Evening 17-21",
    "Late 21-24",
]

CITY_ORDER = ["Bengaluru", "Mumbai", "Gurugram", "Hyderabad"]


def _get_cost_params(con: duckdb.DuckDBPyConnection) -> dict[str, float]:
    """Read cost parameters from the DuckDB `cost_params` table."""
    row = con.execute(
        """
        SELECT
            gross_margin_on_goods,
            packaging_cost_per_order,
            night_store_cost_per_store_per_night_inr
        FROM cost_params
        """
    ).fetchone()
    return {
        "gross_margin_on_goods": float(row[0]),
        "packaging_cost_per_order": float(row[1]),
        "night_store_cost_per_store_per_night_inr": float(row[2]),
    }


def _add_per_order_waterfall_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Add per-order waterfall columns from total columns (safe for zero orders)."""
    out = df.copy()
    orders = out["orders"].astype(float)
    denom = orders.where(orders > 0, np.nan)

    out["contrib_before_store_total"] = (
        out["net_revenue_total"]
        - out["rider_cost_total"]
        - out["packaging_cost_total"]
    )
    out["contribution_total"] = (
        out["contrib_before_store_total"] - out["night_store_cost_total"]
    )

    out["gmv_per_order"] = out["gmv_total"] / denom
    out["discount_per_order"] = out["discount_total"] / denom
    out["delivery_fee_per_order"] = out["delivery_fee_total"] / denom
    out["net_revenue_per_order"] = out["net_revenue_total"] / denom
    out["rider_cost_per_order"] = out["rider_cost_total"] / denom
    out["packaging_cost_per_order"] = out["packaging_cost_total"] / denom
    out["night_store_cost_per_order"] = out["night_store_cost_total"] / denom
    out["contrib_before_store_per_order"] = out["contrib_before_store_total"] / denom
    out["contribution_per_order"] = out["contribution_total"] / denom
    return out


def compute_waterfall(con: duckdb.DuckDBPyConnection) -> dict[str, pd.DataFrame]:
    """Compute post-launch per-order and total-Rs waterfalls.

    Returns a dict with four DataFrames:
    - `night_vs_day`: Night vs Day overall (since launch)
    - `by_hour_band`: 5 IST hour bands overall (since launch)
    - `by_city_period`: City x (Night, Day) (since launch)
    - `by_city_hour_band`: City x Hour Band (since launch)

    Night store cost always comes from `store_nights` so empty store-nights count.
    """
    night_vs_day = con.execute(
        """
        WITH base AS (
            SELECT
                CASE WHEN is_night THEN 'Night' ELSE 'Day' END AS period,
                COUNT(*) AS orders,
                SUM(gmv) AS gmv_total,
                SUM(discount) AS discount_total,
                SUM(delivery_fee) AS delivery_fee_total,
                SUM(net_revenue) AS net_revenue_total,
                SUM(rider_cost) AS rider_cost_total,
                SUM(packaging_cost) AS packaging_cost_total
            FROM orders_fact
            WHERE since_launch
            GROUP BY 1
        ),
        sc AS (
            SELECT COALESCE(SUM(night_store_cost_total), 0.0) AS total_sc
            FROM store_nights
        )
        SELECT
            b.period,
            b.orders,
            b.gmv_total,
            b.discount_total,
            b.delivery_fee_total,
            b.net_revenue_total,
            b.rider_cost_total,
            b.packaging_cost_total,
            CASE WHEN b.period = 'Night' THEN sc.total_sc ELSE 0.0 END AS night_store_cost_total
        FROM base b
        CROSS JOIN sc
        ORDER BY CASE WHEN b.period = 'Night' THEN 0 ELSE 1 END
        """
    ).fetchdf()
    night_vs_day = _add_per_order_waterfall_columns(night_vs_day)

    by_hour_band = con.execute(
        """
        WITH base AS (
            SELECT
                hour_band,
                COUNT(*) AS orders,
                SUM(gmv) AS gmv_total,
                SUM(discount) AS discount_total,
                SUM(delivery_fee) AS delivery_fee_total,
                SUM(net_revenue) AS net_revenue_total,
                SUM(rider_cost) AS rider_cost_total,
                SUM(packaging_cost) AS packaging_cost_total
            FROM orders_fact
            WHERE since_launch
            GROUP BY 1
        ),
        sc AS (
            SELECT COALESCE(SUM(night_store_cost_total), 0.0) AS total_sc
            FROM store_nights
        )
        SELECT
            b.hour_band,
            b.orders,
            b.gmv_total,
            b.discount_total,
            b.delivery_fee_total,
            b.net_revenue_total,
            b.rider_cost_total,
            b.packaging_cost_total,
            CASE WHEN b.hour_band = 'Night 00-04' THEN sc.total_sc ELSE 0.0 END AS night_store_cost_total
        FROM base b
        CROSS JOIN sc
        """
    ).fetchdf()
    by_hour_band["hour_band"] = pd.Categorical(
        by_hour_band["hour_band"], categories=HOUR_BAND_ORDER, ordered=True
    )
    by_hour_band = by_hour_band.sort_values("hour_band").reset_index(drop=True)
    by_hour_band["hour_band"] = by_hour_band["hour_band"].astype(str)
    by_hour_band = _add_per_order_waterfall_columns(by_hour_band)

    by_city_period = con.execute(
        """
        WITH base AS (
            SELECT
                city,
                CASE WHEN is_night THEN 'Night' ELSE 'Day' END AS period,
                COUNT(*) AS orders,
                SUM(gmv) AS gmv_total,
                SUM(discount) AS discount_total,
                SUM(delivery_fee) AS delivery_fee_total,
                SUM(net_revenue) AS net_revenue_total,
                SUM(rider_cost) AS rider_cost_total,
                SUM(packaging_cost) AS packaging_cost_total
            FROM orders_fact
            WHERE since_launch
            GROUP BY 1, 2
        ),
        sc AS (
            SELECT
                city,
                COALESCE(SUM(night_store_cost_total), 0.0) AS city_sc
            FROM store_nights
            GROUP BY 1
        )
        SELECT
            b.city,
            b.period,
            b.orders,
            b.gmv_total,
            b.discount_total,
            b.delivery_fee_total,
            b.net_revenue_total,
            b.rider_cost_total,
            b.packaging_cost_total,
            CASE WHEN b.period = 'Night' THEN COALESCE(sc.city_sc, 0.0) ELSE 0.0 END AS night_store_cost_total
        FROM base b
        LEFT JOIN sc ON b.city = sc.city
        ORDER BY b.period DESC, b.city
        """
    ).fetchdf()
    by_city_period = _add_per_order_waterfall_columns(by_city_period)

    by_city_hour_band = con.execute(
        """
        WITH base AS (
            SELECT
                city,
                hour_band,
                COUNT(*) AS orders,
                SUM(gmv) AS gmv_total,
                SUM(discount) AS discount_total,
                SUM(delivery_fee) AS delivery_fee_total,
                SUM(net_revenue) AS net_revenue_total,
                SUM(rider_cost) AS rider_cost_total,
                SUM(packaging_cost) AS packaging_cost_total
            FROM orders_fact
            WHERE since_launch
            GROUP BY 1, 2
        ),
        sc AS (
            SELECT
                city,
                COALESCE(SUM(night_store_cost_total), 0.0) AS city_sc
            FROM store_nights
            GROUP BY 1
        )
        SELECT
            b.city,
            b.hour_band,
            b.orders,
            b.gmv_total,
            b.discount_total,
            b.delivery_fee_total,
            b.net_revenue_total,
            b.rider_cost_total,
            b.packaging_cost_total,
            CASE WHEN b.hour_band = 'Night 00-04' THEN COALESCE(sc.city_sc, 0.0) ELSE 0.0 END AS night_store_cost_total
        FROM base b
        LEFT JOIN sc ON b.city = sc.city
        """
    ).fetchdf()
    by_city_hour_band["hour_band"] = pd.Categorical(
        by_city_hour_band["hour_band"], categories=HOUR_BAND_ORDER, ordered=True
    )
    by_city_hour_band = by_city_hour_band.sort_values(
        ["city", "hour_band"]
    ).reset_index(drop=True)
    by_city_hour_band["hour_band"] = by_city_hour_band["hour_band"].astype(str)
    by_city_hour_band = _add_per_order_waterfall_columns(by_city_hour_band)

    return {
        "night_vs_day": night_vs_day,
        "by_hour_band": by_hour_band,
        "by_city_period": by_city_period,
        "by_city_hour_band": by_city_hour_band,
    }


def compute_night_by_hour(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Compute night economics for IST hours 0, 1, 2, 3.

    Includes:
    - Orders and orders per store-night
    - Contribution before store cost (per order and total Rs)
    - Contribution after store cost using pre-allocated store-night cost from `orders_fact`
    - Illustrative equal-hour store-cost split (Rs 2,300 / 4 = Rs 575 per store-hour)
      showing which hours cover an equal 1/4 share of night store cost.
    """
    sn_totals = con.execute(
        """
        SELECT
            COUNT(*) AS total_store_nights,
            COALESCE(SUM(night_store_cost_total), 0.0) AS total_night_store_cost
        FROM store_nights
        """
    ).fetchone()
    total_store_nights = int(sn_totals[0])
    total_night_store_cost = float(sn_totals[1])
    equal_hour_store_cost = total_night_store_cost / 4.0

    df = con.execute(
        """
        SELECT
            ist_hour,
            COUNT(*) AS orders,
            SUM(gmv) AS gmv_total,
            SUM(delivery_fee) AS delivery_fee_total,
            SUM(net_revenue) AS net_revenue_total,
            SUM(rider_cost) AS rider_cost_total,
            SUM(packaging_cost) AS packaging_cost_total,
            SUM(net_revenue - rider_cost - packaging_cost) AS contrib_before_store_total,
            SUM(night_store_cost) AS allocated_store_cost_total,
            SUM(contribution) AS contrib_after_store_total
        FROM orders_fact
        WHERE since_launch AND is_night
        GROUP BY ist_hour
        ORDER BY ist_hour
        """
    ).fetchdf()

    denom = df["orders"].astype(float).where(df["orders"] > 0, np.nan)
    df["total_store_nights"] = total_store_nights
    df["orders_per_store_night"] = (
        df["orders"] / total_store_nights if total_store_nights > 0 else np.nan
    )
    df["gmv_per_order"] = df["gmv_total"] / denom
    df["delivery_fee_per_order"] = df["delivery_fee_total"] / denom
    df["rider_cost_per_order"] = df["rider_cost_total"] / denom
    df["contrib_before_store_per_order"] = df["contrib_before_store_total"] / denom
    df["allocated_store_cost_per_order"] = df["allocated_store_cost_total"] / denom
    df["contrib_after_store_per_order"] = df["contrib_after_store_total"] / denom

    # Illustrative equal-hour split: Rs 2,300 / 4 = Rs 575 per store-hour per night.
    df["equal_hour_store_cost_total"] = equal_hour_store_cost
    df["equal_hour_store_cost_per_order"] = equal_hour_store_cost / denom
    df["equal_hour_contrib_after_store_total"] = (
        df["contrib_before_store_total"] - equal_hour_store_cost
    )
    df["equal_hour_contrib_after_store_per_order"] = (
        df["equal_hour_contrib_after_store_total"] / denom
    )
    df["covers_equal_hour_share"] = (
        df["contrib_before_store_total"] >= equal_hour_store_cost
    )
    return df


def compute_store_night_economics(
    con: duckdb.DuckDBPyConnection,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute store-level and city-level night economics and break-even orders/store-night.

    Break-even orders per store-night is evaluated at the fees actually charged:
        breakeven_orders_per_store_night = store_cost_per_night / contrib_before_store_per_order
    Returns `(store_df, city_summary_df)`.
    """
    cost_params = _get_cost_params(con)
    store_cost_per_night = cost_params["night_store_cost_per_store_per_night_inr"]

    store_df = con.execute(
        """
        WITH sn AS (
            SELECT
                store_id,
                city,
                COUNT(*) AS store_nights,
                SUM(CASE WHEN delivered_night_orders = 0 THEN 1 ELSE 0 END) AS empty_store_nights,
                SUM(night_store_cost_total) AS night_store_cost_total
            FROM store_nights
            GROUP BY store_id, city
        ),
        ord AS (
            SELECT
                store_id,
                COUNT(*) AS night_orders,
                SUM(gmv) AS gmv_total,
                SUM(delivery_fee) AS delivery_fee_total,
                SUM(net_revenue) AS net_revenue_total,
                SUM(rider_cost) AS rider_cost_total,
                SUM(packaging_cost) AS packaging_cost_total,
                SUM(net_revenue - rider_cost - packaging_cost) AS contrib_before_store_total
            FROM orders_fact
            WHERE since_launch AND is_night
            GROUP BY store_id
        )
        SELECT
            sn.store_id,
            sn.city,
            sn.store_nights,
            sn.empty_store_nights,
            COALESCE(ord.night_orders, 0) AS night_orders,
            COALESCE(ord.gmv_total, 0.0) AS gmv_total,
            COALESCE(ord.delivery_fee_total, 0.0) AS delivery_fee_total,
            COALESCE(ord.net_revenue_total, 0.0) AS net_revenue_total,
            COALESCE(ord.rider_cost_total, 0.0) AS rider_cost_total,
            COALESCE(ord.packaging_cost_total, 0.0) AS packaging_cost_total,
            COALESCE(ord.contrib_before_store_total, 0.0) AS contrib_before_store_total,
            sn.night_store_cost_total
        FROM sn
        LEFT JOIN ord ON sn.store_id = ord.store_id
        ORDER BY sn.city, sn.store_id
        """
    ).fetchdf()

    def _enrich(df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        denom = out["night_orders"].astype(float).where(out["night_orders"] > 0, np.nan)
        out["orders_per_store_night"] = out["night_orders"] / out["store_nights"]
        out["aov"] = out["gmv_total"] / denom
        out["avg_delivery_fee"] = out["delivery_fee_total"] / denom
        out["contrib_before_store_per_order"] = out["contrib_before_store_total"] / denom
        out["night_store_cost_per_order"] = out["night_store_cost_total"] / denom
        out["contribution_total"] = (
            out["contrib_before_store_total"] - out["night_store_cost_total"]
        )
        out["contribution_per_order"] = out["contribution_total"] / denom
        # Break-even orders per store-night is undefined if pre-store margin <= 0.
        out["breakeven_orders_per_store_night"] = np.where(
            out["contrib_before_store_per_order"] > 0,
            store_cost_per_night / out["contrib_before_store_per_order"],
            np.nan,
        )
        out["gap_to_breakeven_orders_per_store_night"] = (
            out["orders_per_store_night"] - out["breakeven_orders_per_store_night"]
        )
        return out

    store_df = _enrich(store_df)
    store_df = store_df.sort_values(
        ["contribution_per_order", "store_id"], ascending=[False, True]
    ).reset_index(drop=True)

    sum_cols = [
        "store_nights",
        "empty_store_nights",
        "night_orders",
        "gmv_total",
        "delivery_fee_total",
        "net_revenue_total",
        "rider_cost_total",
        "packaging_cost_total",
        "contrib_before_store_total",
        "night_store_cost_total",
    ]
    city_agg = store_df.groupby("city", as_index=False)[sum_cols].sum()
    city_agg["stores"] = store_df.groupby("city")["store_id"].nunique().values
    city_agg = _enrich(city_agg).sort_values(
        "contribution_per_order", ascending=False
    ).reset_index(drop=True)

    overall_row = {col: store_df[col].sum() for col in sum_cols}
    overall_row["city"] = "All Cities"
    overall_row["stores"] = int(store_df["store_id"].nunique())
    overall_df = _enrich(pd.DataFrame([overall_row]))

    city_summary_df = pd.concat([city_agg, overall_df], ignore_index=True)
    return store_df, city_summary_df


def compute_weekly_night_trend(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Compute weekly night orders and contribution per order for weeks 9-16."""
    df = con.execute(
        """
        WITH sn_week AS (
            SELECT
                (DATEDIFF('day', DATE '2026-08-03', night_date) // 7) + 1 AS week,
                MIN(night_date) AS week_start,
                MAX(night_date) AS week_end,
                COUNT(*) AS store_nights,
                SUM(night_store_cost_total) AS night_store_cost_total
            FROM store_nights
            GROUP BY 1
        ),
        ord_week AS (
            SELECT
                week,
                COUNT(*) AS night_orders,
                SUM(gmv) AS gmv_total,
                SUM(net_revenue - rider_cost - packaging_cost) AS contrib_before_store_total
            FROM orders_fact
            WHERE since_launch AND is_night
            GROUP BY 1
        )
        SELECT
            sw.week,
            CAST(sw.week_start AS VARCHAR) AS week_start,
            CAST(sw.week_end AS VARCHAR) AS week_end,
            sw.store_nights,
            COALESCE(ow.night_orders, 0) AS night_orders,
            COALESCE(ow.gmv_total, 0.0) AS gmv_total,
            COALESCE(ow.contrib_before_store_total, 0.0) AS contrib_before_store_total,
            sw.night_store_cost_total
        FROM sn_week sw
        LEFT JOIN ord_week ow ON sw.week = ow.week
        ORDER BY sw.week
        """
    ).fetchdf()

    denom = df["night_orders"].astype(float).where(df["night_orders"] > 0, np.nan)
    df["orders_per_store_night"] = df["night_orders"] / df["store_nights"]
    df["aov"] = df["gmv_total"] / denom
    df["contrib_before_store_per_order"] = df["contrib_before_store_total"] / denom
    df["night_store_cost_per_order"] = df["night_store_cost_total"] / denom
    df["contribution_total"] = (
        df["contrib_before_store_total"] - df["night_store_cost_total"]
    )
    df["contribution_per_order"] = df["contribution_total"] / denom
    return df


def compute_robustness(con: duckdb.DuckDBPyConnection) -> dict[str, pd.DataFrame]:
    """Compute break-even levers, sensitivity sweeps, refund treatments, and fixed-store-cost case."""
    cp = _get_cost_params(con)
    base_gm = cp["gross_margin_on_goods"]
    base_store_cost = cp["night_store_cost_per_store_per_night_inr"]

    city_base = con.execute(
        """
        WITH ord AS (
            SELECT
                city,
                COUNT(*) AS orders,
                SUM(gmv) AS gmv_total,
                SUM(gmv - discount) AS gmv_net_discount_total,
                SUM(delivery_fee) AS delivery_fee_total,
                SUM(net_revenue) AS net_revenue_total,
                SUM(rider_cost) AS rider_cost_total,
                SUM(packaging_cost) AS packaging_cost_total,
                SUM(refund_amount) AS refund_amount_total,
                SUM(net_revenue - rider_cost - packaging_cost) AS contrib_before_store_total
            FROM orders_fact
            WHERE since_launch AND is_night
            GROUP BY city
        ),
        sn AS (
            SELECT
                city,
                COUNT(*) AS store_nights,
                SUM(night_store_cost_total) AS night_store_cost_total
            FROM store_nights
            GROUP BY city
        )
        SELECT
            sn.city,
            COALESCE(ord.orders, 0) AS orders,
            sn.store_nights,
            COALESCE(ord.gmv_total, 0.0) AS gmv_total,
            COALESCE(ord.gmv_net_discount_total, 0.0) AS gmv_net_discount_total,
            COALESCE(ord.delivery_fee_total, 0.0) AS delivery_fee_total,
            COALESCE(ord.net_revenue_total, 0.0) AS net_revenue_total,
            COALESCE(ord.rider_cost_total, 0.0) AS rider_cost_total,
            COALESCE(ord.packaging_cost_total, 0.0) AS packaging_cost_total,
            COALESCE(ord.refund_amount_total, 0.0) AS refund_amount_total,
            COALESCE(ord.contrib_before_store_total, 0.0) AS contrib_before_store_total,
            sn.night_store_cost_total
        FROM sn
        LEFT JOIN ord ON sn.city = ord.city
        ORDER BY sn.city
        """
    ).fetchdf()

    sum_cols = [c for c in city_base.columns if c != "city"]
    overall_row = {c: city_base[c].sum() for c in sum_cols}
    overall_row["city"] = "All Cities"
    base = pd.concat([pd.DataFrame([overall_row]), city_base], ignore_index=True)

    # 1. Exact break-even levers (primary margin, 0% refund deduction)
    breakeven_rows: list[dict[str, Any]] = []
    for _, r in base.iterrows():
        orders = float(r["orders"])
        sn = float(r["store_nights"])
        gmv_net_disc = float(r["gmv_net_discount_total"])
        deliv_fee = float(r["delivery_fee_total"])
        net_rev = float(r["net_revenue_total"])
        rider = float(r["rider_cost_total"])
        pkg = float(r["packaging_cost_total"])
        sc_total = float(r["night_store_cost_total"])
        cbs = float(r["contrib_before_store_total"])
        contrib = cbs - sc_total

        be_store_cost_per_night = cbs / sn if sn > 0 else np.nan
        be_store_cost_pct_change = (
            100.0 * (be_store_cost_per_night / base_store_cost - 1.0)
            if base_store_cost > 0
            else np.nan
        )

        be_gross_margin = (
            (rider + pkg + sc_total - deliv_fee) / gmv_net_disc
            if gmv_net_disc > 0
            else np.nan
        )
        be_gross_margin_pp_change = 100.0 * (be_gross_margin - base_gm)

        be_rider_total = net_rev - pkg - sc_total
        be_rider_per_order = be_rider_total / orders if orders > 0 else np.nan
        actual_rider_per_order = rider / orders if orders > 0 else np.nan
        be_rider_pct_change = (
            100.0 * (be_rider_total / rider - 1.0) if rider > 0 else np.nan
        )

        breakeven_rows.append(
            {
                "scope": r["city"],
                "orders": int(orders),
                "store_nights": int(sn),
                "base_contribution_per_order": contrib / orders if orders > 0 else np.nan,
                "base_contribution_total": contrib,
                "breakeven_store_cost_per_night": be_store_cost_per_night,
                "store_cost_pct_change": be_store_cost_pct_change,
                "breakeven_gross_margin_pct": 100.0 * be_gross_margin,
                "gross_margin_pp_change": be_gross_margin_pp_change,
                "actual_rider_cost_per_order": actual_rider_per_order,
                "breakeven_rider_cost_per_order": be_rider_per_order,
                "rider_cost_pct_change": be_rider_pct_change,
            }
        )
    breakeven_df = pd.DataFrame(breakeven_rows)

    # 2. One-way sensitivity sweeps (overall and by city)
    sc_grid = [0.0, 500.0, 1000.0, 1500.0, 1800.0, 2000.0, 2300.0, 2600.0, 3000.0, 3500.0]
    sc_rows = []
    for _, r in base.iterrows():
        orders = float(r["orders"])
        for sc_rate in sc_grid:
            tot = float(r["contrib_before_store_total"]) - float(r["store_nights"]) * sc_rate
            sc_rows.append(
                {
                    "scope": r["city"],
                    "store_cost_per_night": sc_rate,
                    "contribution_total": tot,
                    "contribution_per_order": tot / orders if orders > 0 else np.nan,
                }
            )
    store_cost_sweep = pd.DataFrame(sc_rows)

    gm_grid = [0.16, 0.18, 0.20, 0.22, 0.24, 0.26, 0.28, 0.30, 0.32, 0.35]
    gm_rows = []
    for _, r in base.iterrows():
        orders = float(r["orders"])
        for gm in gm_grid:
            tot = (
                gm * float(r["gmv_net_discount_total"])
                + float(r["delivery_fee_total"])
                - float(r["rider_cost_total"])
                - float(r["packaging_cost_total"])
                - float(r["night_store_cost_total"])
            )
            gm_rows.append(
                {
                    "scope": r["city"],
                    "gross_margin_pct": round(100.0 * gm, 2),
                    "contribution_total": tot,
                    "contribution_per_order": tot / orders if orders > 0 else np.nan,
                }
            )
    gross_margin_sweep = pd.DataFrame(gm_rows)

    rider_mult_grid = [0.60, 0.70, 0.80, 0.90, 1.00, 1.10, 1.20, 1.30]
    rider_rows = []
    for _, r in base.iterrows():
        orders = float(r["orders"])
        for mult in rider_mult_grid:
            tot = (
                float(r["net_revenue_total"])
                - mult * float(r["rider_cost_total"])
                - float(r["packaging_cost_total"])
                - float(r["night_store_cost_total"])
            )
            rider_rows.append(
                {
                    "scope": r["city"],
                    "rider_cost_multiplier": mult,
                    "rider_cost_change_pct": round(100.0 * (mult - 1.0), 1),
                    "rider_cost_per_order": (mult * float(r["rider_cost_total"])) / orders
                    if orders > 0
                    else np.nan,
                    "contribution_total": tot,
                    "contribution_per_order": tot / orders if orders > 0 else np.nan,
                }
            )
    rider_cost_sweep = pd.DataFrame(rider_rows)

    # 3. Refund treatments & unavoidable (fixed) store cost case
    refund_rows = []
    for _, r in base.iterrows():
        orders = float(r["orders"])
        cbs = float(r["contrib_before_store_total"])
        sc_tot = float(r["night_store_cost_total"])
        ref_tot = float(r["refund_amount_total"])

        after_0 = cbs - sc_tot
        after_22 = after_0 - base_gm * ref_tot
        after_100 = after_0 - ref_tot

        before_0 = cbs
        before_22 = cbs - base_gm * ref_tot
        before_100 = cbs - ref_tot

        refund_rows.append(
            {
                "scope": r["city"],
                "orders": int(orders),
                "refund_amount_total": ref_tot,
                "refund_per_order": ref_tot / orders if orders > 0 else np.nan,
                # Avoidable store cost (primary basis)
                "after_store_0pct_per_order": after_0 / orders if orders > 0 else np.nan,
                "after_store_0pct_total": after_0,
                "after_store_22pct_per_order": after_22 / orders if orders > 0 else np.nan,
                "after_store_22pct_total": after_22,
                "after_store_100pct_per_order": after_100 / orders if orders > 0 else np.nan,
                "after_store_100pct_total": after_100,
                # Unavoidable / fixed store cost (before store cost)
                "before_store_0pct_per_order": before_0 / orders if orders > 0 else np.nan,
                "before_store_0pct_total": before_0,
                "before_store_22pct_per_order": before_22 / orders if orders > 0 else np.nan,
                "before_store_22pct_total": before_22,
                "before_store_100pct_per_order": before_100 / orders if orders > 0 else np.nan,
                "before_store_100pct_total": before_100,
            }
        )
    refund_sensitivity = pd.DataFrame(refund_rows)

    return {
        "breakeven": breakeven_df,
        "store_cost_sweep": store_cost_sweep,
        "gross_margin_sweep": gross_margin_sweep,
        "rider_cost_sweep": rider_cost_sweep,
        "refund_sensitivity": refund_sensitivity,
    }


def compute_universal_fee_estimate(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Estimate night contribution if the Rs 25 delivery fee applied to all users.

    Method (by city):
    - Take control-group night demand per assigned user (`control_night_orders / control_users`)
    - Scale to all assigned users in the city (`est_night_orders = all_users * control_orders_per_user`)
    - Multiply by control-group contribution before store cost per night order
    - Subtract unchanged city `store_nights` cost (16 stores x 56 nights x Rs 2,300)
    """
    cp = _get_cost_params(con)
    store_cost_per_night = cp["night_store_cost_per_store_per_night_inr"]

    df = con.execute(
        """
        WITH assigned AS (
            SELECT
                c.city,
                COUNT(*) AS all_assigned_users,
                SUM(CASE WHEN e.experiment_group = 'control' THEN 1 ELSE 0 END) AS control_assigned_users
            FROM raw_experiment_assignment e
            JOIN raw_customers c ON e.customer_id = c.customer_id
            GROUP BY c.city
        ),
        ctrl_orders AS (
            SELECT
                city,
                COUNT(*) AS control_night_orders,
                AVG(delivery_fee) AS control_avg_delivery_fee,
                AVG(gmv) AS control_aov,
                AVG(net_revenue - rider_cost - packaging_cost) AS control_contrib_before_store_per_order
            FROM orders_fact
            WHERE since_launch AND is_night AND experiment_group = 'control'
            GROUP BY city
        ),
        actual_orders AS (
            SELECT
                city,
                COUNT(*) AS actual_night_orders,
                SUM(net_revenue - rider_cost - packaging_cost) AS actual_contrib_before_store_total
            FROM orders_fact
            WHERE since_launch AND is_night
            GROUP BY city
        ),
        sn AS (
            SELECT
                city,
                COUNT(*) AS store_nights,
                SUM(night_store_cost_total) AS night_store_cost_total
            FROM store_nights
            GROUP BY city
        )
        SELECT
            a.city,
            a.all_assigned_users,
            a.control_assigned_users,
            sn.store_nights,
            sn.night_store_cost_total,
            act.actual_night_orders,
            act.actual_contrib_before_store_total - sn.night_store_cost_total AS actual_contribution_total,
            co.control_night_orders,
            co.control_avg_delivery_fee,
            co.control_aov,
            co.control_contrib_before_store_per_order
        FROM assigned a
        JOIN sn ON a.city = sn.city
        JOIN actual_orders act ON a.city = act.city
        JOIN ctrl_orders co ON a.city = co.city
        ORDER BY a.city
        """
    ).fetchdf()

    df["control_orders_per_user"] = (
        df["control_night_orders"] / df["control_assigned_users"]
    )
    df["est_night_orders"] = df["all_assigned_users"] * df["control_orders_per_user"]
    df["est_orders_per_store_night"] = df["est_night_orders"] / df["store_nights"]
    df["est_contrib_before_store_total"] = (
        df["est_night_orders"] * df["control_contrib_before_store_per_order"]
    )
    df["est_store_cost_per_order"] = (
        df["night_store_cost_total"] / df["est_night_orders"]
    )
    df["est_contribution_total"] = (
        df["est_contrib_before_store_total"] - df["night_store_cost_total"]
    )
    df["est_contribution_per_order"] = (
        df["est_contribution_total"] / df["est_night_orders"]
    )
    df["actual_contribution_per_order"] = (
        df["actual_contribution_total"] / df["actual_night_orders"]
    )
    df["breakeven_orders_per_store_night_at_25"] = np.where(
        df["control_contrib_before_store_per_order"] > 0,
        store_cost_per_night / df["control_contrib_before_store_per_order"],
        np.nan,
    )

    df = df.sort_values("est_contribution_per_order", ascending=False).reset_index(
        drop=True
    )

    # All-cities total row (sum of city estimates)
    tot_all_users = int(df["all_assigned_users"].sum())
    tot_ctrl_users = int(df["control_assigned_users"].sum())
    tot_sn = int(df["store_nights"].sum())
    tot_sc = float(df["night_store_cost_total"].sum())
    tot_act_orders = int(df["actual_night_orders"].sum())
    tot_act_contrib = float(df["actual_contribution_total"].sum())
    tot_ctrl_orders = int(df["control_night_orders"].sum())
    tot_est_orders = float(df["est_night_orders"].sum())
    tot_est_cbs = float(df["est_contrib_before_store_total"].sum())
    tot_est_contrib = tot_est_cbs - tot_sc
    weighted_ctrl_cbs_per_order = tot_est_cbs / tot_est_orders if tot_est_orders > 0 else np.nan
    weighted_ctrl_fee = (
        (df["control_avg_delivery_fee"] * df["control_night_orders"]).sum()
        / tot_ctrl_orders
        if tot_ctrl_orders > 0
        else np.nan
    )
    weighted_ctrl_aov = (
        (df["control_aov"] * df["control_night_orders"]).sum() / tot_ctrl_orders
        if tot_ctrl_orders > 0
        else np.nan
    )

    total_row = pd.DataFrame(
        [
            {
                "city": "All Cities",
                "all_assigned_users": tot_all_users,
                "control_assigned_users": tot_ctrl_users,
                "store_nights": tot_sn,
                "night_store_cost_total": tot_sc,
                "actual_night_orders": tot_act_orders,
                "actual_contribution_total": tot_act_contrib,
                "control_night_orders": tot_ctrl_orders,
                "control_avg_delivery_fee": weighted_ctrl_fee,
                "control_aov": weighted_ctrl_aov,
                "control_contrib_before_store_per_order": weighted_ctrl_cbs_per_order,
                "control_orders_per_user": tot_ctrl_orders / tot_ctrl_users,
                "est_night_orders": tot_est_orders,
                "est_orders_per_store_night": tot_est_orders / tot_sn,
                "est_contrib_before_store_total": tot_est_cbs,
                "est_store_cost_per_order": tot_sc / tot_est_orders,
                "est_contribution_total": tot_est_contrib,
                "est_contribution_per_order": tot_est_contrib / tot_est_orders,
                "actual_contribution_per_order": tot_act_contrib / tot_act_orders,
                "breakeven_orders_per_store_night_at_25": (
                    store_cost_per_night / weighted_ctrl_cbs_per_order
                    if weighted_ctrl_cbs_per_order > 0
                    else np.nan
                ),
            }
        ]
    )
    return pd.concat([df, total_row], ignore_index=True)


def compute_cancellation_rates(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Compute post-launch Night vs Day cancellation rates overall and by city.

    Cancellation rate = cancelled_orders / (delivered_orders + cancelled_orders).
    """
    city_df = con.execute(
        """
        WITH deliv AS (
            SELECT
                city,
                CASE WHEN is_night THEN 'Night' ELSE 'Day' END AS period,
                COUNT(*) AS delivered_orders
            FROM orders_fact
            WHERE since_launch
            GROUP BY 1, 2
        ),
        canc AS (
            SELECT
                city,
                CASE WHEN is_night THEN 'Night' ELSE 'Day' END AS period,
                COUNT(*) AS cancelled_orders
            FROM cancelled_orders
            WHERE since_launch
            GROUP BY 1, 2
        )
        SELECT
            COALESCE(d.city, c.city) AS scope,
            COALESCE(d.period, c.period) AS period,
            COALESCE(d.delivered_orders, 0) AS delivered_orders,
            COALESCE(c.cancelled_orders, 0) AS cancelled_orders
        FROM deliv d
        FULL OUTER JOIN canc c
          ON d.city = c.city AND d.period = c.period
        ORDER BY scope, period DESC
        """
    ).fetchdf()

    overall_df = (
        city_df.groupby("period", as_index=False)[
            ["delivered_orders", "cancelled_orders"]
        ]
        .sum()
        .assign(scope="All Cities")
        .sort_values("period", ascending=False)
    )

    out = pd.concat([overall_df, city_df], ignore_index=True)
    out = out[["scope", "period", "delivered_orders", "cancelled_orders"]]
    out["total_placed_orders"] = out["delivered_orders"] + out["cancelled_orders"]
    out["cancellation_rate_pct"] = (
        100.0 * out["cancelled_orders"] / out["total_placed_orders"]
    )
    return out


def compute_all_unit_economics(con: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    """Run all Phase 2 unit-economics and robustness computations."""
    waterfalls = compute_waterfall(con)
    night_by_hour = compute_night_by_hour(con)
    store_df, city_breakeven_df = compute_store_night_economics(con)
    weekly_night = compute_weekly_night_trend(con)
    robustness = compute_robustness(con)
    universal_fee = compute_universal_fee_estimate(con)
    cancellations = compute_cancellation_rates(con)

    fee_mix_row = con.execute(
        """
        SELECT
            100.0 * SUM(CASE WHEN delivery_fee = 0 THEN 1 ELSE 0 END) / COUNT(*) AS free_order_share_pct,
            100.0 * SUM(CASE WHEN delivery_fee > 0 THEN 1 ELSE 0 END) / COUNT(*) AS paid_order_share_pct,
            AVG(delivery_fee) AS avg_delivery_fee
        FROM orders_fact
        WHERE since_launch AND is_night
        """
    ).fetchone()
    night_fee_mix = {
        "free_order_share_pct": float(fee_mix_row[0]),
        "paid_order_share_pct": float(fee_mix_row[1]),
        "avg_delivery_fee": float(fee_mix_row[2]),
    }

    return {
        "cost_params": _get_cost_params(con),
        "night_fee_mix": night_fee_mix,
        "waterfalls": waterfalls,
        "night_by_hour": night_by_hour,
        "store_night": store_df,
        "city_breakeven": city_breakeven_df,
        "weekly_night": weekly_night,
        "robustness": robustness,
        "universal_fee": universal_fee,
        "cancellations": cancellations,
    }


def _fmt_rs(val: float) -> str:
    """Format a rupee value to 2 decimal places with thousands separators."""
    if pd.isna(val):
        return "N/A"
    return f"Rs {val:,.2f}"


def _fmt_rs_signed(val: float) -> str:
    """Format a signed rupee value (e.g. +Rs 12.34 / -Rs 21.52)."""
    if pd.isna(val):
        return "N/A"
    sign = "+" if val > 0 else ("-" if val < 0 else "")
    return f"{sign}Rs {abs(val):,.2f}"


def write_unit_economics_report(
    ue: dict[str, Any],
    output_path: Path,
) -> None:
    """Generate reports/unit_economics.md entirely from computed Phase 2 metrics."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    cp = ue["cost_params"]
    wf = ue["waterfalls"]
    nvd = wf["night_vs_day"].set_index("period")
    night_row = nvd.loc["Night"]
    day_row = nvd.loc["Day"]

    city_be = ue["city_breakeven"].set_index("city")
    all_city_be = city_be.loc["All Cities"]

    store_df = ue["store_night"]
    n_stores = len(store_df)
    n_pos_stores = int((store_df["contribution_per_order"] > 0).sum())

    rb = ue["robustness"]
    be_all = rb["breakeven"].set_index("scope").loc["All Cities"]
    ref_all = rb["refund_sensitivity"].set_index("scope").loc["All Cities"]

    nbh = ue["night_by_hour"]
    fee_mix = ue["night_fee_mix"]
    covering_hours = [
        f"{int(r['ist_hour']):02d}:00–{int(r['ist_hour']) + 1:02d}:00"
        for _, r in nbh.iterrows()
        if bool(r["covers_equal_hour_share"])
    ]
    non_covering_hours = [
        f"{int(r['ist_hour']):02d}:00–{int(r['ist_hour']) + 1:02d}:00"
        for _, r in nbh.iterrows()
        if not bool(r["covers_equal_hour_share"])
    ]

    uf_all = ue["universal_fee"].set_index("city").loc["All Cities"]
    canc_all = ue["cancellations"]
    canc_night_rate = float(
        canc_all.loc[
            (canc_all["scope"] == "All Cities") & (canc_all["period"] == "Night"),
            "cancellation_rate_pct",
        ].iloc[0]
    )
    canc_day_rate = float(
        canc_all.loc[
            (canc_all["scope"] == "All Cities") & (canc_all["period"] == "Day"),
            "cancellation_rate_pct",
        ].iloc[0]
    )

    store_cost_rate = cp["night_store_cost_per_store_per_night_inr"]
    equal_hour_rate = store_cost_rate / 4.0

    # Opening paragraph: answer + drivers + avoidable-store-cost assumption & flip
    opening = (
        f"**No — night orders are currently margin-negative at "
        f"{_fmt_rs_signed(float(night_row['contribution_per_order']))} per order "
        f"({_fmt_rs_signed(float(night_row['contribution_total']))} total across "
        f"{int(night_row['orders']):,} post-launch night orders), compared with "
        f"{_fmt_rs_signed(float(day_row['contribution_per_order']))} per order on day orders.** "
        f"Before night store fixed costs, each night order actually earns "
        f"{_fmt_rs_signed(float(night_row['contrib_before_store_per_order']))} "
        f"({_fmt_rs(float(night_row['net_revenue_per_order']))} net revenue from an AOV of "
        f"{_fmt_rs(float(night_row['gmv_per_order']))} and average delivery fee of "
        f"{_fmt_rs(float(night_row['delivery_fee_per_order']))}, minus "
        f"{_fmt_rs(float(night_row['rider_cost_per_order']))} rider cost and "
        f"{_fmt_rs(float(night_row['packaging_cost_per_order']))} packaging), "
        f"which is overwhelmed by {_fmt_rs(float(night_row['night_store_cost_per_order']))} per order "
        f"in night store operating cost ({_fmt_rs(float(night_row['night_store_cost_total']))} across "
        f"{int(all_city_be['store_nights']):,} store-nights at {_fmt_rs(store_cost_rate)}/store-night, "
        f"averaging {float(all_city_be['orders_per_store_night']):.2f} orders/store-night against a "
        f"break-even of {float(all_city_be['breakeven_orders_per_store_night']):.2f}). "
        f"This conclusion rests on the assumption that the {_fmt_rs(store_cost_rate)}/store-night cost "
        f"is **avoidable** (saved if night operations close); if that cost is a **fixed, unavoidable "
        f"commitment**, night orders are **margin-positive** at "
        f"{_fmt_rs_signed(float(ref_all['before_store_0pct_per_order']))}/order "
        f"({_fmt_rs_signed(float(ref_all['before_store_0pct_total']))} total) — and remain positive "
        f"even after deducting 22% ({_fmt_rs_signed(float(ref_all['before_store_22pct_per_order']))}/order) "
        f"or 100% ({_fmt_rs_signed(float(ref_all['before_store_100pct_per_order']))}/order) of refunded GMV."
    )

    lines = [
        "# Unit Economics Report (M2)",
        "",
        "Generated automatically by `scripts/run_pipeline.py` from `orders_fact`, `store_nights`, "
        "`cancelled_orders`, and `raw_experiment_assignment` (post-launch window: weeks 9–16, "
        "`2026-09-28` to `2026-11-22`).",
        "",
        "## Executive Answer",
        "",
        opening,
        "",
        "---",
        "",
        "## 1. Per-Order & Total-Rs Waterfall (Post-Launch, Weeks 9–16)",
        "",
        "Night store cost is sourced from `store_nights` (Rs 2,300 × 896 store-nights = Rs 2,060,800) "
        "so any empty store-nights always count in totals. Primary contribution excludes refunds.",
        "",
        "### 1a. Night vs Day",
        "",
        "| Period | Orders | GMV / Order | Discount / Order | Delivery Fee / Order | Net Rev / Order | Rider / Order | Pkg / Order | Store Cost / Order | Contrib / Order | Total GMV (Rs) | Total Net Rev (Rs) | Total Store Cost (Rs) | Total Contribution (Rs) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in wf["night_vs_day"].iterrows():
        lines.append(
            f"| {r['period']} | {int(r['orders']):,} | "
            f"{float(r['gmv_per_order']):,.2f} | {float(r['discount_per_order']):,.2f} | "
            f"{float(r['delivery_fee_per_order']):,.2f} | {float(r['net_revenue_per_order']):,.2f} | "
            f"{float(r['rider_cost_per_order']):,.2f} | {float(r['packaging_cost_per_order']):,.2f} | "
            f"{float(r['night_store_cost_per_order']):,.2f} | **{float(r['contribution_per_order']):+,.2f}** | "
            f"{float(r['gmv_total']):,.2f} | {float(r['net_revenue_total']):,.2f} | "
            f"{float(r['night_store_cost_total']):,.2f} | **{float(r['contribution_total']):+,.2f}** |"
        )

    lines.extend(
        [
            "",
            "### 1b. By Hour Band (Post-Launch)",
            "",
            "| Hour Band | Orders | GMV / Order | Discount / Order | Delivery Fee / Order | Net Rev / Order | Rider / Order | Pkg / Order | Store Cost / Order | Contrib / Order | Total Net Rev (Rs) | Total Contribution (Rs) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for _, r in wf["by_hour_band"].iterrows():
        lines.append(
            f"| {r['hour_band']} | {int(r['orders']):,} | "
            f"{float(r['gmv_per_order']):,.2f} | {float(r['discount_per_order']):,.2f} | "
            f"{float(r['delivery_fee_per_order']):,.2f} | {float(r['net_revenue_per_order']):,.2f} | "
            f"{float(r['rider_cost_per_order']):,.2f} | {float(r['packaging_cost_per_order']):,.2f} | "
            f"{float(r['night_store_cost_per_order']):,.2f} | **{float(r['contribution_per_order']):+,.2f}** | "
            f"{float(r['net_revenue_total']):,.2f} | **{float(r['contribution_total']):+,.2f}** |"
        )

    lines.extend(
        [
            "",
            "### 1c. By City (Night vs Day, Post-Launch)",
            "",
            "| City | Period | Orders | GMV / Order | Discount / Order | Net Rev / Order | Rider / Order | Pkg / Order | Store Cost / Order | Contrib / Order | Total Store Cost (Rs) | Total Contribution (Rs) |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for _, r in wf["by_city_period"].iterrows():
        lines.append(
            f"| {r['city']} | {r['period']} | {int(r['orders']):,} | "
            f"{float(r['gmv_per_order']):,.2f} | {float(r['discount_per_order']):,.2f} | "
            f"{float(r['net_revenue_per_order']):,.2f} | {float(r['rider_cost_per_order']):,.2f} | "
            f"{float(r['packaging_cost_per_order']):,.2f} | {float(r['night_store_cost_per_order']):,.2f} | "
            f"**{float(r['contribution_per_order']):+,.2f}** | "
            f"{float(r['night_store_cost_total']):,.2f} | **{float(r['contribution_total']):+,.2f}** |"
        )

    lines.extend(
        [
            "",
            "### 1d. City × Hour Band Summary (Post-Launch)",
            "",
            "| City | Hour Band | Orders | GMV / Order | Net Rev / Order | Rider / Order | Store Cost / Order | Contrib / Order | Total Contribution (Rs) |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for _, r in wf["by_city_hour_band"].iterrows():
        lines.append(
            f"| {r['city']} | {r['hour_band']} | {int(r['orders']):,} | "
            f"{float(r['gmv_per_order']):,.2f} | {float(r['net_revenue_per_order']):,.2f} | "
            f"{float(r['rider_cost_per_order']):,.2f} | {float(r['night_store_cost_per_order']):,.2f} | "
            f"{float(r['contribution_per_order']):+,.2f} | {float(r['contribution_total']):+,.2f} |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 2. Night Economics by IST Hour (00:00–03:59)",
            "",
            "In `orders_fact`, each night order carries its store-night's equal per-order share of "
            "Rs 2,300 (`2300 / store_night_orders`). Because the store-night fee is incurred once for "
            "the entire 00:00–04:00 window, summing allocated store cost across hours 0–3 reconciles "
            f"100% to {_fmt_rs(float(night_row['night_store_cost_total']))}. "
            f"Because per-order allocation spreads the store-night cost evenly across orders, every hour "
            f"looks similar at roughly {_fmt_rs_signed(float(nbh['contrib_after_store_per_order'].min()))} "
            f"to {_fmt_rs_signed(float(nbh['contrib_after_store_per_order'].max()))} per order "
            f"(overall {_fmt_rs_signed(float(night_row['contribution_per_order']))}); "
            "the equal-hour-share illustration below gives the clearer view of how thinly the later hours perform.",
            "",
            "| IST Hour | Orders | Orders / Store-Night | GMV / Order | Rider / Order | Contrib Before Store / Order | Allocated Store Cost / Order | Contrib After Store / Order | Total Contrib Before Store (Rs) | Total Contrib After Store (Rs) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for _, r in nbh.iterrows():
        h = int(r["ist_hour"])
        lines.append(
            f"| {h:02d}:00–{h + 1:02d}:00 | {int(r['orders']):,} | "
            f"{float(r['orders_per_store_night']):.2f} | {float(r['gmv_per_order']):,.2f} | "
            f"{float(r['rider_cost_per_order']):,.2f} | "
            f"{float(r['contrib_before_store_per_order']):+,.2f} | "
            f"{float(r['allocated_store_cost_per_order']):,.2f} | "
            f"**{float(r['contrib_after_store_per_order']):+,.2f}** | "
            f"{float(r['contrib_before_store_total']):+,.2f} | "
            f"**{float(r['contrib_after_store_total']):+,.2f}** |"
        )

    lines.extend(
        [
            "",
            "### Labelled Illustration: If Store Cost Scaled Linearly With Open Hours (Not Confirmed by Cost Sheet)",
            "",
            f"> **Illustrative only:** `cost_sheet.json` specifies a flat {_fmt_rs(store_cost_rate)} "
            f"per night-enabled store per night and **does not confirm** that night store cost scales "
            f"proportionally with open hours (e.g., closing at 02:00 may not save 50% of shift/security/lease costs). "
            f"If it *did* scale equally across the 4 hours ({_fmt_rs(equal_hour_rate)} per store-hour per night, "
            f"or {_fmt_rs(float(nbh['equal_hour_store_cost_total'].iloc[0]))} per hour across 896 store-nights), "
            f"hours **{', '.join(covering_hours) if covering_hours else 'None'}** would cover their share, "
            f"while hours **{', '.join(non_covering_hours) if non_covering_hours else 'None'}** would not.",
            "",
            "| IST Hour | Orders | Contrib Before Store (Rs) | Equal 1/4 Store Cost Share (Rs) | Net Surplus / Deficit (Rs) | Surplus / Order (Rs) | Covers 1/4 Share? |",
            "|---|---:|---:|---:|---:|---:|---|",
        ]
    )
    for _, r in nbh.iterrows():
        h = int(r["ist_hour"])
        covers = "Yes" if bool(r["covers_equal_hour_share"]) else "No"
        lines.append(
            f"| {h:02d}:00–{h + 1:02d}:00 | {int(r['orders']):,} | "
            f"{float(r['contrib_before_store_total']):+,.2f} | "
            f"{float(r['equal_hour_store_cost_total']):,.2f} | "
            f"**{float(r['equal_hour_contrib_after_store_total']):+,.2f}** | "
            f"{float(r['equal_hour_contrib_after_store_per_order']):+,.2f} | **{covers}** |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 3. Store-Level Night Results & Break-Even Orders per Store-Night",
            "",
            f"Although assigned users are split 50/50 between treatment and control, post-launch night orders are "
            f"**{fee_mix['free_order_share_pct']:.2f}%** free (Rs 0) and **{fee_mix['paid_order_share_pct']:.2f}%** "
            f"paid (Rs 25), giving an average delivery fee of **{_fmt_rs(fee_mix['avg_delivery_fee'])}** per night order. "
            f"At those fees actually charged, **{n_pos_stores} of {n_stores}** night-enabled stores "
            f"{'is' if n_pos_stores == 1 else 'are'} margin-positive. "
            f"Break-even orders per store-night equals `Rs 2,300 / contribution_before_store_per_order`, which is "
            f"**{float(all_city_be['breakeven_orders_per_store_night']):.2f}** here versus "
            f"**{float(uf_all['breakeven_orders_per_store_night_at_25']):.2f}** in Section 6 because mixed fees yield "
            f"{_fmt_rs_signed(float(all_city_be['contrib_before_store_per_order']))}/order before store cost compared with "
            f"{_fmt_rs_signed(float(uf_all['control_contrib_before_store_per_order']))}/order when everyone pays the Rs 25 fee.",
            "",
            "### 3a. City & Overall Break-Even Summary",
            "",
            "| City | Night Stores | Store-Nights | Night Orders | Orders / Store-Night | Break-Even Orders / Store-Night | Gap (Actual − BE) | Contrib Before Store / Order | Store Cost / Order | Contrib After Store / Order | Total Night Contribution (Rs) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for _, r in ue["city_breakeven"].iterrows():
        bold = "**" if r["city"] == "All Cities" else ""
        lines.append(
            f"| {bold}{r['city']}{bold} | {int(r['stores'])} | {int(r['store_nights']):,} | "
            f"{int(r['night_orders']):,} | {float(r['orders_per_store_night']):.2f} | "
            f"{float(r['breakeven_orders_per_store_night']):.2f} | "
            f"{float(r['gap_to_breakeven_orders_per_store_night']):+.2f} | "
            f"{float(r['contrib_before_store_per_order']):+,.2f} | "
            f"{float(r['night_store_cost_per_order']):,.2f} | "
            f"{bold}{float(r['contribution_per_order']):+,.2f}{bold} | "
            f"{bold}{float(r['contribution_total']):+,.2f}{bold} |"
        )

    lines.extend(
        [
            "",
            "### 3b. All 16 Night-Enabled Stores (Ranked by Contribution per Night Order)",
            "",
            "| Store ID | City | Store-Nights | Night Orders | Orders / Store-Night | Break-Even Orders / Store-Night | Gap (Actual − BE) | Contrib Before Store / Order | Store Cost / Order | Contrib After Store / Order | Total Night Contribution (Rs) |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for _, r in store_df.iterrows():
        lines.append(
            f"| `{r['store_id']}` | {r['city']} | {int(r['store_nights'])} | "
            f"{int(r['night_orders']):,} | {float(r['orders_per_store_night']):.2f} | "
            f"{float(r['breakeven_orders_per_store_night']):.2f} | "
            f"{float(r['gap_to_breakeven_orders_per_store_night']):+.2f} | "
            f"{float(r['contrib_before_store_per_order']):+,.2f} | "
            f"{float(r['night_store_cost_per_order']):,.2f} | "
            f"**{float(r['contribution_per_order']):+,.2f}** | "
            f"{float(r['contribution_total']):+,.2f} |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 4. Weekly Night Orders & Contribution per Order (Weeks 9–16)",
            "",
            "| Week | Dates (IST) | Store-Nights | Night Orders | Orders / Store-Night | AOV (Rs) | Contrib Before Store / Order | Store Cost / Order | Contrib After Store / Order | Total Night Contribution (Rs) |",
            "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for _, r in ue["weekly_night"].iterrows():
        lines.append(
            f"| Week {int(r['week'])} | {r['week_start']} to {r['week_end']} | "
            f"{int(r['store_nights'])} | {int(r['night_orders']):,} | "
            f"{float(r['orders_per_store_night']):.2f} | {float(r['aov']):,.2f} | "
            f"{float(r['contrib_before_store_per_order']):+,.2f} | "
            f"{float(r['night_store_cost_per_order']):,.2f} | "
            f"**{float(r['contribution_per_order']):+,.2f}** | "
            f"{float(r['contribution_total']):+,.2f} |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 5. Robustness: Break-Even Levers, Refunds & Unavoidable Store Cost",
            "",
            "Full sensitivity curves and static charts are saved in `notebooks/robustness.ipynb`.",
            "",
            "### 5a. Single-Parameter Values That Make Night Contribution = Rs 0 (Primary 0%-Refund Basis)",
            "",
            f"Overall baseline: store cost = {_fmt_rs(store_cost_rate)}/store-night, "
            f"gross margin = {100.0 * cp['gross_margin_on_goods']:.1f}%, "
            f"actual average night rider cost = {_fmt_rs(float(be_all['actual_rider_cost_per_order']))}/order.",
            "",
            "| Scope | Base Contrib / Order | Break-Even Store Cost / Night (% Chg) | Break-Even Gross Margin (% / pp Chg) | Break-Even Rider Cost / Order (% Chg) |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for _, r in rb["breakeven"].iterrows():
        bold = "**" if r["scope"] == "All Cities" else ""
        lines.append(
            f"| {bold}{r['scope']}{bold} | "
            f"{bold}{float(r['base_contribution_per_order']):+,.2f}{bold} | "
            f"Rs {float(r['breakeven_store_cost_per_night']):,.2f} ({float(r['store_cost_pct_change']):+.1f}%) | "
            f"{float(r['breakeven_gross_margin_pct']):.2f}% ({float(r['gross_margin_pp_change']):+.2f} pp) | "
            f"Rs {float(r['breakeven_rider_cost_per_order']):,.2f} ({float(r['rider_cost_pct_change']):+.1f}%) |"
        )

    lines.extend(
        [
            "",
            "### 5b. Refund Treatments & Avoidable vs Unavoidable (Fixed) Store Cost",
            "",
            "| Scope | Refund / Order | After Store (0% Ref) | After Store (22% Ref) | After Store (100% Ref) | Before Store / Fixed (0% Ref) | Before Store / Fixed (22% Ref) | Before Store / Fixed (100% Ref) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for _, r in rb["refund_sensitivity"].iterrows():
        bold = "**" if r["scope"] == "All Cities" else ""
        lines.append(
            f"| {bold}{r['scope']}{bold} | Rs {float(r['refund_per_order']):,.2f} | "
            f"{bold}{float(r['after_store_0pct_per_order']):+,.2f}{bold} | "
            f"{float(r['after_store_22pct_per_order']):+,.2f} | "
            f"{float(r['after_store_100pct_per_order']):+,.2f} | "
            f"{bold}{float(r['before_store_0pct_per_order']):+,.2f}{bold} | "
            f"{float(r['before_store_22pct_per_order']):+,.2f} | "
            f"{float(r['before_store_100pct_per_order']):+,.2f} |"
        )

    lines.extend(
        [
            "",
            "**Total Rs across all 29,343 night orders (All Cities):**",
            f"- Avoidable store cost (after store): "
            f"0% refunds = **{_fmt_rs_signed(float(ref_all['after_store_0pct_total']))}**, "
            f"22% refunds = **{_fmt_rs_signed(float(ref_all['after_store_22pct_total']))}**, "
            f"100% refunds = **{_fmt_rs_signed(float(ref_all['after_store_100pct_total']))}**.",
            f"- Unavoidable / fixed store cost (before store): "
            f"0% refunds = **{_fmt_rs_signed(float(ref_all['before_store_0pct_total']))}**, "
            f"22% refunds = **{_fmt_rs_signed(float(ref_all['before_store_22pct_total']))}**, "
            f"100% refunds = **{_fmt_rs_signed(float(ref_all['before_store_100pct_total']))}**.",
            "",
            "---",
            "",
            "## 6. Counterfactual Estimate: If the Rs 25 Night Fee Applied to Everyone",
            "",
            f"> **Labelled Estimate (Not Observed):** During the 8-week experiment, half of assigned users paid Rs 0 "
            f"and half (control) paid Rs 25. Below we estimate night economics if **all {int(uf_all['all_assigned_users']):,} "
            f"assigned users** faced the Rs 25 fee, by applying each city's control-group night orders per user and "
            f"control-group pre-store margin per order to all assigned users in that city, against the unchanged "
            f"store-night cost ({_fmt_rs(float(uf_all['night_store_cost_total']))}). "
            f"Overall estimated contribution improves from **{_fmt_rs_signed(float(uf_all['actual_contribution_per_order']))}/order** "
            f"({_fmt_rs_signed(float(uf_all['actual_contribution_total']))}) to "
            f"**{_fmt_rs_signed(float(uf_all['est_contribution_per_order']))}/order** "
            f"({_fmt_rs_signed(float(uf_all['est_contribution_total']))}).",
            "",
            "| City | Assigned Users | Control Orders / User | Control Avg Fee | Control Pre-Store Margin / Order | Est. Night Orders | Est. Orders / Store-Night | Break-Even Orders / SN (at Rs 25) | Est. Contrib / Order | Est. Total Contrib (Rs) | Actual Contrib / Order |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for _, r in ue["universal_fee"].iterrows():
        bold = "**" if r["city"] == "All Cities" else ""
        lines.append(
            f"| {bold}{r['city']}{bold} | {int(r['all_assigned_users']):,} | "
            f"{float(r['control_orders_per_user']):.4f} | Rs {float(r['control_avg_delivery_fee']):,.2f} | "
            f"{float(r['control_contrib_before_store_per_order']):+,.2f} | "
            f"{float(r['est_night_orders']):,.1f} | {float(r['est_orders_per_store_night']):.2f} | "
            f"{float(r['breakeven_orders_per_store_night_at_25']):.2f} | "
            f"{bold}{float(r['est_contribution_per_order']):+,.2f}{bold} | "
            f"{bold}{float(r['est_contribution_total']):+,.2f}{bold} | "
            f"{float(r['actual_contribution_per_order']):+,.2f} |"
        )

    lines.extend(
        [
            "",
            "**Assumptions behind the Rs 25 universal-fee estimate:**",
            "1. **No interference / SUTVA:** Removing free delivery from the treatment half does not change control-group demand (no shared-rider congestion relief or word-of-mouth spillover).",
            "2. **Stable basket & cost mix:** Under a universal Rs 25 fee, average order value, discounts, hourly rider cost mix, and packaging cost match the observed control group in each city.",
            "3. **Unchanged store footprint:** All 16 night-enabled stores remain open for all 56 nights (896 store-nights × Rs 2,300 = Rs 2,060,800).",
            "4. **Same 8-week demand horizon:** Post-launch demand per user reflects the observed 8-week period and ignores any longer-run habit decay or churn after fee reintroduction.",
            "5. **Primary margin basis:** Refunds and cancellations are excluded (Rs 0 cost), matching the primary waterfall.",
            "",
            "---",
            "",
            "## 7. Limitation: Night vs Day Cancellation Rates (Assumed Rs 0 Cost)",
            "",
            f"Post-launch cancellation rate (`cancelled / (delivered + cancelled)`) is higher at night "
            f"(**{canc_night_rate:.2f}%**) than during the day (**{canc_day_rate:.2f}%**). Because the "
            f"supplied unit-economics formula assigns **Rs 0 cost** to cancelled orders, any unmeasured "
            f"dispatch, rider-wait, or customer-support cost on cancellations would disproportionately "
            f"penalize night orders — meaning the primary figures above may slightly **flatter** night margin.",
            "",
            "| Scope | Period | Delivered Orders | Cancelled Orders | Total Placed | Cancellation Rate (%) |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for _, r in canc_all.iterrows():
        bold = "**" if r["scope"] == "All Cities" else ""
        lines.append(
            f"| {bold}{r['scope']}{bold} | {r['period']} | "
            f"{int(r['delivered_orders']):,} | {int(r['cancelled_orders']):,} | "
            f"{int(r['total_placed_orders']):,} | {bold}{float(r['cancellation_rate_pct']):.2f}%{bold} |"
        )
    lines.append("")

    output_path.write_text("\n".join(lines), encoding="utf-8")

