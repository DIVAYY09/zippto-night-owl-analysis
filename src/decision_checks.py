"""Pre-Phase 6 decision checks: universal Rs 25 fee estimates, CIs, sensitivities, and policy comparison.

All calculations run on the cleaned DuckDB connection created by
`src.pipeline.load_raw_tables` + `src.pipeline.run_cleaning`.

Core counterfactual ("Estimate: Rs 25 fee for everyone"):
- Within each city and time window, take all assigned `control` users
  (including zero-order users).
- Estimate total night orders if every assigned user in the city faced the
  Rs 25 night fee:
      est_orders = all_assigned_users * (control_night_orders / control_assigned_users)
- Apply control-arm contribution before store cost per night order under each
  refund treatment (0% primary, 22% of refunded GMV, 100% of refunded GMV).
- Subtract unchanged city night store cost from `store_nights`
  (Rs 2,300 x night-enabled stores x nights in the window, including any empty
  store-nights).
- Uncertainty: 95% percentile CIs from a user-level bootstrap (2,000 resamples
  of control users with replacement within each city, fixed seed 20260928).

No decision or recommendation wording is produced here.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from src.experiment import BOOTSTRAP_REPS, BOOTSTRAP_SEED, CITY_ORDER, compute_waiver_economics
from src.metrics import _get_cost_params

REFUND_RATES: list[tuple[str, str, float]] = [
    ("0pct", "0% (Primary)", 0.0),
    ("22pct", "22% of refunded GMV", 0.22),
    ("100pct", "100% of refunded GMV", 1.0),
]

WINDOWS: list[tuple[str, str, int, int]] = [
    ("w9_16", "Weeks 9-16 (8 wks, 56 nights)", 9, 16),
    ("w13_16", "Weeks 13-16 (4 wks, 28 nights)", 13, 16),
]

STORE_REDUCTION_TARGET_STORES = 2


def _pct_ci(arr: np.ndarray, alpha: float = 0.05) -> tuple[float, float]:
    """Return two-sided percentile CI (lo, hi), ignoring NaNs if any."""
    valid = arr[np.isfinite(arr)]
    if len(valid) == 0:
        return (float("nan"), float("nan"))
    lo, hi = np.quantile(valid, [alpha / 2.0, 1.0 - alpha / 2.0])
    return (float(lo), float(hi))


def _load_assigned_city_counts(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Return assigned user counts (all, control, free_delivery) per city."""
    return con.execute(
        """
        SELECT
            c.city,
            COUNT(*) AS all_assigned_users,
            SUM(CASE WHEN e.experiment_group = 'control' THEN 1 ELSE 0 END) AS control_assigned_users,
            SUM(CASE WHEN e.experiment_group = 'free_delivery' THEN 1 ELSE 0 END) AS free_assigned_users
        FROM raw_experiment_assignment e
        JOIN raw_customers c ON e.customer_id = c.customer_id
        GROUP BY c.city
        ORDER BY c.city
        """
    ).fetchdf()


def _load_store_nights_by_city_week(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Return store-night counts and total store cost per city and post-launch week."""
    return con.execute(
        """
        SELECT
            city,
            (DATEDIFF('day', DATE '2026-08-03', night_date) // 7) + 1 AS week,
            COUNT(DISTINCT store_id) AS night_stores,
            COUNT(*) AS store_nights,
            SUM(night_store_cost_total) AS night_store_cost_total
        FROM store_nights
        GROUP BY city, week
        ORDER BY city, week
        """
    ).fetchdf()


def _load_user_window_panel(
    con: duckdb.DuckDBPyConnection,
    start_week: int,
    end_week: int,
) -> pd.DataFrame:
    """Build a 42,000-user panel of night order components for weeks [start_week, end_week]."""
    return con.execute(
        """
        WITH win_night AS (
            SELECT
                customer_id,
                COUNT(*) AS night_orders,
                SUM(gmv - discount) AS goods_net_discount,
                SUM(delivery_fee) AS delivery_fee,
                SUM(rider_cost) AS rider_cost,
                SUM(packaging_cost) AS packaging_cost,
                SUM(refund_amount) AS refund_amount,
                SUM(net_revenue - rider_cost - packaging_cost) AS contrib_pre_0pct
            FROM orders_fact
            WHERE since_launch
              AND is_night
              AND week BETWEEN ? AND ?
            GROUP BY customer_id
        )
        SELECT
            e.customer_id,
            c.city,
            e.experiment_group,
            COALESCE(w.night_orders, 0) AS night_orders,
            COALESCE(w.goods_net_discount, 0.0) AS goods_net_discount,
            COALESCE(w.delivery_fee, 0.0) AS delivery_fee,
            COALESCE(w.rider_cost, 0.0) AS rider_cost,
            COALESCE(w.packaging_cost, 0.0) AS packaging_cost,
            COALESCE(w.refund_amount, 0.0) AS refund_amount,
            COALESCE(w.contrib_pre_0pct, 0.0) AS contrib_pre_0pct
        FROM raw_experiment_assignment e
        JOIN raw_customers c ON e.customer_id = c.customer_id
        LEFT JOIN win_night w ON e.customer_id = w.customer_id
        ORDER BY c.city, e.experiment_group, e.customer_id
        """,
        [start_week, end_week],
    ).fetchdf()


def _bootstrap_city_control(
    ctrl_df: pd.DataFrame,
    all_users: int,
    store_nights: int,
    store_cost_total: float,
    store_cost_per_night: float,
    gross_margin_rate: float,
    n_boot: int,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Compute point estimates and user-level bootstrap draws for one city and window.

    Resamples `n_ctrl` control users with replacement `n_boot` times (in chunks
    for low memory footprint) and returns both point estimates and raw draw arrays
    so multi-city aggregates (Bengaluru+Mumbai, All Cities) share the exact same draws.
    """
    n_ctrl = len(ctrl_df)
    scale = float(all_users) / float(n_ctrl)

    q = ctrl_df["night_orders"].to_numpy(dtype=float)
    g = ctrl_df["goods_net_discount"].to_numpy(dtype=float)
    f = ctrl_df["delivery_fee"].to_numpy(dtype=float)
    r = ctrl_df["rider_cost"].to_numpy(dtype=float)
    p = ctrl_df["packaging_cost"].to_numpy(dtype=float)
    ref = ctrl_df["refund_amount"].to_numpy(dtype=float)
    c0 = ctrl_df["contrib_pre_0pct"].to_numpy(dtype=float)

    # Point sums across control users
    q_sum = float(q.sum())
    g_sum = float(g.sum())
    f_sum = float(f.sum())
    r_sum = float(r.sum())
    p_sum = float(p.sum())
    ref_sum = float(ref.sum())
    c0_sum = float(c0.sum())

    est_q = scale * q_sum
    est_orders_per_sn = est_q / float(store_nights)
    m0 = c0_sum / q_sum

    # Point metrics across the three refund treatments
    point_by_refund: dict[str, dict[str, float]] = {}
    for key, _, rate in REFUND_RATES:
        c_pre_sum = c0_sum - rate * ref_sum
        m_pre = c_pre_sum / q_sum
        est_c_pre_total = scale * c_pre_sum
        est_c_post_total = est_c_pre_total - store_cost_total
        est_c_post_per_order = est_c_post_total / est_q
        point_by_refund[key] = {
            "pre_store_per_order": m_pre,
            "pre_store_total": est_c_pre_total,
            "post_store_per_order": est_c_post_per_order,
            "post_store_total": est_c_post_total,
        }

    # Primary (0% refund) break-even & 2-store retention point metrics
    be_gross_margin = (store_cost_total + scale * (r_sum + p_sum - f_sum)) / (scale * g_sum)
    be_orders_per_sn = store_cost_per_night / m0
    demand_fall_pct = 100.0 * (1.0 - be_orders_per_sn / est_orders_per_sn)
    retention_2stores_pct = 100.0 * (0.5 * store_cost_total) / (est_q * m0)

    # Bootstrap arrays
    boot_est_q = np.empty(n_boot, dtype=float)
    boot_m0 = np.empty(n_boot, dtype=float)
    boot_post_per_order: dict[str, np.ndarray] = {
        key: np.empty(n_boot, dtype=float) for key, _, _ in REFUND_RATES
    }
    boot_post_total: dict[str, np.ndarray] = {
        key: np.empty(n_boot, dtype=float) for key, _, _ in REFUND_RATES
    }
    boot_pre_per_order: dict[str, np.ndarray] = {
        key: np.empty(n_boot, dtype=float) for key, _, _ in REFUND_RATES
    }
    boot_pre_total: dict[str, np.ndarray] = {
        key: np.empty(n_boot, dtype=float) for key, _, _ in REFUND_RATES
    }
    boot_be_gm = np.empty(n_boot, dtype=float)
    boot_be_opsn = np.empty(n_boot, dtype=float)
    boot_est_opsn = np.empty(n_boot, dtype=float)
    boot_fall_pct = np.empty(n_boot, dtype=float)
    boot_ret_2s_pct = np.empty(n_boot, dtype=float)

    chunk = 200
    for start in range(0, n_boot, chunk):
        end = min(start + chunk, n_boot)
        b = end - start
        idx = rng.integers(0, n_ctrl, size=(b, n_ctrl))

        qb = q[idx].sum(axis=1)
        gb = g[idx].sum(axis=1)
        fb = f[idx].sum(axis=1)
        rb = r[idx].sum(axis=1)
        pb = p[idx].sum(axis=1)
        refb = ref[idx].sum(axis=1)
        c0b = c0[idx].sum(axis=1)

        est_qb = scale * qb
        m0b = c0b / qb
        est_opsnb = est_qb / float(store_nights)

        boot_est_q[start:end] = est_qb
        boot_m0[start:end] = m0b
        boot_est_opsn[start:end] = est_opsnb

        for key, _, rate in REFUND_RATES:
            c_pre_b = c0b - rate * refb
            est_pre_tot_b = scale * c_pre_b
            est_post_tot_b = est_pre_tot_b - store_cost_total
            boot_pre_per_order[key][start:end] = c_pre_b / qb
            boot_pre_total[key][start:end] = est_pre_tot_b
            boot_post_total[key][start:end] = est_post_tot_b
            boot_post_per_order[key][start:end] = est_post_tot_b / est_qb

        boot_be_gm[start:end] = (store_cost_total + scale * (rb + pb - fb)) / (scale * gb)
        be_opsnb = store_cost_per_night / m0b
        boot_be_opsn[start:end] = be_opsnb
        boot_fall_pct[start:end] = 100.0 * (1.0 - be_opsnb / est_opsnb)
        boot_ret_2s_pct[start:end] = 100.0 * (0.5 * store_cost_total) / (est_qb * m0b)

    return {
        "all_assigned_users": all_users,
        "control_assigned_users": n_ctrl,
        "control_night_orders": int(round(q_sum)),
        "store_nights": store_nights,
        "store_cost_total": store_cost_total,
        "est_night_orders": est_q,
        "est_night_orders_ci": _pct_ci(boot_est_q),
        "est_orders_per_sn": est_orders_per_sn,
        "est_orders_per_sn_ci": _pct_ci(boot_est_opsn),
        "point_by_refund": point_by_refund,
        "post_per_order_ci": {k: _pct_ci(v) for k, v in boot_post_per_order.items()},
        "post_total_ci": {k: _pct_ci(v) for k, v in boot_post_total.items()},
        "pre_per_order_ci": {k: _pct_ci(v) for k, v in boot_pre_per_order.items()},
        "pre_total_ci": {k: _pct_ci(v) for k, v in boot_pre_total.items()},
        "be_gross_margin_pct": 100.0 * be_gross_margin,
        "be_gross_margin_pct_ci": tuple(100.0 * x for x in _pct_ci(boot_be_gm)),
        "be_orders_per_sn": be_orders_per_sn,
        "be_orders_per_sn_ci": _pct_ci(boot_be_opsn),
        "demand_fall_pct": demand_fall_pct,
        "demand_fall_pct_ci": _pct_ci(boot_fall_pct),
        "retention_2stores_pct": retention_2stores_pct,
        "retention_2stores_pct_ci": _pct_ci(boot_ret_2s_pct),
        "gross_margin_rate": gross_margin_rate,
        # Raw draws retained for exact joint multi-city sums
        "boot_est_q": boot_est_q,
        "boot_post_total": boot_post_total,
        "boot_pre_total": boot_pre_total,
    }


def _compute_waiver_by_city(
    users_w9_16: pd.DataFrame,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    """Compute exploratory waiver net effect by city (scaled to free-arm users in each city).

    Store cost is excluded because the experiment does not change store count or nights.
    Uses a stratified user-level bootstrap (resampling free and control arms independently
    within each city) with a fixed seed.
    """
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    boot_city_totals: list[np.ndarray] = []

    for city in CITY_ORDER:
        sub = users_w9_16[users_w9_16["city"] == city]
        f_arr = sub.loc[sub["experiment_group"] == "free_delivery", "contrib_pre_0pct"].to_numpy(
            dtype=float
        )
        c_arr = sub.loc[sub["experiment_group"] == "control", "contrib_pre_0pct"].to_numpy(
            dtype=float
        )
        f_ord = sub.loc[sub["experiment_group"] == "free_delivery", "night_orders"].to_numpy(
            dtype=float
        )
        c_ord = sub.loc[sub["experiment_group"] == "control", "night_orders"].to_numpy(
            dtype=float
        )

        n_f = len(f_arr)
        n_c = len(c_arr)
        diff_per_user = float(f_arr.mean() - c_arr.mean())
        net_effect = diff_per_user * n_f
        inc_orders = float((f_ord.mean() - c_ord.mean()) * n_f)

        boot_net = np.empty(n_boot, dtype=float)
        chunk = 200
        for start in range(0, n_boot, chunk):
            end = min(start + chunk, n_boot)
            b = end - start
            idx_f = rng.integers(0, n_f, size=(b, n_f))
            idx_c = rng.integers(0, n_c, size=(b, n_c))
            boot_net[start:end] = (
                f_arr[idx_f].mean(axis=1) - c_arr[idx_c].mean(axis=1)
            ) * n_f

        ci_lo, ci_hi = _pct_ci(boot_net)
        boot_city_totals.append(boot_net)

        rows.append(
            {
                "city": city,
                "n_free_users": n_f,
                "n_control_users": n_c,
                "free_mean_contrib_pre": float(f_arr.mean()),
                "control_mean_contrib_pre": float(c_arr.mean()),
                "diff_per_user": diff_per_user,
                "incremental_orders_est": inc_orders,
                "net_effect_inr": net_effect,
                "ci_low_inr": ci_lo,
                "ci_high_inr": ci_hi,
            }
        )

    city_df = pd.DataFrame(rows)
    boot_sum = np.sum(boot_city_totals, axis=0)
    sum_lo, sum_hi = _pct_ci(boot_sum)

    # Also compute unstratified overall waiver figure for side-by-side reference
    users_for_exp = users_w9_16.copy()
    users_for_exp["is_free"] = (users_for_exp["experiment_group"] == "free_delivery").astype(int)
    users_for_exp["night_contrib_pre_store"] = users_for_exp["contrib_pre_0pct"]
    users_for_exp["w13_16_night_orders"] = 0
    users_for_exp["w13_16_night_contrib_pre_store"] = 0.0
    # Guard against division by zero in the unused late period row by computing directly
    f_all = users_w9_16.loc[
        users_w9_16["experiment_group"] == "free_delivery", "contrib_pre_0pct"
    ].to_numpy(dtype=float)
    c_all = users_w9_16.loc[
        users_w9_16["experiment_group"] == "control", "contrib_pre_0pct"
    ].to_numpy(dtype=float)
    overall_point = float((f_all.mean() - c_all.mean()) * len(f_all))

    return {
        "by_city": city_df,
        "city_sum_inr": float(city_df["net_effect_inr"].sum()),
        "city_sum_ci_low_inr": sum_lo,
        "city_sum_ci_high_inr": sum_hi,
        "overall_unstratified_inr": overall_point,
    }


def _compute_weekly_city_estimates(
    con: duckdb.DuckDBPyConnection,
    assigned_df: pd.DataFrame,
    sn_week_df: pd.DataFrame,
    store_cost_per_night: float,
) -> pd.DataFrame:
    """Compute weekly (Weeks 9-16) Rs 25 universal-fee estimates beside each week's own break-even."""
    ctrl_wk = con.execute(
        """
        SELECT
            city,
            week,
            COUNT(*) AS control_night_orders,
            SUM(net_revenue - rider_cost - packaging_cost) AS control_contrib_pre_0pct
        FROM orders_fact
        WHERE since_launch
          AND is_night
          AND experiment_group = 'control'
        GROUP BY city, week
        ORDER BY city, week
        """
    ).fetchdf()

    merged = (
        sn_week_df.merge(assigned_df, on="city", how="left")
        .merge(ctrl_wk, on=["city", "week"], how="left")
    )
    merged["control_night_orders"] = merged["control_night_orders"].fillna(0).astype(int)
    merged["control_contrib_pre_0pct"] = merged["control_contrib_pre_0pct"].fillna(0.0)

    scale = merged["all_assigned_users"] / merged["control_assigned_users"]
    merged["est_night_orders"] = scale * merged["control_night_orders"]
    merged["est_orders_per_sn"] = merged["est_night_orders"] / merged["store_nights"]
    merged["est_contrib_pre_total"] = scale * merged["control_contrib_pre_0pct"]
    merged["est_contrib_post_total"] = (
        merged["est_contrib_pre_total"] - merged["night_store_cost_total"]
    )
    merged["est_contrib_per_order"] = np.where(
        merged["est_night_orders"] > 0,
        merged["est_contrib_post_total"] / merged["est_night_orders"],
        np.nan,
    )
    merged["week_pre_store_per_order"] = np.where(
        merged["est_night_orders"] > 0,
        merged["est_contrib_pre_total"] / merged["est_night_orders"],
        np.nan,
    )
    merged["week_be_orders_per_sn"] = np.where(
        merged["week_pre_store_per_order"] > 0,
        store_cost_per_night / merged["week_pre_store_per_order"],
        np.nan,
    )
    merged["gap_vs_be_orders_per_sn"] = (
        merged["est_orders_per_sn"] - merged["week_be_orders_per_sn"]
    )

    city_rank = {c: i for i, c in enumerate(CITY_ORDER)}
    merged["_city_order"] = merged["city"].map(city_rank)
    merged = (
        merged.sort_values(["_city_order", "week"])
        .drop(columns=["_city_order"])
        .reset_index(drop=True)
    )
    return merged


def _compute_actual_status_quo(con: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    """Compute observed 8-week status-quo night totals under all three refund treatments."""
    row = con.execute(
        """
        WITH sn AS (
            SELECT SUM(night_store_cost_total) AS store_cost_total
            FROM store_nights
        ),
        ord AS (
            SELECT
                COUNT(*) AS night_orders,
                SUM(net_revenue - rider_cost - packaging_cost) AS pre_0pct,
                SUM(refund_amount) AS refund_total
            FROM orders_fact
            WHERE since_launch AND is_night
        )
        SELECT
            ord.night_orders,
            sn.store_cost_total,
            ord.pre_0pct,
            ord.refund_total
        FROM ord CROSS JOIN sn
        """
    ).fetchone()

    orders = int(row[0])
    sc = float(row[1])
    pre_0 = float(row[2])
    ref_tot = float(row[3])

    pre_totals: dict[str, float] = {}
    post_totals: dict[str, float] = {}
    for key, _, rate in REFUND_RATES:
        pre_val = pre_0 - rate * ref_tot
        pre_totals[key] = pre_val
        post_totals[key] = pre_val - sc

    return {
        "night_orders": orders,
        "store_cost_total": sc,
        "pre_total_by_refund": pre_totals,
        "post_total_by_refund": post_totals,
    }


def compute_decision_checks(
    con: duckdb.DuckDBPyConnection,
    n_boot: int = BOOTSTRAP_REPS,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Run all pre-Phase 6 decision-check calculations from a cleaned DuckDB connection."""
    cp = _get_cost_params(con)
    gm_rate = cp["gross_margin_on_goods"]
    store_cost_per_night = cp["night_store_cost_per_store_per_night_inr"]

    assigned_df = _load_assigned_city_counts(con)
    assigned_map = assigned_df.set_index("city").to_dict(orient="index")
    sn_week_df = _load_store_nights_by_city_week(con)

    rng = np.random.default_rng(seed)

    # 1. Per-city universal Rs 25 fee estimates for Weeks 9-16 and Weeks 13-16
    window_results: dict[str, dict[str, dict[str, Any]]] = {}
    users_w9_16_cache: pd.DataFrame | None = None

    for win_key, _, start_wk, end_wk in WINDOWS:
        panel = _load_user_window_panel(con, start_wk, end_wk)
        if win_key == "w9_16":
            users_w9_16_cache = panel

        sn_win = (
            sn_week_df[sn_week_df["week"].between(start_wk, end_wk)]
            .groupby("city", as_index=False)[["store_nights", "night_store_cost_total"]]
            .sum()
            .set_index("city")
        )

        city_res: dict[str, dict[str, Any]] = {}
        for city in CITY_ORDER:
            ctrl_df = panel[
                (panel["city"] == city) & (panel["experiment_group"] == "control")
            ]
            city_res[city] = _bootstrap_city_control(
                ctrl_df=ctrl_df,
                all_users=int(assigned_map[city]["all_assigned_users"]),
                store_nights=int(sn_win.loc[city, "store_nights"]),
                store_cost_total=float(sn_win.loc[city, "night_store_cost_total"]),
                store_cost_per_night=store_cost_per_night,
                gross_margin_rate=gm_rate,
                n_boot=n_boot,
                rng=rng,
            )
        window_results[win_key] = city_res

    # Build tidy tables for contribution/order and break-even/retention
    contrib_rows: list[dict[str, Any]] = []
    breakeven_rows: list[dict[str, Any]] = []
    for win_key, win_label, _, _ in WINDOWS:
        for city in CITY_ORDER:
            res = window_results[win_key][city]
            for ref_key, ref_label, _ in REFUND_RATES:
                pt = res["point_by_refund"][ref_key]
                po_lo, po_hi = res["post_per_order_ci"][ref_key]
                tot_lo, tot_hi = res["post_total_ci"][ref_key]
                pre_lo, pre_hi = res["pre_per_order_ci"][ref_key]
                contrib_rows.append(
                    {
                        "window_key": win_key,
                        "window": win_label,
                        "city": city,
                        "refund_key": ref_key,
                        "refund_treatment": ref_label,
                        "est_night_orders": res["est_night_orders"],
                        "store_cost_total": res["store_cost_total"],
                        "pre_store_per_order": pt["pre_store_per_order"],
                        "pre_store_ci_low": pre_lo,
                        "pre_store_ci_high": pre_hi,
                        "post_store_per_order": pt["post_store_per_order"],
                        "post_store_ci_low": po_lo,
                        "post_store_ci_high": po_hi,
                        "post_store_total": pt["post_store_total"],
                        "post_total_ci_low": tot_lo,
                        "post_total_ci_high": tot_hi,
                    }
                )

            be_gm_lo, be_gm_hi = res["be_gross_margin_pct_ci"]
            be_opsn_lo, be_opsn_hi = res["be_orders_per_sn_ci"]
            est_opsn_lo, est_opsn_hi = res["est_orders_per_sn_ci"]
            fall_lo, fall_hi = res["demand_fall_pct_ci"]
            ret_lo, ret_hi = res["retention_2stores_pct_ci"]
            breakeven_rows.append(
                {
                    "window_key": win_key,
                    "window": win_label,
                    "city": city,
                    "est_night_orders": res["est_night_orders"],
                    "store_nights": res["store_nights"],
                    "store_cost_total": res["store_cost_total"],
                    "pre_store_per_order_0pct": res["point_by_refund"]["0pct"][
                        "pre_store_per_order"
                    ],
                    "be_gross_margin_pct": res["be_gross_margin_pct"],
                    "be_gross_margin_ci_low": be_gm_lo,
                    "be_gross_margin_ci_high": be_gm_hi,
                    "est_orders_per_sn": res["est_orders_per_sn"],
                    "est_orders_per_sn_ci_low": est_opsn_lo,
                    "est_orders_per_sn_ci_high": est_opsn_hi,
                    "be_orders_per_sn": res["be_orders_per_sn"],
                    "be_orders_per_sn_ci_low": be_opsn_lo,
                    "be_orders_per_sn_ci_high": be_opsn_hi,
                    "demand_fall_pct": res["demand_fall_pct"],
                    "demand_fall_ci_low": fall_lo,
                    "demand_fall_ci_high": fall_hi,
                    "retention_2stores_pct": res["retention_2stores_pct"],
                    "retention_2stores_ci_low": ret_lo,
                    "retention_2stores_ci_high": ret_hi,
                }
            )

    contrib_df = pd.DataFrame(contrib_rows)
    breakeven_df = pd.DataFrame(breakeven_rows)

    # 2. Bengaluru + Mumbai 8-week joint total across all three refund treatments
    w8 = window_results["w9_16"]
    blr_mum_rows: list[dict[str, Any]] = []
    blr_mum_orders = w8["Bengaluru"]["est_night_orders"] + w8["Mumbai"]["est_night_orders"]
    blr_mum_store_cost = (
        w8["Bengaluru"]["store_cost_total"] + w8["Mumbai"]["store_cost_total"]
    )
    for ref_key, ref_label, _ in REFUND_RATES:
        pt_post = (
            w8["Bengaluru"]["point_by_refund"][ref_key]["post_store_total"]
            + w8["Mumbai"]["point_by_refund"][ref_key]["post_store_total"]
        )
        pt_pre = (
            w8["Bengaluru"]["point_by_refund"][ref_key]["pre_store_total"]
            + w8["Mumbai"]["point_by_refund"][ref_key]["pre_store_total"]
        )
        boot_post = (
            w8["Bengaluru"]["boot_post_total"][ref_key]
            + w8["Mumbai"]["boot_post_total"][ref_key]
        )
        boot_pre = (
            w8["Bengaluru"]["boot_pre_total"][ref_key]
            + w8["Mumbai"]["boot_pre_total"][ref_key]
        )
        post_lo, post_hi = _pct_ci(boot_post)
        pre_lo, pre_hi = _pct_ci(boot_pre)
        blr_mum_rows.append(
            {
                "refund_key": ref_key,
                "refund_treatment": ref_label,
                "est_night_orders": blr_mum_orders,
                "store_cost_total": blr_mum_store_cost,
                "pre_store_total": pt_pre,
                "pre_store_ci_low": pre_lo,
                "pre_store_ci_high": pre_hi,
                "post_store_total": pt_post,
                "post_store_ci_low": post_lo,
                "post_store_ci_high": post_hi,
            }
        )
    blr_mum_df = pd.DataFrame(blr_mum_rows)

    # 3. 8-week policy comparison (avoidable AND unavoidable store cost, all three refund treatments)
    actual_sq = _compute_actual_status_quo(con)
    all4_store_cost = float(actual_sq["store_cost_total"])
    policy_specs: list[tuple[str, str, bool, list[str] | None]] = [
        ("status_quo", "Status quo (observed: 50/50 waiver, all 4 cities)", False, None),
        ("fee25_all4", "Estimate: Rs 25 fee for everyone, all 4 cities open", True, CITY_ORDER),
        (
            "fee25_blr_mum",
            "Estimate: Rs 25 fee, only Bengaluru + Mumbai open",
            True,
            ["Bengaluru", "Mumbai"],
        ),
        (
            "fee25_blr_only",
            "Estimate: Rs 25 fee, only Bengaluru open",
            True,
            ["Bengaluru"],
        ),
        ("all_stopped", "All nights stopped (0 cities open)", False, []),
    ]

    policy_rows: list[dict[str, Any]] = []
    for pkey, plabel, is_est, open_cities in policy_specs:
        row: dict[str, Any] = {
            "policy_key": pkey,
            "policy": plabel,
            "is_estimate": is_est,
            "unavoidable_store_cost_total": all4_store_cost,
        }
        if pkey == "status_quo":
            row["night_orders"] = float(actual_sq["night_orders"])
            row["store_cost_total"] = actual_sq["store_cost_total"]
            for ref_key, _, _ in REFUND_RATES:
                pre_pt = actual_sq["pre_total_by_refund"][ref_key]
                post_pt = actual_sq["post_total_by_refund"][ref_key]
                row[f"pre_{ref_key}"] = pre_pt
                row[f"pre_{ref_key}_ci_low"] = float("nan")
                row[f"pre_{ref_key}_ci_high"] = float("nan")
                row[f"post_{ref_key}"] = post_pt
                row[f"post_{ref_key}_ci_low"] = float("nan")
                row[f"post_{ref_key}_ci_high"] = float("nan")
                row[f"unavoidable_post_{ref_key}"] = pre_pt - all4_store_cost
                row[f"unavoidable_post_{ref_key}_ci_low"] = float("nan")
                row[f"unavoidable_post_{ref_key}_ci_high"] = float("nan")
        elif pkey == "all_stopped":
            row["night_orders"] = 0.0
            row["store_cost_total"] = 0.0
            for ref_key, _, _ in REFUND_RATES:
                row[f"pre_{ref_key}"] = 0.0
                row[f"pre_{ref_key}_ci_low"] = float("nan")
                row[f"pre_{ref_key}_ci_high"] = float("nan")
                row[f"post_{ref_key}"] = 0.0
                row[f"post_{ref_key}_ci_low"] = float("nan")
                row[f"post_{ref_key}_ci_high"] = float("nan")
                row[f"unavoidable_post_{ref_key}"] = -all4_store_cost
                row[f"unavoidable_post_{ref_key}_ci_low"] = float("nan")
                row[f"unavoidable_post_{ref_key}_ci_high"] = float("nan")
        else:
            assert open_cities is not None
            row["night_orders"] = float(
                sum(w8[c]["est_night_orders"] for c in open_cities)
            )
            row["store_cost_total"] = float(
                sum(w8[c]["store_cost_total"] for c in open_cities)
            )
            for ref_key, _, _ in REFUND_RATES:
                pre_pt = float(
                    sum(w8[c]["point_by_refund"][ref_key]["pre_store_total"] for c in open_cities)
                )
                pre_draws = np.sum(
                    [w8[c]["boot_pre_total"][ref_key] for c in open_cities], axis=0
                )
                pre_lo, pre_hi = _pct_ci(pre_draws)

                post_pt = float(
                    sum(w8[c]["point_by_refund"][ref_key]["post_store_total"] for c in open_cities)
                )
                post_draws = np.sum(
                    [w8[c]["boot_post_total"][ref_key] for c in open_cities], axis=0
                )
                post_lo, post_hi = _pct_ci(post_draws)

                unav_pt = pre_pt - all4_store_cost
                unav_lo, unav_hi = _pct_ci(pre_draws - all4_store_cost)

                row[f"pre_{ref_key}"] = pre_pt
                row[f"pre_{ref_key}_ci_low"] = pre_lo
                row[f"pre_{ref_key}_ci_high"] = pre_hi
                row[f"post_{ref_key}"] = post_pt
                row[f"post_{ref_key}_ci_low"] = post_lo
                row[f"post_{ref_key}_ci_high"] = post_hi
                row[f"unavoidable_post_{ref_key}"] = unav_pt
                row[f"unavoidable_post_{ref_key}_ci_low"] = unav_lo
                row[f"unavoidable_post_{ref_key}_ci_high"] = unav_hi
        policy_rows.append(row)
    policy_df = pd.DataFrame(policy_rows)

    # 4. Exploratory waiver net effect by city (scaled to free-arm users in each city)
    assert users_w9_16_cache is not None
    waiver_by_city = _compute_waiver_by_city(
        users_w9_16_cache, n_boot=n_boot, seed=seed
    )

    # Cross-check against Phase 3 overall Welch figure from src/experiment.py
    # (builds the exact same overall unstratified point estimate)
    exp_users = con.execute(
        """
        WITH post_night AS (
            SELECT
                customer_id,
                COUNT(*) AS night_orders,
                SUM(net_revenue - rider_cost - packaging_cost) AS night_contrib_pre_store,
                SUM(CASE WHEN week IN (13, 14, 15, 16) THEN 1 ELSE 0 END) AS w13_16_night_orders,
                SUM(CASE WHEN week IN (13, 14, 15, 16)
                         THEN net_revenue - rider_cost - packaging_cost ELSE 0.0 END)
                    AS w13_16_night_contrib_pre_store
            FROM orders_fact
            WHERE since_launch AND is_night
            GROUP BY customer_id
        )
        SELECT
            e.customer_id,
            CASE WHEN e.experiment_group = 'free_delivery' THEN 1 ELSE 0 END AS is_free,
            COALESCE(n.night_orders, 0) AS night_orders,
            COALESCE(n.night_contrib_pre_store, 0.0) AS night_contrib_pre_store,
            COALESCE(n.w13_16_night_orders, 0) AS w13_16_night_orders,
            COALESCE(n.w13_16_night_contrib_pre_store, 0.0) AS w13_16_night_contrib_pre_store
        FROM raw_experiment_assignment e
        LEFT JOIN post_night n ON e.customer_id = n.customer_id
        """
    ).fetchdf()
    overall_waiver_df = compute_waiver_economics(exp_users)
    overall_w9_16 = overall_waiver_df.iloc[0]
    waiver_by_city["overall_welch_inr"] = float(overall_w9_16["net_contrib_effect_c_inr"])
    waiver_by_city["overall_welch_ci_low_inr"] = float(overall_w9_16["net_contrib_ci_low_inr"])
    waiver_by_city["overall_welch_ci_high_inr"] = float(overall_w9_16["net_contrib_ci_high_inr"])

    # 5. Weekly (Weeks 9-16) estimated orders/store-night and contribution/order by city
    weekly_city_df = _compute_weekly_city_estimates(
        con, assigned_df, sn_week_df, store_cost_per_night
    )

    return {
        "bootstrap_reps": n_boot,
        "bootstrap_seed": seed,
        "cost_params": cp,
        "contrib_by_city": contrib_df,
        "breakeven_by_city": breakeven_df,
        "blr_mum_8wk": blr_mum_df,
        "policy_comparison": policy_df,
        "waiver_by_city": waiver_by_city,
        "weekly_by_city": weekly_city_df,
    }


def _fmt_rs_signed(val: float) -> str:
    if pd.isna(val):
        return "N/A"
    sign = "+" if val >= 0 else "-"
    return f"{sign}Rs {abs(val):,.2f}"


def _fmt_rs_plain(val: float) -> str:
    if pd.isna(val):
        return "N/A"
    return f"Rs {val:,.2f}"


def _fmt_ci_rs(lo: float, hi: float) -> str:
    if pd.isna(lo) or pd.isna(hi):
        return "Observed (no CI)"
    return f"[{_fmt_rs_signed(lo)}, {_fmt_rs_signed(hi)}]"


def _fmt_pct_signed(val: float) -> str:
    if pd.isna(val):
        return "N/A"
    return f"{val:+.1f}%"


def _fmt_ci_pct_signed(lo: float, hi: float) -> str:
    return f"[{lo:+.1f}%, {hi:+.1f}%]"


def _fmt_ci_pct(lo: float, hi: float) -> str:
    return f"[{lo:.2f}%, {hi:.2f}%]"


def _fmt_ci_num(lo: float, hi: float, decimals: int = 2) -> str:
    return f"[{lo:.{decimals}f}, {hi:.{decimals}f}]"


def write_decision_checks_report(
    results: dict[str, Any],
    output_path: Path,
) -> None:
    """Render `reports/decision_checks.md` with purely descriptive estimates (no decision wording)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cp = results["cost_params"]
    n_boot = results["bootstrap_reps"]
    seed = results["bootstrap_seed"]
    contrib_df = results["contrib_by_city"]
    be_df = results["breakeven_by_city"]
    blr_mum_df = results["blr_mum_8wk"]
    policy_df = results["policy_comparison"]
    waiver = results["waiver_by_city"]
    weekly_df = results["weekly_by_city"]

    lines: list[str] = []
    lines.append("# Pre-Phase 6 Decision Checks: Universal Rs 25 Night Fee Estimates")
    lines.append("")
    lines.append(
        "Generated automatically by `scripts/run_pipeline.py` from `src/decision_checks.py` "
        "using `orders_fact`, `store_nights`, `raw_experiment_assignment`, `raw_customers`, and "
        "`cost_params`. All figures below are descriptive estimates and observed summaries only."
    )
    lines.append("")
    lines.append("## Store-Cost Assumption & Estimation Method")
    lines.append("")
    lines.append(
        f"- **Store-cost assumption:** Night store operating cost is "
        f"**Rs {cp['night_store_cost_per_store_per_night_inr']:,.2f} per night-enabled store per night**, "
        f"treated as **avoidable** (saved if a store or city stops night operations) and charged for "
        f"every night in the window, including empty store-nights (4 stores × 56 nights = 224 store-nights "
        f"per city in Weeks 9–16, Rs 515,200.00/city; 4 stores × 28 nights = 112 store-nights per city in "
        f"Weeks 13–16, Rs 257,600.00/city). Columns labelled **Before Store Cost** show the result if "
        f"night store cost cannot be avoided."
    )
    lines.append(
        "- **Counterfactual estimate (labelled \"Estimate\"):** Within each city and window, control-arm "
        "night orders per assigned user and control-arm pre-store margin per night order (at the Rs 25 "
        "delivery fee) are scaled to all assigned users in that city, then unchanged city store-night cost "
        "is subtracted. Key assumptions: no interference between arms (SUTVA), control basket/discount/rider "
        "cost mix carries over to all users under a universal Rs 25 fee, and cancelled orders carry Rs 0 cost."
    )
    lines.append(
        f"- **Uncertainty:** 95% confidence intervals come from a user-level bootstrap "
        f"({n_boot:,} resamples of assigned control users with replacement within each city, "
        f"fixed seed `{seed}`). Assigned-user counts and store-night costs stay fixed across draws."
    )
    lines.append(
        "- **2-store reduction assumption (optimistic):** Section 2 evaluates halving night stores from "
        "4 to 2 per city while holding per-order margin constant. This is **optimistic**: longer rider "
        "distances, higher rider payouts, and slower delivery times are not modelled, so the reported "
        "demand retention needed is a **minimum**."
    )
    lines.append("")

    # --- Section 1: Per-city contribution per order across windows & refund treatments ---
    lines.append("---")
    lines.append("")
    lines.append("## 1. Estimate: Night Contribution per Order at Rs 25 Fee for Everyone")
    lines.append("")
    lines.append(
        "Estimated night contribution per order by city across both windows (Weeks 9–16 and Weeks 13–16) "
        "and all three refund treatments (0% primary, 22% of refunded GMV, 100% of refunded GMV). "
        "The **Before Store Cost** column applies if Rs 2,300/store-night is unavoidable."
    )
    lines.append("")

    for win_key, win_label, _, _ in WINDOWS:
        lines.append(f"### 1{('a' if win_key == 'w9_16' else 'b')}. {win_label} (Estimate)")
        lines.append("")
        lines.append(
            "| City | Refund Treatment | Est. Night Orders | Before Store Cost / Order [95% CI] | "
            "After Store Cost / Order | 95% CI (After Store / Order) | Est. Total After Store [95% CI] |"
        )
        lines.append("|---|---|---:|---:|---:|---|---:|")
        sub = contrib_df[contrib_df["window_key"] == win_key]
        for _, r in sub.iterrows():
            lines.append(
                f"| {r['city']} | {r['refund_treatment']} | {r['est_night_orders']:,.1f} | "
                f"{_fmt_rs_signed(r['pre_store_per_order'])} "
                f"[{_fmt_rs_signed(r['pre_store_ci_low'])}, {_fmt_rs_signed(r['pre_store_ci_high'])}] | "
                f"**{_fmt_rs_signed(r['post_store_per_order'])}** | "
                f"{_fmt_ci_rs(r['post_store_ci_low'], r['post_store_ci_high'])} | "
                f"{_fmt_rs_signed(r['post_store_total'])} "
                f"{_fmt_ci_rs(r['post_total_ci_low'], r['post_total_ci_high'])} |"
            )
        lines.append("")

    # --- Section 2: Break-even margin, break-even orders/store-night, demand fall, 2-store retention ---
    lines.append("---")
    lines.append("")
    lines.append(
        "## 2. Estimate: Break-Even Margin, Break-Even Volume, Demand Fall Cushion & 2-Store Retention"
    )
    lines.append("")
    lines.append(
        "Computed on the primary (0% refund) basis under a universal Rs 25 night fee. "
        "**Demand fall cushion** = `1 - (break-even orders/SN / estimated orders/SN)`: positive values "
        "indicate how far demand can fall before reaching Rs 0 contribution; negative values indicate "
        "estimated demand is already below break-even. **Min. retention for 2 of 4 stores** = "
        "`(0.5 × store cost) / (estimated orders × pre-store margin/order)`: values above 100% mean "
        "2 stores do not break even even if 100% of 4-store demand stays. Because longer rides and "
        "delivery-time effects are not modelled, 2-store retention figures are optimistic minimums."
    )
    lines.append("")

    for win_key, win_label, _, _ in WINDOWS:
        lines.append(f"### 2{('a' if win_key == 'w9_16' else 'b')}. {win_label} (Estimate, Primary 0% Refund)")
        lines.append("")
        lines.append(
            "| City | Break-Even Gross Margin [95% CI] | Est. Orders / SN [95% CI] | "
            "Break-Even Orders / SN [95% CI] | Demand Fall Cushion [95% CI] | "
            "Min. Retention for 2 Stores [95% CI] |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|")
        sub = be_df[be_df["window_key"] == win_key]
        for _, r in sub.iterrows():
            lines.append(
                f"| {r['city']} | "
                f"{r['be_gross_margin_pct']:.2f}% {_fmt_ci_pct(r['be_gross_margin_ci_low'], r['be_gross_margin_ci_high'])} | "
                f"{r['est_orders_per_sn']:.2f} {_fmt_ci_num(r['est_orders_per_sn_ci_low'], r['est_orders_per_sn_ci_high'])} | "
                f"{r['be_orders_per_sn']:.2f} {_fmt_ci_num(r['be_orders_per_sn_ci_low'], r['be_orders_per_sn_ci_high'])} | "
                f"{_fmt_pct_signed(r['demand_fall_pct'])} {_fmt_ci_pct_signed(r['demand_fall_ci_low'], r['demand_fall_ci_high'])} | "
                f"{r['retention_2stores_pct']:.1f}% [{r['retention_2stores_ci_low']:.1f}%, {r['retention_2stores_ci_high']:.1f}%] |"
            )
        lines.append("")

    # --- Section 3: Bengaluru + Mumbai 8-week total ---
    lines.append("---")
    lines.append("")
    lines.append("## 3. Estimate: Bengaluru + Mumbai Combined 8-Week Total (Rs 25 Fee)")
    lines.append("")
    lines.append(
        "Joint 8-week (Weeks 9–16) estimate for Bengaluru and Mumbai combined, using the same "
        "city-level control bootstrap draws (store cost = Rs 1,030,400.00 across 448 store-nights)."
    )
    lines.append("")
    lines.append(
        "| Refund Treatment | Est. Night Orders | Store Cost (Rs) | "
        "Est. Total Before Store [95% CI] | Est. Total After Store | 95% CI (After Store) |"
    )
    lines.append("|---|---:|---:|---:|---:|---|")
    for _, r in blr_mum_df.iterrows():
        lines.append(
            f"| {r['refund_treatment']} | {r['est_night_orders']:,.1f} | "
            f"{_fmt_rs_plain(r['store_cost_total'])} | "
            f"{_fmt_rs_signed(r['pre_store_total'])} "
            f"[{_fmt_rs_signed(r['pre_store_ci_low'])}, {_fmt_rs_signed(r['pre_store_ci_high'])}] | "
            f"**{_fmt_rs_signed(r['post_store_total'])}** | "
            f"{_fmt_ci_rs(r['post_store_ci_low'], r['post_store_ci_high'])} |"
        )
    lines.append("")

    # --- Section 4: 8-Week Policy Comparison ---
    lines.append("---")
    lines.append("")
    lines.append("## 4. 8-Week Policy Comparison: Total Night Contribution (Avoidable vs Unavoidable Store Cost)")
    lines.append("")
    lines.append("### 4a. If Night Store Cost Is Avoidable (Rs 2,300/store-night saved when cities stop nights)")
    lines.append("")
    lines.append(
        "Comparison across five 8-week (Weeks 9–16) operating configurations when night store cost "
        "is avoidable. Status quo is observed; Rs 25 fee rows are counterfactual estimates with "
        "95% user-level bootstrap CIs; stopping all nights yields Rs 0.00."
    )
    lines.append("")
    lines.append(
        "| Configuration | Type | Night Orders | Store Cost (Rs) | "
        "0% Refund (Primary) [95% CI] | 22% Refund [95% CI] | 100% Refund [95% CI] |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|")
    for _, r in policy_df.iterrows():
        kind = "Estimate" if r["is_estimate"] else ("Observed" if r["policy_key"] == "status_quo" else "Deterministic")
        cells: list[str] = []
        for ref_key, _, _ in REFUND_RATES:
            val = _fmt_rs_signed(r[f"post_{ref_key}"])
            if r["is_estimate"]:
                ci = _fmt_ci_rs(r[f"post_{ref_key}_ci_low"], r[f"post_{ref_key}_ci_high"])
                cells.append(f"{val} {ci}")
            else:
                cells.append(val)
        orders_str = f"{r['night_orders']:,.1f}" if r["is_estimate"] else f"{int(round(r['night_orders'])):,}"
        lines.append(
            f"| {r['policy']} | {kind} | {orders_str} | {_fmt_rs_plain(r['store_cost_total'])} | "
            f"{cells[0]} | {cells[1]} | {cells[2]} |"
        )
    lines.append("")

    lines.append("### 4b. If Night Store Cost Cannot Be Avoided (Fixed / Sunk Rs 2,060,800.00 Across All 16 Stores)")
    lines.append("")
    lines.append(
        "Same five 8-week (Weeks 9–16) configurations if the Rs 2,060,800.00 night store cost across "
        "all 16 night-enabled stores is a fixed commitment that continues even when cities stop nights. "
        "**Before Store (0% Ref)** shows marginal cash generated above the sunk cost; the three refund "
        "columns show net total contribution after subtracting the unavoidable Rs 2,060,800.00."
    )
    lines.append("")
    lines.append(
        "| Configuration | Type | Night Orders | Before Store (0% Ref) [95% CI] | "
        "Net After Sunk Store: 0% Ref [95% CI] | 22% Ref [95% CI] | 100% Ref [95% CI] |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|")
    for _, r in policy_df.iterrows():
        kind = "Estimate" if r["is_estimate"] else ("Observed" if r["policy_key"] == "status_quo" else "Deterministic")
        pre_cell = _fmt_rs_signed(r["pre_0pct"])
        if r["is_estimate"]:
            pre_cell += f" {_fmt_ci_rs(r['pre_0pct_ci_low'], r['pre_0pct_ci_high'])}"
        cells_u: list[str] = []
        for ref_key, _, _ in REFUND_RATES:
            val = _fmt_rs_signed(r[f"unavoidable_post_{ref_key}"])
            if r["is_estimate"]:
                ci = _fmt_ci_rs(
                    r[f"unavoidable_post_{ref_key}_ci_low"],
                    r[f"unavoidable_post_{ref_key}_ci_high"],
                )
                cells_u.append(f"{val} {ci}")
            else:
                cells_u.append(val)
        orders_str = f"{r['night_orders']:,.1f}" if r["is_estimate"] else f"{int(round(r['night_orders'])):,}"
        lines.append(
            f"| {r['policy']} | {kind} | {orders_str} | {pre_cell} | "
            f"{cells_u[0]} | {cells_u[1]} | {cells_u[2]} |"
        )
    lines.append("")

    # --- Section 5: Waiver Net Effect by City (Exploratory) ---
    lines.append("---")
    lines.append("")
    lines.append("## 5. Waiver Net Effect by City (Exploratory, Weeks 9–16)")
    lines.append("")
    lines.append(
        "Exploratory city-level estimate of the free-delivery waiver's net effect on night contribution "
        "**before store cost** (store cost is unchanged by the experiment), scaled to the free-arm "
        "assigned users in each city: `(mean_free - mean_control) × N_free_city`. 95% CIs come from "
        f"a stratified user-level bootstrap ({n_boot:,} reps, seed `{seed}`)."
    )
    lines.append("")
    lines.append(
        "| City | Free-Arm Users | Control Users | Mean Diff / User (Rs) | Est. Incremental Orders | "
        "Net Effect (Before Store, Rs) | 95% CI (Rs) |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---|")
    for _, r in waiver["by_city"].iterrows():
        lines.append(
            f"| {r['city']} | {int(r['n_free_users']):,} | {int(r['n_control_users']):,} | "
            f"{_fmt_rs_signed(r['diff_per_user'])} | {r['incremental_orders_est']:+,.1f} | "
            f"**{_fmt_rs_signed(r['net_effect_inr'])}** | "
            f"{_fmt_ci_rs(r['ci_low_inr'], r['ci_high_inr'])} |"
        )
    lines.append(
        f"| **Four-city sum (stratified)** | {int(waiver['by_city']['n_free_users'].sum()):,} | "
        f"{int(waiver['by_city']['n_control_users'].sum()):,} | — | "
        f"{waiver['by_city']['incremental_orders_est'].sum():+,.1f} | "
        f"**{_fmt_rs_signed(waiver['city_sum_inr'])}** | "
        f"{_fmt_ci_rs(waiver['city_sum_ci_low_inr'], waiver['city_sum_ci_high_inr'])} |"
    )
    lines.append("")
    lines.append(
        f"For reference, the unstratified overall waiver net effect from `src/experiment.py` "
        f"(Welch's t-test across all 42,000 users) is **{_fmt_rs_signed(waiver['overall_welch_inr'])}** "
        f"(95% CI {_fmt_ci_rs(waiver['overall_welch_ci_low_inr'], waiver['overall_welch_ci_high_inr'])}). "
        f"The small difference from the four-city sum ({_fmt_rs_signed(waiver['city_sum_inr'])}) "
        f"arises because the city sum weights each city's arm difference by its own free-arm share "
        f"rather than pooling all cities."
    )
    lines.append("")

    # --- Section 6: Weekly Estimated Orders/Store-Night & Contribution/Order by City ---
    lines.append("---")
    lines.append("")
    lines.append("## 6. Weekly Estimate by City: Orders per Store-Night & Contribution per Order (Weeks 9–16)")
    lines.append("")
    lines.append(
        "Weekly counterfactual estimates under the Rs 25 universal fee (primary 0% refund basis; "
        "28 store-nights and Rs 64,400.00 store cost per city per week), shown beside **each week's "
        "own break-even orders per store-night** (`Rs 2,300 / weekly control pre-store margin per order`)."
    )
    lines.append("")
    lines.append(
        "| City | Week | Est. Night Orders | Est. Orders / SN | Week Break-Even Orders / SN | "
        "Gap (Est. − BE) | Est. Contrib / Order (After Store) |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for _, r in weekly_df.iterrows():
        lines.append(
            f"| {r['city']} | Week {int(r['week'])} | {r['est_night_orders']:,.1f} | "
            f"{r['est_orders_per_sn']:.2f} | {r['week_be_orders_per_sn']:.2f} | "
            f"{r['gap_vs_be_orders_per_sn']:+.2f} | {_fmt_rs_signed(r['est_contrib_per_order'])} |"
        )
    lines.append("")

    output_path.write_text("\n".join(lines), encoding="utf-8")
