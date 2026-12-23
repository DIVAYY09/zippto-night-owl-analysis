"""Experiment analysis (M4): randomisation, ITT effects, novelty, spillover, robustness, waiver economics.

All calculations operate on the cleaned DuckDB connection created by
`src.pipeline.load_raw_tables` + `src.pipeline.run_cleaning`, following the
experiment decisions fixed in `docs/assumptions.md`:
- Intention-to-treat (ITT) on all 42,000 assigned users (including zero-order users).
- Post-launch window: 2026-09-28 00:00 IST onward (Weeks 9-16).
- Two-sided 95% confidence intervals and two-sided tests throughout.
- Per-user means use Welch's t-test; ratio metrics (AOV, contribution per night order)
  use a user-level stratified cluster bootstrap.
- Percentage-lift CIs include uncertainty in the control mean (delta method for
  per-user ratios; cluster bootstrap for order-level ratios).
"""

from __future__ import annotations

from typing import Any

import duckdb
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.formula.api as smf

CITY_ORDER = ["Bengaluru", "Mumbai", "Gurugram", "Hyderabad"]
PRIOR_FREQ_ORDER = ["0", "1-2", "3-5", "6+"]
CONTROL_NIGHT_FEE_INR = 25.0
BOOTSTRAP_REPS = 2000
BOOTSTRAP_SEED = 20260928


def _welch_stats(
    x_free: np.ndarray | pd.Series,
    x_ctrl: np.ndarray | pd.Series,
    alpha: float = 0.05,
    compute_lift: bool = True,
) -> dict[str, float]:
    """Two-sample Welch's t-test plus delta-method % lift CI (with control-mean uncertainty)."""
    xf = np.asarray(x_free, dtype=float)
    xc = np.asarray(x_ctrl, dtype=float)
    nf = len(xf)
    nc = len(xc)
    if nf < 2 or nc < 2:
        raise ValueError(f"Need at least 2 observations per arm (got {nf}, {nc}).")

    mf = float(np.mean(xf))
    mc = float(np.mean(xc))
    vf = float(np.var(xf, ddof=1))
    vc = float(np.var(xc, ddof=1))
    sef = float(np.sqrt(vf / nf))
    sec = float(np.sqrt(vc / nc))

    diff = mf - mc
    se_diff = float(np.sqrt(vf / nf + vc / nc))

    if se_diff == 0.0:
        t_stat = 0.0
        df = float(nf + nc - 2)
        p_val = 1.0
        ci_low = diff
        ci_high = diff
    else:
        t_stat = diff / se_diff
        num = (vf / nf + vc / nc) ** 2
        den = (vf / nf) ** 2 / (nf - 1) + (vc / nc) ** 2 / (nc - 1)
        df = float(num / den)
        t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df))
        p_val = float(2.0 * stats.t.sf(abs(t_stat), df))
        ci_low = diff - t_crit * se_diff
        ci_high = diff + t_crit * se_diff

    pooled_sd = float(np.sqrt(0.5 * (vf + vc)))
    smd = diff / pooled_sd if pooled_sd > 0.0 else 0.0

    # Delta method for L = mf / mc - 1, incorporating both sef and sec:
    # Var(mf / mc) = sef^2 / mc^2 + (mf^2 * sec^2) / mc^4
    if compute_lift and mc > 0.0:
        lift = mf / mc - 1.0
        var_lift = (sef / mc) ** 2 + ((mf * sec) / (mc ** 2)) ** 2
        se_lift = float(np.sqrt(var_lift))
        z_crit = float(stats.norm.ppf(1.0 - alpha / 2.0))
        lift_pct = 100.0 * lift
        lift_ci_low_pct = 100.0 * (lift - z_crit * se_lift)
        lift_ci_high_pct = 100.0 * (lift + z_crit * se_lift)
    else:
        lift_pct = float("nan")
        lift_ci_low_pct = float("nan")
        lift_ci_high_pct = float("nan")

    return {
        "n_free": float(nf),
        "n_control": float(nc),
        "free_mean": mf,
        "control_mean": mc,
        "diff": diff,
        "se_diff": se_diff,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "t_stat": float(t_stat),
        "df": df,
        "p_value": p_val,
        "smd": smd,
        "lift_pct": lift_pct,
        "lift_ci_low_pct": lift_ci_low_pct,
        "lift_ci_high_pct": lift_ci_high_pct,
    }


def _cluster_bootstrap_ratio(
    num_free: np.ndarray | pd.Series,
    den_free: np.ndarray | pd.Series,
    num_ctrl: np.ndarray | pd.Series,
    den_ctrl: np.ndarray | pd.Series,
    n_boot: int = BOOTSTRAP_REPS,
    seed: int = BOOTSTRAP_SEED,
    alpha: float = 0.05,
    compute_lift: bool = True,
) -> dict[str, float]:
    """Stratified user-level cluster bootstrap for ratio metrics (e.g., AOV = sum(gmv)/sum(orders)).

    Resamples users with replacement independently within each arm (preserving
    within-user correlation across multiple orders). Percentage-lift CIs come
    directly from the bootstrap distribution of `ratio_free / ratio_ctrl - 1`,
    automatically capturing uncertainty in both arms.
    """
    nf_arr = np.asarray(num_free, dtype=float)
    df_arr = np.asarray(den_free, dtype=float)
    nc_arr = np.asarray(num_ctrl, dtype=float)
    dc_arr = np.asarray(den_ctrl, dtype=float)

    n_f = len(nf_arr)
    n_c = len(nc_arr)

    rf_obs = float(nf_arr.sum() / df_arr.sum())
    rc_obs = float(nc_arr.sum() / dc_arr.sum())
    diff_obs = rf_obs - rc_obs

    rng = np.random.default_rng(seed)
    boot_rf = np.empty(n_boot, dtype=float)
    boot_rc = np.empty(n_boot, dtype=float)

    # Chunked vectorized resampling keeps memory small and execution fast (<0.5s).
    chunk = 200
    for start in range(0, n_boot, chunk):
        end = min(start + chunk, n_boot)
        b = end - start
        idx_f = rng.integers(0, n_f, size=(b, n_f))
        idx_c = rng.integers(0, n_c, size=(b, n_c))
        boot_rf[start:end] = nf_arr[idx_f].sum(axis=1) / df_arr[idx_f].sum(axis=1)
        boot_rc[start:end] = nc_arr[idx_c].sum(axis=1) / dc_arr[idx_c].sum(axis=1)

    boot_diff = boot_rf - boot_rc
    se_diff = float(np.std(boot_diff, ddof=1))
    ci_low, ci_high = np.quantile(boot_diff, [alpha / 2.0, 1.0 - alpha / 2.0])
    # Two-sided p-value from bootstrap SE (smooth even when effect is many SEs away from 0).
    p_val = float(2.0 * stats.norm.sf(abs(diff_obs) / se_diff)) if se_diff > 0.0 else 1.0

    if compute_lift and rc_obs > 0.0 and np.all(boot_rc > 0.0):
        lift_pct = 100.0 * (rf_obs / rc_obs - 1.0)
        boot_lift_pct = 100.0 * (boot_rf / boot_rc - 1.0)
        lift_ci_low_pct, lift_ci_high_pct = np.quantile(
            boot_lift_pct, [alpha / 2.0, 1.0 - alpha / 2.0]
        )
    else:
        lift_pct = float("nan")
        lift_ci_low_pct = float("nan")
        lift_ci_high_pct = float("nan")

    return {
        "n_free": float(n_f),
        "n_control": float(n_c),
        "free_mean": rf_obs,
        "control_mean": rc_obs,
        "diff": diff_obs,
        "se_diff": se_diff,
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "p_value": p_val,
        "lift_pct": float(lift_pct),
        "lift_ci_low_pct": float(lift_ci_low_pct),
        "lift_ci_high_pct": float(lift_ci_high_pct),
    }


def _prior_freq_bucket(pre_orders: pd.Series) -> pd.Categorical:
    """Assign each user to a clean pre-launch order frequency tier."""
    labels = np.where(
        pre_orders == 0,
        "0",
        np.where(pre_orders <= 2, "1-2", np.where(pre_orders <= 5, "3-5", "6+")),
    )
    return pd.Categorical(labels, categories=PRIOR_FREQ_ORDER, ordered=True)


def build_user_panel(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Build the 42,000-user ITT analysis panel from cleaned DuckDB tables."""
    df = con.execute(
        """
        WITH pre AS (
            SELECT
                customer_id,
                COUNT(*) AS pre_orders,
                SUM(gmv) AS pre_gmv
            FROM orders_fact
            WHERE NOT since_launch
            GROUP BY customer_id
        ),
        post_night AS (
            SELECT
                customer_id,
                COUNT(*) AS night_orders,
                SUM(gmv) AS night_gmv,
                SUM(discount) AS night_discount,
                SUM(delivery_fee) AS night_delivery_fee,
                SUM(refund_amount) AS night_refund_amount,
                SUM(net_revenue - rider_cost - packaging_cost) AS night_contrib_pre_store,
                SUM(contribution) AS night_contrib_post_store,
                SUM(CASE WHEN week = 9 THEN 1 ELSE 0 END) AS w9_night_orders,
                SUM(CASE WHEN week = 10 THEN 1 ELSE 0 END) AS w10_night_orders,
                SUM(CASE WHEN week = 11 THEN 1 ELSE 0 END) AS w11_night_orders,
                SUM(CASE WHEN week = 12 THEN 1 ELSE 0 END) AS w12_night_orders,
                SUM(CASE WHEN week = 13 THEN 1 ELSE 0 END) AS w13_night_orders,
                SUM(CASE WHEN week = 14 THEN 1 ELSE 0 END) AS w14_night_orders,
                SUM(CASE WHEN week = 15 THEN 1 ELSE 0 END) AS w15_night_orders,
                SUM(CASE WHEN week = 16 THEN 1 ELSE 0 END) AS w16_night_orders,
                SUM(CASE WHEN week IN (9, 10) THEN 1 ELSE 0 END) AS w9_10_night_orders,
                SUM(CASE WHEN week IN (13, 14, 15, 16) THEN 1 ELSE 0 END) AS w13_16_night_orders,
                SUM(CASE WHEN week IN (13, 14, 15, 16)
                         THEN net_revenue - rider_cost - packaging_cost ELSE 0.0 END)
                    AS w13_16_night_contrib_pre_store
            FROM orders_fact
            WHERE since_launch AND is_night
            GROUP BY customer_id
        ),
        post_day AS (
            SELECT
                customer_id,
                COUNT(*) AS day_orders,
                SUM(gmv) AS day_gmv,
                SUM(contribution) AS day_contrib
            FROM orders_fact
            WHERE since_launch AND NOT is_night
            GROUP BY customer_id
        )
        SELECT
            e.customer_id,
            e.experiment_group,
            CASE WHEN e.experiment_group = 'free_delivery' THEN 1 ELSE 0 END AS is_free,
            e.assigned_at,
            c.city,
            c.signup_date,
            DATE_DIFF('day', c.signup_date, DATE '2026-09-28') AS signup_days_before_launch,
            COALESCE(p.pre_orders, 0) AS pre_orders,
            CASE WHEN COALESCE(p.pre_orders, 0) >= 1 THEN 1 ELSE 0 END AS pre_active,
            COALESCE(p.pre_gmv, 0.0) AS pre_gmv,
            COALESCE(n.night_orders, 0) AS night_orders,
            CASE WHEN COALESCE(n.night_orders, 0) >= 1 THEN 1 ELSE 0 END AS night_converted,
            COALESCE(n.night_gmv, 0.0) AS night_gmv,
            COALESCE(n.night_discount, 0.0) AS night_discount,
            COALESCE(n.night_delivery_fee, 0.0) AS night_delivery_fee,
            COALESCE(n.night_refund_amount, 0.0) AS night_refund_amount,
            COALESCE(n.night_contrib_pre_store, 0.0) AS night_contrib_pre_store,
            COALESCE(n.night_contrib_post_store, 0.0) AS night_contrib_post_store,
            COALESCE(n.w9_night_orders, 0) AS w9_night_orders,
            COALESCE(n.w10_night_orders, 0) AS w10_night_orders,
            COALESCE(n.w11_night_orders, 0) AS w11_night_orders,
            COALESCE(n.w12_night_orders, 0) AS w12_night_orders,
            COALESCE(n.w13_night_orders, 0) AS w13_night_orders,
            COALESCE(n.w14_night_orders, 0) AS w14_night_orders,
            COALESCE(n.w15_night_orders, 0) AS w15_night_orders,
            COALESCE(n.w16_night_orders, 0) AS w16_night_orders,
            COALESCE(n.w9_10_night_orders, 0) AS w9_10_night_orders,
            COALESCE(n.w13_16_night_orders, 0) AS w13_16_night_orders,
            COALESCE(n.w13_16_night_contrib_pre_store, 0.0) AS w13_16_night_contrib_pre_store,
            COALESCE(d.day_orders, 0) AS day_orders,
            COALESCE(d.day_gmv, 0.0) AS day_gmv,
            COALESCE(d.day_contrib, 0.0) AS day_contrib
        FROM raw_experiment_assignment e
        JOIN raw_customers c ON e.customer_id = c.customer_id
        LEFT JOIN pre p ON e.customer_id = p.customer_id
        LEFT JOIN post_night n ON e.customer_id = n.customer_id
        LEFT JOIN post_day d ON e.customer_id = d.customer_id
        ORDER BY e.customer_id
        """
    ).fetchdf()

    if len(df) != df["customer_id"].nunique():
        raise ValueError("Duplicate customer_id rows in user panel.")
    if set(df["experiment_group"].unique()) != {"free_delivery", "control"}:
        raise ValueError(f"Unexpected experiment groups: {df['experiment_group'].unique()}")

    df["prior_freq_tier"] = _prior_freq_bucket(df["pre_orders"])
    return df


def compute_fee_verification(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Verify exact delivery fees actually charged by period and experiment group."""
    return con.execute(
        """
        SELECT
            CASE WHEN is_night THEN 'Night' ELSE 'Day' END AS period,
            experiment_group,
            delivery_fee,
            COUNT(*) AS delivered_orders
        FROM orders_fact
        WHERE since_launch
        GROUP BY 1, 2, 3
        ORDER BY CASE WHEN period = 'Night' THEN 0 ELSE 1 END, experiment_group, delivery_fee
        """
    ).fetchdf()


def compute_randomisation_checks(users: pd.DataFrame) -> dict[str, Any]:
    """Sample ratio test against 50/50 and baseline covariate balance across all assigned users."""
    free = users[users["is_free"] == 1]
    ctrl = users[users["is_free"] == 0]
    n_free = len(free)
    n_ctrl = len(ctrl)
    n_total = len(users)

    chi2_res = stats.chisquare([n_free, n_ctrl], f_exp=[n_total / 2.0, n_total / 2.0])
    binom_res = stats.binomtest(n_free, n=n_total, p=0.5, alternative="two-sided")

    srm = {
        "n_total": n_total,
        "n_free": n_free,
        "n_control": n_ctrl,
        "free_share_pct": 100.0 * n_free / n_total,
        "control_share_pct": 100.0 * n_ctrl / n_total,
        "diff_users": n_free - n_ctrl,
        "chi2_stat": float(chi2_res.statistic),
        "chi2_p_value": float(chi2_res.pvalue),
        "binom_p_value": float(binom_res.pvalue),
    }

    ct = pd.crosstab(users["city"], users["experiment_group"]).reindex(CITY_ORDER)
    city_chi2_stat, city_chi2_p, city_chi2_df, _ = stats.chi2_contingency(ct)
    city_chi2 = {
        "chi2_stat": float(city_chi2_stat),
        "df": int(city_chi2_df),
        "p_value": float(city_chi2_p),
        "contingency": ct.reset_index(),
    }

    balance_rows: list[dict[str, Any]] = []
    continuous_specs = [
        ("Signup tenure (days before launch)", "signup_days_before_launch", "days"),
        ("Pre-launch orders (Weeks 1-8)", "pre_orders", "orders"),
        ("Pre-launch GMV (Weeks 1-8)", "pre_gmv", "Rs"),
        ("Pre-launch active share (1+ order)", "pre_active", "share"),
    ]
    for label, col, unit in continuous_specs:
        st = _welch_stats(free[col], ctrl[col], compute_lift=False)
        balance_rows.append(
            {
                "covariate": label,
                "unit": unit,
                "free_mean": st["free_mean"],
                "control_mean": st["control_mean"],
                "diff": st["diff"],
                "smd": st["smd"],
                "abs_smd": abs(st["smd"]),
                "p_value": st["p_value"],
                "imbalanced_p05": bool(st["p_value"] < 0.05),
            }
        )

    for city in CITY_ORDER:
        f_ind = (free["city"] == city).astype(float)
        c_ind = (ctrl["city"] == city).astype(float)
        st = _welch_stats(f_ind, c_ind, compute_lift=False)
        balance_rows.append(
            {
                "covariate": f"City share: {city}",
                "unit": "share",
                "free_mean": st["free_mean"],
                "control_mean": st["control_mean"],
                "diff": st["diff"],
                "smd": st["smd"],
                "abs_smd": abs(st["smd"]),
                "p_value": st["p_value"],
                "imbalanced_p05": bool(st["p_value"] < 0.05),
            }
        )

    balance_df = pd.DataFrame(balance_rows)
    return {"srm": srm, "city_chi2": city_chi2, "balance_table": balance_df}


def _ols_adjusted_user_effect(
    users: pd.DataFrame,
    outcome_col: str,
) -> dict[str, float]:
    """OLS with HC3 robust SEs controlling for city, signup date, and pre-launch orders."""
    model = smf.ols(
        f"{outcome_col} ~ is_free + C(city) + signup_days_before_launch + pre_orders",
        data=users,
    ).fit(cov_type="HC3")
    coef = float(model.params["is_free"])
    se = float(model.bse["is_free"])
    ci_low, ci_high = model.conf_int().loc["is_free"]
    p_val = float(model.pvalues["is_free"])
    return {
        "adj_diff": coef,
        "adj_se": se,
        "adj_ci_low": float(ci_low),
        "adj_ci_high": float(ci_high),
        "adj_p_value": p_val,
    }


def _ols_adjusted_order_effect(
    night_orders_df: pd.DataFrame,
    outcome_col: str,
) -> dict[str, float]:
    """Order-level OLS with user-clustered SEs controlling for city, signup date, and pre-launch orders."""
    model = smf.ols(
        f"{outcome_col} ~ is_free + C(city) + signup_days_before_launch + pre_orders",
        data=night_orders_df,
    ).fit(
        cov_type="cluster",
        cov_kwds={"groups": night_orders_df["customer_id"]},
    )
    coef = float(model.params["is_free"])
    se = float(model.bse["is_free"])
    ci_low, ci_high = model.conf_int().loc["is_free"]
    p_val = float(model.pvalues["is_free"])
    return {
        "adj_diff": coef,
        "adj_se": se,
        "adj_ci_low": float(ci_low),
        "adj_ci_high": float(ci_high),
        "adj_p_value": p_val,
    }


def compute_main_effects(
    users: pd.DataFrame,
    con: duckdb.DuckDBPyConnection,
) -> dict[str, pd.DataFrame]:
    """Compute unadjusted and regression-adjusted ITT effects on all 42,000 assigned users."""
    free = users[users["is_free"] == 1]
    ctrl = users[users["is_free"] == 0]

    # Order-level post-launch night table with baseline user covariates for adjusted ratio checks.
    night_orders_df = con.execute(
        """
        WITH pre AS (
            SELECT customer_id, COUNT(*) AS pre_orders
            FROM orders_fact
            WHERE NOT since_launch
            GROUP BY customer_id
        )
        SELECT
            o.order_id,
            o.customer_id,
            CASE WHEN o.experiment_group = 'free_delivery' THEN 1 ELSE 0 END AS is_free,
            c.city,
            DATE_DIFF('day', c.signup_date, DATE '2026-09-28') AS signup_days_before_launch,
            COALESCE(p.pre_orders, 0) AS pre_orders,
            o.gmv,
            (o.net_revenue - o.rider_cost - o.packaging_cost) AS contrib_pre_store,
            o.contribution AS contrib_post_store
        FROM orders_fact o
        JOIN raw_customers c ON o.customer_id = c.customer_id
        LEFT JOIN pre p ON o.customer_id = p.customer_id
        WHERE o.since_launch AND o.is_night
        """
    ).fetchdf()

    rows: list[dict[str, Any]] = []

    # 1. Per-user ITT outcomes (Welch + HC3 regression adjustment)
    user_specs = [
        ("night_orders", "Night orders per user (Primary)", "orders", True),
        ("night_converted", "Night conversion (1+ night order)", "share", True),
        ("night_contrib_pre_store", "Night contribution/user (before store cost)", "Rs", True),
        ("night_contrib_post_store", "Night contribution/user (after store cost)", "Rs", False),
    ]
    for col, label, unit, show_lift in user_specs:
        unadj = _welch_stats(free[col], ctrl[col], compute_lift=show_lift)
        adj = _ols_adjusted_user_effect(users, col)
        rows.append(
            {
                "metric_key": col,
                "metric": label,
                "unit": unit,
                "method": "Welch t-test (unadj) / OLS HC3 (adj)",
                "free_mean": unadj["free_mean"],
                "control_mean": unadj["control_mean"],
                "diff": unadj["diff"],
                "ci_low": unadj["ci_low"],
                "ci_high": unadj["ci_high"],
                "p_value": unadj["p_value"],
                "lift_pct": unadj["lift_pct"],
                "lift_ci_low_pct": unadj["lift_ci_low_pct"],
                "lift_ci_high_pct": unadj["lift_ci_high_pct"],
                "adj_diff": adj["adj_diff"],
                "adj_ci_low": adj["adj_ci_low"],
                "adj_ci_high": adj["adj_ci_high"],
                "adj_p_value": adj["adj_p_value"],
                "adj_shift": adj["adj_diff"] - unadj["diff"],
            }
        )

    # 2. Order-level ratio outcomes (descriptive: condition on post-treatment ordering)
    ratio_specs = [
        ("night_aov", "Night AOV (GMV / night order; descriptive)", "night_gmv", "gmv", True, 0),
        (
            "night_contrib_pre_per_order",
            "Night contribution/order before store cost (descriptive)",
            "night_contrib_pre_store",
            "contrib_pre_store",
            True,
            1,
        ),
        (
            "night_contrib_post_per_order",
            "Night contribution/order after store cost (descriptive)",
            "night_contrib_post_store",
            "contrib_post_store",
            False,
            2,
        ),
    ]
    for key, label, num_col, order_col, show_lift, seed_offset in ratio_specs:
        unadj = _cluster_bootstrap_ratio(
            free[num_col],
            free["night_orders"],
            ctrl[num_col],
            ctrl["night_orders"],
            n_boot=BOOTSTRAP_REPS,
            seed=BOOTSTRAP_SEED + seed_offset,
            compute_lift=show_lift,
        )
        adj = _ols_adjusted_order_effect(night_orders_df, order_col)
        rows.append(
            {
                "metric_key": key,
                "metric": label,
                "unit": "Rs",
                "method": "User bootstrap (unadj) / Clustered OLS (adj)",
                "free_mean": unadj["free_mean"],
                "control_mean": unadj["control_mean"],
                "diff": unadj["diff"],
                "ci_low": unadj["ci_low"],
                "ci_high": unadj["ci_high"],
                "p_value": unadj["p_value"],
                "lift_pct": unadj["lift_pct"],
                "lift_ci_low_pct": unadj["lift_ci_low_pct"],
                "lift_ci_high_pct": unadj["lift_ci_high_pct"],
                "adj_diff": adj["adj_diff"],
                "adj_ci_low": adj["adj_ci_low"],
                "adj_ci_high": adj["adj_ci_high"],
                "adj_p_value": adj["adj_p_value"],
                "adj_shift": adj["adj_diff"] - unadj["diff"],
            }
        )

    return {"summary": pd.DataFrame(rows)}


def compute_novelty_analysis(users: pd.DataFrame) -> dict[str, Any]:
    """Weekly lift (Weeks 9-16), pooled Weeks 9-10 vs 13-16, and primary within-user decay test."""
    free = users[users["is_free"] == 1]
    ctrl = users[users["is_free"] == 0]

    weekly_rows: list[dict[str, Any]] = []
    for week in range(9, 17):
        col = f"w{week}_night_orders"
        st = _welch_stats(free[col], ctrl[col], compute_lift=True)
        weekly_rows.append(
            {
                "week": week,
                "post_launch_week": week - 8,
                "free_orders": int(free[col].sum()),
                "control_orders": int(ctrl[col].sum()),
                "free_rate": st["free_mean"],
                "control_rate": st["control_mean"],
                "diff": st["diff"],
                "ci_low": st["ci_low"],
                "ci_high": st["ci_high"],
                "lift_pct": st["lift_pct"],
                "lift_ci_low_pct": st["lift_ci_low_pct"],
                "lift_ci_high_pct": st["lift_ci_high_pct"],
                "p_value": st["p_value"],
            }
        )
    weekly_df = pd.DataFrame(weekly_rows)

    # Pooled weekly rates (orders per assigned user per week)
    f_early = free["w9_10_night_orders"] / 2.0
    c_early = ctrl["w9_10_night_orders"] / 2.0
    f_late = free["w13_16_night_orders"] / 4.0
    c_late = ctrl["w13_16_night_orders"] / 4.0

    early_st = _welch_stats(f_early, c_early, compute_lift=True)
    late_st = _welch_stats(f_late, c_late, compute_lift=True)

    pooled_df = pd.DataFrame(
        [
            {
                "period": "Weeks 9-10 (Early, 2 wks)",
                "weeks_count": 2,
                "free_orders": int(free["w9_10_night_orders"].sum()),
                "control_orders": int(ctrl["w9_10_night_orders"].sum()),
                "free_weekly_rate": early_st["free_mean"],
                "control_weekly_rate": early_st["control_mean"],
                "diff": early_st["diff"],
                "ci_low": early_st["ci_low"],
                "ci_high": early_st["ci_high"],
                "lift_pct": early_st["lift_pct"],
                "lift_ci_low_pct": early_st["lift_ci_low_pct"],
                "lift_ci_high_pct": early_st["lift_ci_high_pct"],
                "p_value": early_st["p_value"],
            },
            {
                "period": "Weeks 13-16 (Late, 4 wks)",
                "weeks_count": 4,
                "free_orders": int(free["w13_16_night_orders"].sum()),
                "control_orders": int(ctrl["w13_16_night_orders"].sum()),
                "free_weekly_rate": late_st["free_mean"],
                "control_weekly_rate": late_st["control_mean"],
                "diff": late_st["diff"],
                "ci_low": late_st["ci_low"],
                "ci_high": late_st["ci_high"],
                "lift_pct": late_st["lift_pct"],
                "lift_ci_low_pct": late_st["lift_ci_low_pct"],
                "lift_ci_high_pct": late_st["lift_ci_high_pct"],
                "p_value": late_st["p_value"],
            },
        ]
    )

    # Single primary novelty/decay test: within-user change (Weeks 13-16 rate minus Weeks 9-10 rate)
    # compared between arms via Welch's t-test. Makes no linearity assumption across weeks.
    f_change = f_late - f_early
    c_change = c_late - c_early
    chg_st = _welch_stats(f_change, c_change, compute_lift=False)
    primary_decay_test = {
        "test_name": "Within-user change (Weeks 13-16 weekly rate minus Weeks 9-10 weekly rate), Free vs Control",
        "free_change": chg_st["free_mean"],
        "control_change": chg_st["control_mean"],
        "diff_in_change": chg_st["diff"],
        "se_diff": chg_st["se_diff"],
        "ci_low": chg_st["ci_low"],
        "ci_high": chg_st["ci_high"],
        "t_stat": chg_st["t_stat"],
        "p_value": chg_st["p_value"],
    }

    return {
        "weekly": weekly_df,
        "pooled": pooled_df,
        "primary_decay_test": primary_decay_test,
    }


def compute_spillover_and_heterogeneity(users: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Day-order guardrail spillover plus exploratory heterogeneity by city and prior frequency."""
    free = users[users["is_free"] == 1]
    ctrl = users[users["is_free"] == 0]

    # Guardrail: Day-order spillover (with pre-launch baseline anchor for context)
    spill_rows: list[dict[str, Any]] = []
    for col, label, unit in [
        ("day_orders", "Post-launch day orders per user (Guardrail)", "orders"),
        ("day_gmv", "Post-launch day GMV per user", "Rs"),
        ("pre_orders", "Pre-launch orders per user (Baseline anchor)", "orders"),
    ]:
        st = _welch_stats(free[col], ctrl[col], compute_lift=True)
        adj = _ols_adjusted_user_effect(users, col) if col != "pre_orders" else None
        spill_rows.append(
            {
                "metric_key": col,
                "metric": label,
                "unit": unit,
                "free_mean": st["free_mean"],
                "control_mean": st["control_mean"],
                "diff": st["diff"],
                "ci_low": st["ci_low"],
                "ci_high": st["ci_high"],
                "lift_pct": st["lift_pct"],
                "lift_ci_low_pct": st["lift_ci_low_pct"],
                "lift_ci_high_pct": st["lift_ci_high_pct"],
                "p_value": st["p_value"],
                "adj_diff": adj["adj_diff"] if adj else float("nan"),
                "adj_p_value": adj["adj_p_value"] if adj else float("nan"),
            }
        )
    spillover_df = pd.DataFrame(spill_rows)

    # Exploratory subgroup: by city
    city_rows: list[dict[str, Any]] = []
    for city in CITY_ORDER:
        sub = users[users["city"] == city]
        sf = sub[sub["is_free"] == 1]
        sc = sub[sub["is_free"] == 0]
        ord_st = _welch_stats(sf["night_orders"], sc["night_orders"], compute_lift=True)
        pre_st = _welch_stats(
            sf["night_contrib_pre_store"], sc["night_contrib_pre_store"], compute_lift=False
        )
        post_st = _welch_stats(
            sf["night_contrib_post_store"], sc["night_contrib_post_store"], compute_lift=False
        )
        city_rows.append(
            {
                "city": city,
                "n_free": len(sf),
                "n_control": len(sc),
                "free_night_orders_per_user": ord_st["free_mean"],
                "control_night_orders_per_user": ord_st["control_mean"],
                "diff": ord_st["diff"],
                "ci_low": ord_st["ci_low"],
                "ci_high": ord_st["ci_high"],
                "lift_pct": ord_st["lift_pct"],
                "lift_ci_low_pct": ord_st["lift_ci_low_pct"],
                "lift_ci_high_pct": ord_st["lift_ci_high_pct"],
                "p_value": ord_st["p_value"],
                "contrib_pre_store_diff": pre_st["diff"],
                "contrib_pre_store_p": pre_st["p_value"],
                "contrib_post_store_diff": post_st["diff"],
                "contrib_post_store_p": post_st["p_value"],
            }
        )
    by_city_df = pd.DataFrame(city_rows)

    # Exploratory subgroup: by pre-launch order frequency tier
    tier_rows: list[dict[str, Any]] = []
    for tier in PRIOR_FREQ_ORDER:
        sub = users[users["prior_freq_tier"] == tier]
        sf = sub[sub["is_free"] == 1]
        sc = sub[sub["is_free"] == 0]
        ord_st = _welch_stats(sf["night_orders"], sc["night_orders"], compute_lift=True)
        pre_st = _welch_stats(
            sf["night_contrib_pre_store"], sc["night_contrib_pre_store"], compute_lift=False
        )
        tier_rows.append(
            {
                "prior_freq_tier": tier,
                "n_free": len(sf),
                "n_control": len(sc),
                "free_night_orders_per_user": ord_st["free_mean"],
                "control_night_orders_per_user": ord_st["control_mean"],
                "diff": ord_st["diff"],
                "ci_low": ord_st["ci_low"],
                "ci_high": ord_st["ci_high"],
                "lift_pct": ord_st["lift_pct"],
                "lift_ci_low_pct": ord_st["lift_ci_low_pct"],
                "lift_ci_high_pct": ord_st["lift_ci_high_pct"],
                "p_value": ord_st["p_value"],
                "contrib_pre_store_diff": pre_st["diff"],
                "contrib_pre_store_p": pre_st["p_value"],
            }
        )
    by_freq_df = pd.DataFrame(tier_rows)

    return {
        "spillover": spillover_df,
        "by_city": by_city_df,
        "by_prior_frequency": by_freq_df,
    }


def compute_robustness_checks(users: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Non-parametric rank tests (Mann-Whitney U) and capped-outlier versions of the main result."""
    free = users[users["is_free"] == 1]
    ctrl = users[users["is_free"] == 0]

    # 1. Rank tests (two-sided Mann-Whitney U)
    rank_rows: list[dict[str, Any]] = []
    active_free = free[free["night_orders"] >= 1]
    active_ctrl = ctrl[ctrl["night_orders"] >= 1]
    rank_specs = [
        ("Night orders/user (all 42,000 ITT users)", free["night_orders"], ctrl["night_orders"]),
        (
            "Night orders/user (active night buyers, 1+ order; descriptive)",
            active_free["night_orders"],
            active_ctrl["night_orders"],
        ),
        (
            "Night contribution/user before store cost (all 42,000 users)",
            free["night_contrib_pre_store"],
            ctrl["night_contrib_pre_store"],
        ),
    ]
    for label, xf, xc in rank_specs:
        res = stats.mannwhitneyu(xf, xc, alternative="two-sided")
        prob_sup = float(res.statistic / (len(xf) * len(xc)))
        rank_rows.append(
            {
                "metric": label,
                "n_free": len(xf),
                "n_control": len(xc),
                "free_median": float(np.median(xf)),
                "control_median": float(np.median(xc)),
                "u_statistic": float(res.statistic),
                "prob_free_gt_ctrl": prob_sup,
                "p_value": float(res.pvalue),
            }
        )
    rank_df = pd.DataFrame(rank_rows)

    # 2. Capped-outlier (Winsorised) checks on night orders per user
    p99 = float(np.quantile(users["night_orders"], 0.99))
    p995 = float(np.quantile(users["night_orders"], 0.995))

    cap_rows: list[dict[str, Any]] = []
    cap_specs = [
        ("Uncapped baseline (all 42,000 users)", None),
        (f"Capped at 99th pct ({p99:.0f} orders)", p99),
        (f"Capped at 99.5th pct ({p995:.0f} orders)", p995),
    ]
    for label, cap_val in cap_specs:
        if cap_val is None:
            xf = free["night_orders"]
            xc = ctrl["night_orders"]
            n_capped = 0
        else:
            xf = free["night_orders"].clip(upper=cap_val)
            xc = ctrl["night_orders"].clip(upper=cap_val)
            n_capped = int((users["night_orders"] > cap_val).sum())
        st = _welch_stats(xf, xc, compute_lift=True)
        cap_rows.append(
            {
                "specification": label,
                "cap_value": cap_val if cap_val is not None else float(users["night_orders"].max()),
                "users_capped": n_capped,
                "free_mean": st["free_mean"],
                "control_mean": st["control_mean"],
                "diff": st["diff"],
                "ci_low": st["ci_low"],
                "ci_high": st["ci_high"],
                "lift_pct": st["lift_pct"],
                "lift_ci_low_pct": st["lift_ci_low_pct"],
                "lift_ci_high_pct": st["lift_ci_high_pct"],
                "p_value": st["p_value"],
            }
        )
    capped_df = pd.DataFrame(cap_rows)

    return {"rank_tests": rank_df, "capped_outliers": capped_df}


def compute_waiver_economics(users: pd.DataFrame) -> pd.DataFrame:
    """Waiver economics decomposition for All Post-Launch (Weeks 9-16) and Late (Weeks 13-16).

    Leads with (c) Net before-store contribution effect scaled to the free_delivery arm:
        (c) = (mean_contrib_pre_free - mean_contrib_pre_ctrl) * N_free
    and decomposes it algebraically to the rupee:
        (a) Fees given up on inframarginal orders = -(control_rate * N_free * Rs 25)
        (b) Contribution before store cost from incremental orders = incremental_orders * m_free
        (mix) Non-fee per-order margin residual on baseline orders = (control_rate * N_free) * (m_free - (m_ctrl - 25))
    so that (a) + (b) + (mix) == (c) exactly.

    Total nominal waived fees (`free_night_orders * Rs 25`) is reported separately
    and explicitly labelled as nominal waived fees, not the economic cost.
    """
    free = users[users["is_free"] == 1]
    ctrl = users[users["is_free"] == 0]
    n_free = float(len(free))

    periods = [
        (
            "All Post-Launch (Weeks 9-16)",
            "night_orders",
            "night_contrib_pre_store",
        ),
        (
            "Late Period (Weeks 13-16)",
            "w13_16_night_orders",
            "w13_16_night_contrib_pre_store",
        ),
    ]

    rows: list[dict[str, Any]] = []
    for label, ord_col, contrib_col in periods:
        ord_st = _welch_stats(free[ord_col], ctrl[ord_col], compute_lift=True)
        c_st = _welch_stats(free[contrib_col], ctrl[contrib_col], compute_lift=False)

        free_orders = float(free[ord_col].sum())
        ctrl_orders = float(ctrl[ord_col].sum())
        m_free = float(free[contrib_col].sum() / free_orders)
        m_ctrl = float(ctrl[contrib_col].sum() / ctrl_orders)

        inframarginal_orders = ord_st["control_mean"] * n_free
        incremental_orders = ord_st["diff"] * n_free
        inc_orders_ci_low = ord_st["ci_low"] * n_free
        inc_orders_ci_high = ord_st["ci_high"] * n_free

        # (c) Net effect on before-store contribution (scaled to free-arm size)
        net_effect_c = c_st["diff"] * n_free
        net_ci_low = c_st["ci_low"] * n_free
        net_ci_high = c_st["ci_high"] * n_free

        # (a) Fees given up on orders that would have happened anyway
        inframarginal_fees_a = -inframarginal_orders * CONTROL_NIGHT_FEE_INR
        # (b) Contribution before store cost from incremental orders (at Rs 0 fee)
        incremental_contrib_b = incremental_orders * m_free
        # Residual: tiny per-order non-fee margin difference between arms on baseline orders
        non_fee_mix_residual = inframarginal_orders * (m_free - (m_ctrl - CONTROL_NIGHT_FEE_INR))

        # Nominal waived fees (reported explicitly as nominal, NOT economic cost)
        total_nominal_waived_fees = free_orders * CONTROL_NIGHT_FEE_INR
        nominal_waived_per_inc_order = (
            total_nominal_waived_fees / incremental_orders
            if incremental_orders > 0
            else float("nan")
        )
        inframarginal_fees_per_inc_order = (
            abs(inframarginal_fees_a) / incremental_orders
            if incremental_orders > 0
            else float("nan")
        )
        non_fee_mix_residual_per_inc_order = (
            non_fee_mix_residual / incremental_orders
            if incremental_orders > 0
            else float("nan")
        )
        net_effect_per_inc_order = (
            net_effect_c / incremental_orders if incremental_orders > 0 else float("nan")
        )

        rows.append(
            {
                "period": label,
                "n_free_users": int(n_free),
                "free_night_orders": int(free_orders),
                "inframarginal_orders_est": inframarginal_orders,
                "incremental_night_orders": incremental_orders,
                "inc_orders_ci_low": inc_orders_ci_low,
                "inc_orders_ci_high": inc_orders_ci_high,
                "lift_pct": ord_st["lift_pct"],
                "lift_ci_low_pct": ord_st["lift_ci_low_pct"],
                "lift_ci_high_pct": ord_st["lift_ci_high_pct"],
                "contrib_pre_store_per_free_order": m_free,
                "contrib_pre_store_per_ctrl_order": m_ctrl,
                "net_contrib_effect_c_inr": net_effect_c,
                "net_contrib_ci_low_inr": net_ci_low,
                "net_contrib_ci_high_inr": net_ci_high,
                "net_contrib_p_value": c_st["p_value"],
                "inframarginal_fees_given_up_a_inr": inframarginal_fees_a,
                "incremental_orders_contrib_b_inr": incremental_contrib_b,
                "non_fee_mix_residual_inr": non_fee_mix_residual,
                "reconciliation_check_inr": (
                    inframarginal_fees_a + incremental_contrib_b + non_fee_mix_residual
                ),
                "inframarginal_fees_per_inc_order": inframarginal_fees_per_inc_order,
                "non_fee_mix_residual_per_inc_order": non_fee_mix_residual_per_inc_order,
                "net_effect_per_inc_order": net_effect_per_inc_order,
                "total_nominal_waived_fees_inr": total_nominal_waived_fees,
                "nominal_waived_fees_per_inc_order": nominal_waived_per_inc_order,
            }
        )

    return pd.DataFrame(rows)


def compute_threat_diagnostics(
    con: duckdb.DuckDBPyConnection,
    users: pd.DataFrame,
) -> dict[str, Any]:
    """Empirical diagnostics by arm for Section 7 ('How this result could be wrong')."""
    # 1. Night on-time % and delivery time by arm (SUTVA / rider congestion check)
    ops_df = con.execute(
        """
        SELECT
            experiment_group,
            COUNT(*) AS night_orders,
            100.0 * AVG(CASE WHEN is_on_time THEN 1.0 ELSE 0.0 END) AS on_time_pct,
            AVG(delivered_minutes) AS avg_delivered_minutes,
            100.0 * SUM(refund_amount) / SUM(gmv) AS refund_rate_gmv_pct
        FROM orders_fact
        WHERE since_launch AND is_night
        GROUP BY experiment_group
        ORDER BY experiment_group
        """
    ).fetchdf()

    # Order-level on-time arrays for p-value
    ot_df = con.execute(
        """
        SELECT experiment_group, CASE WHEN is_on_time THEN 1.0 ELSE 0.0 END AS ot, delivered_minutes
        FROM orders_fact
        WHERE since_launch AND is_night
        """
    ).fetchdf()
    ot_free = ot_df.loc[ot_df["experiment_group"] == "free_delivery", "ot"]
    ot_ctrl = ot_df.loc[ot_df["experiment_group"] == "control", "ot"]
    ot_st = _welch_stats(ot_free, ot_ctrl, compute_lift=False)

    # 2. Night cancellation rate by arm (from orders_step4_no_test: DELIVERED vs CANCELLED)
    canc_df = con.execute(
        """
        SELECT
            e.experiment_group,
            SUM(CASE WHEN o.status = 'DELIVERED' THEN 1 ELSE 0 END) AS delivered,
            SUM(CASE WHEN o.status = 'CANCELLED' THEN 1 ELSE 0 END) AS cancelled,
            100.0 * SUM(CASE WHEN o.status = 'CANCELLED' THEN 1 ELSE 0 END)
                / COUNT(*) AS cancellation_rate_pct
        FROM orders_step4_no_test o
        JOIN raw_experiment_assignment e ON o.customer_id = e.customer_id
        WHERE o.status IN ('DELIVERED', 'CANCELLED')
          AND o.created_at_ist >= TIMESTAMP '2026-09-28 00:00:00'
          AND EXTRACT(HOUR FROM o.created_at_ist) < 4
        GROUP BY e.experiment_group
        ORDER BY e.experiment_group
        """
    ).fetchdf()

    canc_ct = canc_df[["delivered", "cancelled"]].to_numpy()
    _, canc_p, _, _ = stats.chi2_contingency(canc_ct)

    # 3. User-level night refund amount comparison
    free = users[users["is_free"] == 1]
    ctrl = users[users["is_free"] == 0]
    ref_user_st = _welch_stats(
        free["night_refund_amount"], ctrl["night_refund_amount"], compute_lift=False
    )

    # 4. Night order volume split: repeat buyers vs single-order buyers
    n_night_buyers = int((users["night_orders"] >= 1).sum())
    n_repeat_buyers = int((users["night_orders"] >= 2).sum())

    return {
        "ops_by_arm": ops_df,
        "on_time_diff_pp": 100.0 * ot_st["diff"],
        "on_time_p_value": ot_st["p_value"],
        "cancellations_by_arm": canc_df,
        "cancellation_p_value": float(canc_p),
        "refund_per_user_diff": ref_user_st["diff"],
        "refund_per_user_p_value": ref_user_st["p_value"],
        "night_buyers": n_night_buyers,
        "night_repeat_buyers": n_repeat_buyers,
    }


def compute_all_experiment_metrics(con: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    """Compute every Phase 3 experiment table and diagnostic from a cleaned DuckDB connection."""
    users = build_user_panel(con)
    fees = compute_fee_verification(con)
    randomisation = compute_randomisation_checks(users)
    main_effects = compute_main_effects(users, con)
    novelty = compute_novelty_analysis(users)
    spill_het = compute_spillover_and_heterogeneity(users)
    robustness = compute_robustness_checks(users)
    waiver_econ = compute_waiver_economics(users)
    threats = compute_threat_diagnostics(con, users)

    return {
        "users": users,
        "fees": fees,
        "randomisation": randomisation,
        "main_effects": main_effects,
        "novelty": novelty,
        "spillover": spill_het["spillover"],
        "by_city": spill_het["by_city"],
        "by_prior_frequency": spill_het["by_prior_frequency"],
        "robustness": robustness,
        "waiver_economics": waiver_econ,
        "threats": threats,
    }
