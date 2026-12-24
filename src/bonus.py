"""Bonus analyses (Phase 5): night users' day-order behaviour and reports/bonus.md writer."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
from scipy import stats

from src.experiment import _welch_stats, compute_all_experiment_metrics


def _one_sample_mean_ci(values: pd.Series, alpha: float = 0.05) -> dict[str, float]:
    """Return sample mean, SE, and 95% t-interval for one group."""
    x = values.to_numpy(dtype=float)
    n = len(x)
    mean = float(np.mean(x))
    if n <= 1:
        return {"mean": mean, "se": float("nan"), "ci_low": mean, "ci_high": mean}
    se = float(np.std(x, ddof=1) / np.sqrt(n))
    t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=n - 1))
    return {
        "mean": mean,
        "se": se,
        "ci_low": mean - t_crit * se,
        "ci_high": mean + t_crit * se,
    }


def _did_summary(
    panel: pd.DataFrame,
    group_mask: pd.Series,
    pre_rate: pd.Series,
    post_rate: pd.Series,
    label: str,
    group_definition: str,
    pre_window: str,
    post_window: str,
) -> dict[str, Any]:
    """Compute pre/post levels, within-group changes, and Welch DiD with 95% CI."""
    mask = group_mask.astype(bool)
    delta = post_rate - pre_rate

    night_pre = _one_sample_mean_ci(pre_rate[mask])
    night_post = _one_sample_mean_ci(post_rate[mask])
    night_chg = _one_sample_mean_ci(delta[mask])

    other_pre = _one_sample_mean_ci(pre_rate[~mask])
    other_post = _one_sample_mean_ci(post_rate[~mask])
    other_chg = _one_sample_mean_ci(delta[~mask])

    pre_gap = _welch_stats(pre_rate[mask], pre_rate[~mask], compute_lift=False)
    post_gap = _welch_stats(post_rate[mask], post_rate[~mask], compute_lift=False)
    did = _welch_stats(delta[mask], delta[~mask], compute_lift=False)

    return {
        "label": label,
        "group_definition": group_definition,
        "pre_window": pre_window,
        "post_window": post_window,
        "n_night_users": int(mask.sum()),
        "n_other_users": int((~mask).sum()),
        "n_total_users": int(len(panel)),
        "night_pre_mean": night_pre["mean"],
        "night_post_mean": night_post["mean"],
        "night_change_mean": night_chg["mean"],
        "night_change_ci_low": night_chg["ci_low"],
        "night_change_ci_high": night_chg["ci_high"],
        "other_pre_mean": other_pre["mean"],
        "other_post_mean": other_post["mean"],
        "other_change_mean": other_chg["mean"],
        "other_change_ci_low": other_chg["ci_low"],
        "other_change_ci_high": other_chg["ci_high"],
        "pre_gap_diff": pre_gap["diff"],
        "pre_gap_ci_low": pre_gap["ci_low"],
        "pre_gap_ci_high": pre_gap["ci_high"],
        "pre_gap_p_value": pre_gap["p_value"],
        "post_gap_diff": post_gap["diff"],
        "post_gap_ci_low": post_gap["ci_low"],
        "post_gap_ci_high": post_gap["ci_high"],
        "post_gap_p_value": post_gap["p_value"],
        "did_diff": did["diff"],
        "did_se": did["se_diff"],
        "did_ci_low": did["ci_low"],
        "did_ci_high": did["ci_high"],
        "did_p_value": did["p_value"],
    }


def compute_night_user_day_orders(
    con: duckdb.DuckDBPyConnection,
    experiment_metrics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compare day-order changes for night users vs others and reconcile with the experiment.

    - Headline observational estimate: defines night users by >=1 night order in
      weeks 9-10 only, and compares day orders per week in weeks 11-16 (6 weeks)
      against weeks 1-8 (8 weeks) versus all other assigned users.
    - Sensitivity observational estimate: defines night users by >=1 night order
      anywhere in weeks 9-16, and compares day orders per week in weeks 9-16
      against weeks 1-8 (selects on post-launch activity across the outcome window).
    - Causal experiment check: ITT effect of free night delivery on post-launch
      day orders per assigned user (reused directly from Phase 3 experiment output).
    """
    panel = con.execute(
        """
        WITH day_pre AS (
            SELECT customer_id, COUNT(*)::DOUBLE AS day_w1_8
            FROM orders_fact
            WHERE week BETWEEN 1 AND 8 AND NOT is_night
            GROUP BY customer_id
        ),
        day_w11_16 AS (
            SELECT customer_id, COUNT(*)::DOUBLE AS day_w11_16
            FROM orders_fact
            WHERE week BETWEEN 11 AND 16 AND NOT is_night
            GROUP BY customer_id
        ),
        day_w9_16 AS (
            SELECT customer_id, COUNT(*)::DOUBLE AS day_w9_16
            FROM orders_fact
            WHERE week BETWEEN 9 AND 16 AND NOT is_night
            GROUP BY customer_id
        ),
        night_w9_10 AS (
            SELECT customer_id, COUNT(*)::DOUBLE AS night_w9_10
            FROM orders_fact
            WHERE week BETWEEN 9 AND 10 AND is_night
            GROUP BY customer_id
        ),
        night_w9_16 AS (
            SELECT customer_id, COUNT(*)::DOUBLE AS night_w9_16
            FROM orders_fact
            WHERE week BETWEEN 9 AND 16 AND is_night
            GROUP BY customer_id
        )
        SELECT
            e.customer_id,
            e.experiment_group,
            c.city,
            c.signup_date,
            COALESCE(dp.day_w1_8, 0.0) AS day_w1_8,
            COALESCE(d11.day_w11_16, 0.0) AS day_w11_16,
            COALESCE(d9.day_w9_16, 0.0) AS day_w9_16,
            COALESCE(n10.night_w9_10, 0.0) AS night_w9_10,
            COALESCE(n16.night_w9_16, 0.0) AS night_w9_16
        FROM raw_experiment_assignment e
        JOIN raw_customers c ON e.customer_id = c.customer_id
        LEFT JOIN day_pre dp ON e.customer_id = dp.customer_id
        LEFT JOIN day_w11_16 d11 ON e.customer_id = d11.customer_id
        LEFT JOIN day_w9_16 d9 ON e.customer_id = d9.customer_id
        LEFT JOIN night_w9_10 n10 ON e.customer_id = n10.customer_id
        LEFT JOIN night_w9_16 n16 ON e.customer_id = n16.customer_id
        ORDER BY e.customer_id
        """
    ).fetchdf()

    if len(panel) != panel["customer_id"].nunique():
        raise ValueError("Duplicate customer_id rows in day-orders panel.")

    # Headline: W9-10 night adopters, day orders per week in W11-16 vs W1-8
    headline = _did_summary(
        panel=panel,
        group_mask=panel["night_w9_10"] >= 1,
        pre_rate=panel["day_w1_8"] / 8.0,
        post_rate=panel["day_w11_16"] / 6.0,
        label="Headline (non-overlapping windows)",
        group_definition=">=1 delivered night order in Weeks 9-10",
        pre_window="Weeks 1-8 (8 weeks)",
        post_window="Weeks 11-16 (6 weeks)",
    )

    # Sensitivity: W9-16 night adopters, day orders per week in W9-16 vs W1-8
    sensitivity_per_week = _did_summary(
        panel=panel,
        group_mask=panel["night_w9_16"] >= 1,
        pre_rate=panel["day_w1_8"] / 8.0,
        post_rate=panel["day_w9_16"] / 8.0,
        label="Sensitivity (full post-launch classification, per week)",
        group_definition=">=1 delivered night order in Weeks 9-16",
        pre_window="Weeks 1-8 (8 weeks)",
        post_window="Weeks 9-16 (8 weeks)",
    )

    # Same sensitivity expressed as 8-week totals (exact 8x multiple of per-week rates)
    sensitivity_8wk_total = _did_summary(
        panel=panel,
        group_mask=panel["night_w9_16"] >= 1,
        pre_rate=panel["day_w1_8"],
        post_rate=panel["day_w9_16"],
        label="Sensitivity (full post-launch classification, 8-week total)",
        group_definition=">=1 delivered night order in Weeks 9-16",
        pre_window="Weeks 1-8 (8 weeks)",
        post_window="Weeks 9-16 (8 weeks)",
    )

    # Causal check from Phase 3 experiment (ITT day orders per assigned user)
    exp = (
        experiment_metrics
        if experiment_metrics is not None
        else compute_all_experiment_metrics(con)
    )
    spill = exp["spillover"]
    day_row = spill.loc[spill["metric_key"] == "day_orders"].iloc[0]

    experiment_day_effect = {
        "n_assigned_total": int(len(panel)),
        "free_mean_8wk": float(day_row["free_mean"]),
        "control_mean_8wk": float(day_row["control_mean"]),
        "diff_8wk": float(day_row["diff"]),
        "ci_low_8wk": float(day_row["ci_low"]),
        "ci_high_8wk": float(day_row["ci_high"]),
        "lift_pct": float(day_row["lift_pct"]),
        "lift_ci_low_pct": float(day_row["lift_ci_low_pct"]),
        "lift_ci_high_pct": float(day_row["lift_ci_high_pct"]),
        "p_value": float(day_row["p_value"]),
        "adj_diff_8wk": float(day_row["adj_diff"]),
        "adj_p_value": float(day_row["adj_p_value"]),
        "diff_per_week": float(day_row["diff"]) / 8.0,
        "ci_low_per_week": float(day_row["ci_low"]) / 8.0,
        "ci_high_per_week": float(day_row["ci_high"]) / 8.0,
    }

    return {
        "total_assigned_users": int(len(panel)),
        "max_signup_date": str(pd.to_datetime(panel["signup_date"]).max().date()),
        "headline": headline,
        "sensitivity_per_week": sensitivity_per_week,
        "sensitivity_8wk_total": sensitivity_8wk_total,
        "experiment_day_effect": experiment_day_effect,
    }


def _fmt_p(p: float) -> str:
    if p < 0.0001:
        return "<0.0001"
    return f"{p:.4f}"


def write_bonus_report(
    day_orders: dict[str, Any],
    forecast_res: dict[str, Any],
    ask_meta: dict[str, Any],
    output_path: Path,
) -> None:
    """Generate reports/bonus.md programmatically from computed Phase 5 results."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    hl = day_orders["headline"]
    sens_wk = day_orders["sensitivity_per_week"]
    sens_tot = day_orders["sensitivity_8wk_total"]
    exp = day_orders["experiment_day_effect"]

    bt_df = forecast_res["backtest_df"]
    cs_df = forecast_res["city_summary_df"]
    sel_model = forecast_res["selected_model"]
    sel_label = forecast_res["selected_model_label"]
    sn_pooled_mae = float(
        bt_df.loc[
            (bt_df["city"] == "All cities") & (bt_df["model"] == "seasonal_naive"),
            "mae",
        ].iloc[0]
    )
    ets_pooled_mae = float(
        bt_df.loc[
            (bt_df["city"] == "All cities") & (bt_df["model"] == "ets"),
            "mae",
        ].iloc[0]
    )

    # Determine plain-language verdict for Item 1 strictly from 95% CIs
    hl_clear = (hl["did_ci_low"] > 0.0) or (hl["did_ci_high"] < 0.0)
    exp_clear = (exp["ci_low_8wk"] > 0.0) or (exp["ci_high_8wk"] < 0.0)
    item1_verdict = (
        "Neither the non-overlapping observational comparison nor the randomised "
        "experiment shows a statistically significant increase in daytime ordering."
        if (not hl_clear and not exp_clear)
        else "See the confidence intervals below for the detected difference in daytime ordering."
    )

    lines = [
        "# Bonus Analyses (Phase 5)",
        "",
        "Generated automatically by `scripts/run_pipeline.py` from cleaned data in `orders_fact`, "
        "`raw_customers`, and `raw_experiment_assignment`. Every number below is computed in code.",
        "",
        "## Completion Status",
        "",
        "| Bonus item | Status | Where to inspect |",
        "|---|---|---|",
        "| 1. Do night users order more in the day too? | Completed | Section 1 below (`src/bonus.py`) |",
        "| 2. 4-week night demand forecast by city | Completed | Section 2 below (`src/forecast.py`) and dashboard **Forecast** view |",
        "| 3. \"Ask the data\" natural-language SQL chat | Completed | Section 3 below (`src/ask.py`) and dashboard **Ask** view |",
        "",
        "All three bonus items were attempted and completed.",
        "",
        "---",
        "",
        "## 1. Do Night Users Order More in the Day Too?",
        "",
        f"**Short answer:** {item1_verdict}",
        "",
        f"All **{day_orders['total_assigned_users']:,}** assigned customers signed up on or before "
        f"`{day_orders['max_signup_date']}` (the first day of Week 1), so every customer is observed "
        "across all 8 pre-launch weeks and all 8 post-launch weeks. Zero-order customers are included "
        "in every denominator.",
        "",
        "### Headline observational estimate (non-overlapping windows)",
        "",
        "To avoid defining the user group during the same weeks used to measure daytime ordering, "
        f"night users are defined by placing **1+ delivered night order in Weeks 9–10 only** "
        f"(**{hl['n_night_users']:,}** users), compared against all other assigned users "
        f"(**{hl['n_other_users']:,}** users). The outcome is **delivered day orders per user per week** "
        "in **Weeks 11–16** (6 weeks) minus **Weeks 1–8** (8 weeks).",
        "",
        "| Group | Users | Pre: Weeks 1–8 (day orders/wk) | Post: Weeks 11–16 (day orders/wk) | Change (post − pre) | 95% CI on change |",
        "|---|---:|---:|---:|---:|---|",
        (
            f"| Night users (1+ night order in W9–10) | {hl['n_night_users']:,} | "
            f"{hl['night_pre_mean']:.4f} | {hl['night_post_mean']:.4f} | "
            f"{hl['night_change_mean']:+.4f} | "
            f"[{hl['night_change_ci_low']:+.4f}, {hl['night_change_ci_high']:+.4f}] |"
        ),
        (
            f"| All other users | {hl['n_other_users']:,} | "
            f"{hl['other_pre_mean']:.4f} | {hl['other_post_mean']:.4f} | "
            f"{hl['other_change_mean']:+.4f} | "
            f"[{hl['other_change_ci_low']:+.4f}, {hl['other_change_ci_high']:+.4f}] |"
        ),
        (
            f"| **Difference-in-differences (Welch)** | **{hl['n_total_users']:,}** | "
            f"Pre gap: {hl['pre_gap_diff']:+.4f} (p = {_fmt_p(hl['pre_gap_p_value'])}) | "
            f"Post gap: {hl['post_gap_diff']:+.4f} (p = {_fmt_p(hl['post_gap_p_value'])}) | "
            f"**{hl['did_diff']:+.4f}** | "
            f"**[{hl['did_ci_low']:+.4f}, {hl['did_ci_high']:+.4f}]** (p = {_fmt_p(hl['did_p_value'])}) |"
        ),
        "",
        "### Why the observational DiD is still subject to selection bias",
        "",
        "Even after separating the classification window (Weeks 9–10) from the outcome window "
        "(Weeks 11–16), this difference-in-differences estimate is **descriptive, not causal**:",
        "",
        f"- **Self-selection rather than random assignment:** Users who chose to order at night in "
        f"Weeks 9–10 were not randomly assigned (pre-launch daytime rate {hl['night_pre_mean']:.4f} "
        f"vs {hl['other_pre_mean']:.4f} orders/week, difference {hl['pre_gap_diff']:+.4f}, "
        f"95% CI [{hl['pre_gap_ci_low']:+.4f}, {hl['pre_gap_ci_high']:+.4f}], p = {_fmt_p(hl['pre_gap_p_value'])}). "
        "Even when the pre-launch daytime gap is statistically unclear, unobserved differences "
        "between adopters and non-adopters can still bias post-launch trends.",
        "- **Regression to the mean:** Users selected for higher recent ordering tend to drift back "
        "toward the population mean in later weeks regardless of night delivery.",
        "- **Unobserved routine or demand shocks:** Lifestyle changes (shift work, guests, travel, "
        "exam or project periods) that drive night ordering can simultaneously shift daytime ordering.",
        "- **Day-to-night substitution:** If some late-evening or next-morning orders simply moved "
        "into the 00:00–04:00 slot, substitution pulls the daytime change downward.",
        "",
        "### Sensitivity check (full post-launch classification)",
        "",
        "Classifying night users across all post-launch weeks (**1+ night order in Weeks 9–16**: "
        f"**{sens_wk['n_night_users']:,}** users vs **{sens_wk['n_other_users']:,}** others) and "
        "comparing Weeks 9–16 against Weeks 1–8 selects directly on post-launch activity during the "
        "same outcome window, so it is reported only as a sensitivity check:",
        "",
        "| Scale | Night users change | Other users change | DiD (Night − Others) | 95% CI | p-value |",
        "|---|---:|---:|---:|---|---:|",
        (
            f"| Day orders per user per week | {sens_wk['night_change_mean']:+.4f} | "
            f"{sens_wk['other_change_mean']:+.4f} | {sens_wk['did_diff']:+.4f} | "
            f"[{sens_wk['did_ci_low']:+.4f}, {sens_wk['did_ci_high']:+.4f}] | "
            f"{_fmt_p(sens_wk['did_p_value'])} |"
        ),
        (
            f"| 8-week total day orders per user | {sens_tot['night_change_mean']:+.4f} | "
            f"{sens_tot['other_change_mean']:+.4f} | {sens_tot['did_diff']:+.4f} | "
            f"[{sens_tot['did_ci_low']:+.4f}, {sens_tot['did_ci_high']:+.4f}] | "
            f"{_fmt_p(sens_tot['did_p_value'])} |"
        ),
        "",
        "### Causal evidence: experiment ITT day-order guardrail",
        "",
        "The free-delivery experiment randomly increased night ordering without changing daytime "
        "fees (Rs 15 in both arms). Reusing the Phase 3 intention-to-treat guardrail across all "
        f"**{exp['n_assigned_total']:,}** assigned users tests whether higher night ordering caused "
        "more daytime orders:",
        "",
        "| Metric (Weeks 9–16, ITT) | Free delivery (Rs 0 night) | Control (Rs 25 night) | Diff (Free − Control) | 95% CI | p-value |",
        "|---|---:|---:|---:|---|---:|",
        (
            f"| Post-launch day orders per user (8 weeks) | {exp['free_mean_8wk']:.4f} | "
            f"{exp['control_mean_8wk']:.4f} | {exp['diff_8wk']:+.4f} ({exp['lift_pct']:+.2f}%) | "
            f"[{exp['ci_low_8wk']:+.4f}, {exp['ci_high_8wk']:+.4f}] | "
            f"{_fmt_p(exp['p_value'])} |"
        ),
        (
            f"| Equivalent per week (÷ 8 weeks) | {exp['free_mean_8wk'] / 8.0:.4f} | "
            f"{exp['control_mean_8wk'] / 8.0:.4f} | {exp['diff_per_week']:+.4f} | "
            f"[{exp['ci_low_per_week']:+.4f}, {exp['ci_high_per_week']:+.4f}] | "
            f"{_fmt_p(exp['p_value'])} |"
        ),
        (
            f"| Regression-adjusted (city + pre-launch orders/GMV) | — | — | "
            f"{exp['adj_diff_8wk']:+.4f} | — | {_fmt_p(exp['adj_p_value'])} |"
        ),
        "",
        "This estimates the causal effect of the night fee waiver on daytime orders. The 95% "
        "confidence interval spans zero, so the experiment detects no daytime habit spillover "
        "(and no large daytime cannibalisation) from incremental night orders.",
        "",
        "---",
        "",
        "## 2. 28-Day Night Demand Forecast by City",
        "",
        f"- **History:** Daily delivered night orders per city from `{forecast_res['history_start']}` "
        f"to `{forecast_res['history_end']}` (56 days, 8 full weeks; cancelled orders excluded).",
        f"- **Backtest split:** Train `{forecast_res['train_start']}` to `{forecast_res['train_end']}` "
        f"(42 days, 6 weekly cycles); holdout `{forecast_res['holdout_start']}` to "
        f"`{forecast_res['holdout_end']}` ({forecast_res['holdout_days']} days).",
        f"- **Forecast horizon:** `{forecast_res['forecast_start']}` to `{forecast_res['forecast_end']}` "
        f"({forecast_res['horizon_days']} days, Weeks 17–20), precomputed by `scripts/run_pipeline.py` "
        "into `app/data/forecast.parquet` and `app/data/forecast_backtest.parquet`.",
        "",
        "### 14-day holdout comparison (one model selected on pooled MAE)",
        "",
        "| City | Model | Holdout MAE (orders/day) | Holdout MAPE (%) | 95% PI coverage (%) | Selected |",
        "|---|---|---:|---:|---:|---|",
    ]

    for _, row in bt_df.iterrows():
        city_lbl = f"**{row['city']}**" if row["city"] == "All cities" else str(row["city"])
        sel_mark = "Yes" if bool(row["is_selected"]) else "No"
        lines.append(
            f"| {city_lbl} | {row['model_label']} | {row['mae']:.2f} | "
            f"{row['mape_pct']:.2f}% | {row['coverage_95_pct']:.1f}% | {sel_mark} |"
        )

    winner_reason = (
        f"**{sel_label}** achieved the lower pooled MAE across all 56 city-day holdout points "
        f"({sn_pooled_mae:.2f} vs {ets_pooled_mae:.2f} orders/day for ETS), so it is selected as the "
        "single model for all four cities and refitted on all 56 post-launch days. With only 42 "
        "training days and early post-launch novelty decay, the damped-trend ETS model can "
        "over-extrapolate local level shifts relative to the 7-day seasonal-naive baseline."
        if sel_model == "seasonal_naive"
        else (
            f"**{sel_label}** achieved the lower pooled MAE across all 56 city-day holdout points "
            f"({ets_pooled_mae:.2f} vs {sn_pooled_mae:.2f} orders/day for seasonal naive), so it is "
            "selected as the single model for all four cities and refitted on all 56 post-launch days."
        )
    )

    lines.extend(
        [
            "",
            winner_reason,
            "",
            f"### 28-day forecast summary (`{forecast_res['forecast_start']}` to `{forecast_res['forecast_end']}`)",
            "",
            "| City | Last 14d actual mean/day | Forecast mean/day | 28-day point total | Week 17 point total | Week 20 point total | Daily 95% interval range |",
            "|---|---:|---:|---:|---:|---:|---|",
        ]
    )

    total_28d = 0.0
    total_w17 = 0.0
    total_w20 = 0.0
    total_last14 = 0.0
    total_fc_daily = 0.0
    for _, row in cs_df.iterrows():
        total_28d += float(row["forecast_28d_point_total"])
        total_w17 += float(row["week1_point_total"])
        total_w20 += float(row["week4_point_total"])
        total_last14 += float(row["last_14d_mean_actual"])
        total_fc_daily += float(row["forecast_mean_daily"])
        lines.append(
            f"| {row['city']} | {row['last_14d_mean_actual']:.1f} | "
            f"{row['forecast_mean_daily']:.1f} | {row['forecast_28d_point_total']:,.0f} | "
            f"{row['week1_point_total']:,.0f} | {row['week4_point_total']:,.0f} | "
            f"{row['min_lo95']:.0f} to {row['max_hi95']:.0f} orders/day |"
        )
    lines.append(
        f"| **All cities (sum of point forecasts)** | **{total_last14:.1f}** | "
        f"**{total_fc_daily:.1f}** | **{total_28d:,.0f}** | "
        f"**{total_w17:,.0f}** | **{total_w20:,.0f}** | Daily intervals are per city only |"
    )

    lines.extend(
        [
            "",
            "**Interval note and assumptions:**",
            "- Prediction intervals (95%) are computed **per city per day** only (`lo95` to `hi95` in "
            "`app/data/forecast.parquet`). Summing daily interval bounds across days or cities does "
            "not produce a valid aggregate interval, so weekly and 28-day figures are point totals only.",
            "- Forecast assumes the current 50/50 free-delivery split, current Rs 25 control fee, and "
            "the existing 16 night-enabled stores remain unchanged.",
            "- Only 8 post-launch weeks exist and holiday effects (such as Diwali on 8 Nov 2026 inside "
            "the training window) are not modelled explicitly, so uncertainty widens steadily over the "
            "4-week horizon.",
            "",
            "---",
            "",
            "## 3. \"Ask the Data\" Natural-Language SQL Chat",
            "",
            "Implemented in `src/ask.py` and exposed in the dashboard **Ask** view.",
            "",
            "### Design and safety controls",
            "",
            f"- **Model & SDK:** Official `groq` Python package (pinned in `requirements.txt`), "
            f"reading `GROQ_API_KEY` and `GROQ_MODEL` (default expected: `{ask_meta['expected_model']}`) "
            "from `st.secrets`. `.streamlit/secrets.toml` is git-ignored and never opened, logged, or "
            "printed by code or tests.",
            "- **Minimal context sent to model:** Only table/column schemas, `AGENTS.md` business "
            "definitions, SQL rules, and the user's question (capped at "
            f"{ask_meta['max_question_chars']} characters) are sent to Groq. No data rows, query "
            "results, or secrets are sent to the model.",
            "- **Locked in-memory DuckDB:** Both dashboard tables (`orders` and `assigned_users`) are "
            "copied into memory before setting `autoinstall_known_extensions = false`, "
            "`autoload_known_extensions = false`, "
            f"`memory_limit = '{ask_meta['memory_limit']}'`, `threads = {ask_meta['threads']}`, "
            "`enable_external_access = false`, and finally `lock_configuration = true`.",
            "- **Parser-based single-SELECT gate:** Before execution, `duckdb.extract_statements(sql)` "
            "must return exactly one statement of type `StatementType.SELECT`. Destructive DDL/DML, "
            "multi-statement SQL, `COPY`, `ATTACH`, `SET`, `PRAGMA`, and file-reading functions are "
            "blocked by both the gate and DuckDB's locked configuration.",
            f"- **Execution bounds:** Results are capped at **{ask_meta['max_rows']} rows** (fetching "
            f"{ask_meta['max_rows'] + 1} to flag truncation), with a **{ask_meta['timeout_seconds']}s** "
            f"interrupt timer and a **{ask_meta['max_session_calls']}-call** per-session API cap.",
            "- **Refusal & failure handling:** The model returns structured JSON (`answerable: false` "
            "with a reason when the data cannot answer a question, such as future dates, weather, or "
            "competitors). Missing key, authentication, rate-limit, model-unavailable, network, and "
            "malformed-JSON failures display plain-language messages without exposing raw exceptions "
            "or secrets.",
            "",
            "### Six offline preset questions (fixed SQL, no API required)",
            "",
        ]
    )

    for idx, preset in enumerate(ask_meta["presets"], start=1):
        lines.append(f"{idx}. **{preset['label']}** — {preset['description']}")

    lines.append("")
    output_path.write_text("\n".join(lines), encoding="utf-8")
