"""Tests for Bonus Item 1 (night users' day-order behaviour) and reports/bonus.md."""

from __future__ import annotations

from pathlib import Path
import sys

import duckdb
import numpy as np
import pandas as pd
import pytest
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.bonus import compute_night_user_day_orders
from src.experiment import compute_all_experiment_metrics
from src.pipeline import load_raw_tables, run_cleaning

DATA_DIR = REPO_ROOT / "data"
BONUS_MD = REPO_ROOT / "reports" / "bonus.md"


@pytest.fixture(scope="module")
def cleaned_con() -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(":memory:")
    load_raw_tables(con, DATA_DIR)
    run_cleaning(con)
    yield con
    con.close()


def _independent_pandas_did(
    orders_df: pd.DataFrame,
    assigned_df: pd.DataFrame,
    night_week_range: tuple[int, int],
    post_week_range: tuple[int, int],
    post_weeks_divisor: float,
) -> dict[str, float]:
    """Recompute DiD from scratch using pure pandas and SciPy."""
    users = assigned_df[["customer_id"]].copy()

    pre_day = (
        orders_df[(orders_df["week"].between(1, 8)) & (~orders_df["is_night"])]
        .groupby("customer_id")
        .size()
        .rename("day_pre")
    )
    post_day = (
        orders_df[
            (orders_df["week"].between(post_week_range[0], post_week_range[1]))
            & (~orders_df["is_night"])
        ]
        .groupby("customer_id")
        .size()
        .rename("day_post")
    )
    night_cnt = (
        orders_df[
            (orders_df["week"].between(night_week_range[0], night_week_range[1]))
            & (orders_df["is_night"])
        ]
        .groupby("customer_id")
        .size()
        .rename("night_cnt")
    )

    users = users.merge(pre_day, on="customer_id", how="left")
    users = users.merge(post_day, on="customer_id", how="left")
    users = users.merge(night_cnt, on="customer_id", how="left")
    users[["day_pre", "day_post", "night_cnt"]] = users[
        ["day_pre", "day_post", "night_cnt"]
    ].fillna(0.0)

    pre_rate = users["day_pre"] / 8.0
    post_rate = users["day_post"] / post_weeks_divisor
    delta = post_rate - pre_rate
    mask = users["night_cnt"] >= 1

    res = stats.ttest_ind(delta[mask], delta[~mask], equal_var=False)
    ci = res.confidence_interval(confidence_level=0.95)
    return {
        "n_night": int(mask.sum()),
        "n_other": int((~mask).sum()),
        "night_pre": float(pre_rate[mask].mean()),
        "night_post": float(post_rate[mask].mean()),
        "other_pre": float(pre_rate[~mask].mean()),
        "other_post": float(post_rate[~mask].mean()),
        "did_diff": float(delta[mask].mean() - delta[~mask].mean()),
        "did_ci_low": float(ci.low),
        "did_ci_high": float(ci.high),
        "did_p_value": float(res.pvalue),
    }


def test_day_orders_did_matches_independent_pandas_and_totals_42000(
    cleaned_con: duckdb.DuckDBPyConnection,
) -> None:
    exp_metrics = compute_all_experiment_metrics(cleaned_con)
    res = compute_night_user_day_orders(cleaned_con, experiment_metrics=exp_metrics)

    orders_df = cleaned_con.execute(
        "SELECT customer_id, week, is_night FROM orders_fact"
    ).fetchdf()
    assigned_df = cleaned_con.execute(
        "SELECT customer_id FROM raw_experiment_assignment"
    ).fetchdf()

    # Headline: W9-10 adopters, day orders/week in W11-16 vs W1-8
    hl = res["headline"]
    assert hl["n_night_users"] + hl["n_other_users"] == 42000
    assert hl["n_total_users"] == 42000

    ref_hl = _independent_pandas_did(orders_df, assigned_df, (9, 10), (11, 16), 6.0)
    assert hl["n_night_users"] == ref_hl["n_night"]
    assert hl["n_other_users"] == ref_hl["n_other"]
    assert hl["night_pre_mean"] == pytest.approx(ref_hl["night_pre"], abs=1e-12)
    assert hl["night_post_mean"] == pytest.approx(ref_hl["night_post"], abs=1e-12)
    assert hl["other_pre_mean"] == pytest.approx(ref_hl["other_pre"], abs=1e-12)
    assert hl["other_post_mean"] == pytest.approx(ref_hl["other_post"], abs=1e-12)
    assert hl["did_diff"] == pytest.approx(ref_hl["did_diff"], abs=1e-12)
    assert hl["did_ci_low"] == pytest.approx(ref_hl["did_ci_low"], abs=1e-12)
    assert hl["did_ci_high"] == pytest.approx(ref_hl["did_ci_high"], abs=1e-12)
    assert hl["did_p_value"] == pytest.approx(ref_hl["did_p_value"], abs=1e-12)

    # Sensitivity: W9-16 adopters, day orders/week in W9-16 vs W1-8
    sens = res["sensitivity_per_week"]
    assert sens["n_night_users"] + sens["n_other_users"] == 42000
    ref_sens = _independent_pandas_did(orders_df, assigned_df, (9, 16), (9, 16), 8.0)
    assert sens["n_night_users"] == ref_sens["n_night"]
    assert sens["did_diff"] == pytest.approx(ref_sens["did_diff"], abs=1e-12)
    assert sens["did_ci_low"] == pytest.approx(ref_sens["did_ci_low"], abs=1e-12)
    assert sens["did_ci_high"] == pytest.approx(ref_sens["did_ci_high"], abs=1e-12)
    assert sens["did_p_value"] == pytest.approx(ref_sens["did_p_value"], abs=1e-12)

    # 8-week total sensitivity is exactly 8x per-week sensitivity
    sens_tot = res["sensitivity_8wk_total"]
    assert sens_tot["did_diff"] == pytest.approx(8.0 * sens["did_diff"], abs=1e-12)


def test_experiment_day_effect_reconciles_phase3_spillover(
    cleaned_con: duckdb.DuckDBPyConnection,
) -> None:
    exp_metrics = compute_all_experiment_metrics(cleaned_con)
    res = compute_night_user_day_orders(cleaned_con, experiment_metrics=exp_metrics)

    spill = exp_metrics["spillover"]
    day_row = spill.loc[spill["metric_key"] == "day_orders"].iloc[0]
    got = res["experiment_day_effect"]

    assert got["n_assigned_total"] == 42000
    assert got["free_mean_8wk"] == pytest.approx(float(day_row["free_mean"]), abs=1e-12)
    assert got["control_mean_8wk"] == pytest.approx(float(day_row["control_mean"]), abs=1e-12)
    assert got["diff_8wk"] == pytest.approx(float(day_row["diff"]), abs=1e-12)
    assert got["ci_low_8wk"] == pytest.approx(float(day_row["ci_low"]), abs=1e-12)
    assert got["ci_high_8wk"] == pytest.approx(float(day_row["ci_high"]), abs=1e-12)
    assert got["p_value"] == pytest.approx(float(day_row["p_value"]), abs=1e-12)
    assert got["adj_diff_8wk"] == pytest.approx(float(day_row["adj_diff"]), abs=1e-12)
    assert got["adj_p_value"] == pytest.approx(float(day_row["adj_p_value"]), abs=1e-12)


def test_bonus_report_structure_and_no_iv_ratio() -> None:
    assert BONUS_MD.exists(), "reports/bonus.md missing; run scripts/run_pipeline.py first."
    text = BONUS_MD.read_text(encoding="utf-8")
    assert "All three bonus items were attempted and completed." in text
    assert "Weeks 9–10" in text
    assert "Weeks 11–16" in text
    assert "selection bias" in text.lower()
    assert "selects directly on post-launch activity" in text.lower()
    assert "2026-11-23" in text and "2026-12-20" in text
    assert "Ask the Data" in text
    # Verify IV ratio was dropped as requested
    assert "iv-style" not in text.lower()
    assert "wald ratio" not in text.lower()
