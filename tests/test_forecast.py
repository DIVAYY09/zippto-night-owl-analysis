"""Tests for Bonus Item 2 (28-day night demand forecast and backtest)."""

from __future__ import annotations

from datetime import date
from pathlib import Path
import sys

import duckdb
import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.dashboard import load_forecast_backtest, load_forecast_data
from src.forecast import (
    CITY_ORDER,
    HOLDOUT_DAYS,
    HORIZON_DAYS,
    MODEL_ETS,
    MODEL_SEASONAL_NAIVE,
    compute_night_forecast,
    fit_predict_seasonal_naive,
)
from src.pipeline import load_raw_tables, run_cleaning

DATA_DIR = REPO_ROOT / "data"
FORECAST_PARQUET = REPO_ROOT / "app" / "data" / "forecast.parquet"
BACKTEST_PARQUET = REPO_ROOT / "app" / "data" / "forecast_backtest.parquet"


@pytest.fixture(scope="module")
def forecast_result() -> dict[str, object]:
    con = duckdb.connect(":memory:")
    try:
        load_raw_tables(con, DATA_DIR)
        run_cleaning(con)
        return compute_night_forecast(con)
    finally:
        con.close()


def test_seasonal_naive_exact_on_synthetic_series() -> None:
    dates = pd.date_range("2026-01-01", periods=28, freq="D")
    # Weekly pattern [10, 20, 30, 40, 50, 60, 70] repeated with +5 shift per week
    vals = [10 * (i % 7 + 1) + 5 * (i // 7) for i in range(28)]
    s = pd.Series(vals, index=dates, dtype=float)

    pred = fit_predict_seasonal_naive(s, horizon=14)
    assert len(pred) == 14
    expected_cycle = s.iloc[-7:].to_numpy(dtype=float)
    np.testing.assert_allclose(pred["value"].to_numpy(), np.tile(expected_cycle, 2))
    assert pred["date"].iloc[0] == pd.Timestamp("2026-01-29")
    assert pred["date"].iloc[-1] == pd.Timestamp("2026-02-11")
    # Constant week-over-week diff of +5 -> sample SD of diffs = 0 -> exact zero width
    np.testing.assert_allclose(pred["lo95"].to_numpy(), pred["value"].to_numpy())
    np.testing.assert_allclose(pred["hi95"].to_numpy(), pred["value"].to_numpy())

    # With varying week-over-week diffs, week-2 interval must be sqrt(2) * week-1 width
    rng = np.random.default_rng(42)
    noisy = pd.Series(100.0 + rng.normal(0.0, 8.0, size=28), index=dates)
    pred_n = fit_predict_seasonal_naive(noisy, horizon=14)
    assert (pred_n["lo95"] <= pred_n["value"]).all()
    assert (pred_n["value"] <= pred_n["hi95"]).all()
    w1_half = float(pred_n["hi95"].iloc[0] - pred_n["value"].iloc[0])
    w2_half = float(pred_n["hi95"].iloc[7] - pred_n["value"].iloc[7])
    assert w2_half == pytest.approx(w1_half * np.sqrt(2.0), rel=1e-9)


def test_holdout_dates_horizon_intervals_and_model_selection(
    forecast_result: dict[str, object],
) -> None:
    assert forecast_result["holdout_days"] == HOLDOUT_DAYS == 14
    assert forecast_result["horizon_days"] == HORIZON_DAYS == 28
    assert forecast_result["train_start"] == date(2026, 9, 28)
    assert forecast_result["train_end"] == date(2026, 11, 8)
    assert forecast_result["holdout_start"] == date(2026, 11, 9)
    assert forecast_result["holdout_end"] == date(2026, 11, 22)
    assert forecast_result["forecast_start"] == date(2026, 11, 23)
    assert forecast_result["forecast_end"] == date(2026, 12, 20)

    bt = forecast_result["backtest_df"]
    pooled = bt[bt["city"] == "All cities"].set_index("model")
    sn_mae = float(pooled.loc[MODEL_SEASONAL_NAIVE, "mae"])
    ets_mae = float(pooled.loc[MODEL_ETS, "mae"])
    expected_winner = MODEL_SEASONAL_NAIVE if sn_mae <= ets_mae else MODEL_ETS
    assert forecast_result["selected_model"] == expected_winner
    assert bool(pooled.loc[expected_winner, "is_selected"]) is True
    other = MODEL_ETS if expected_winner == MODEL_SEASONAL_NAIVE else MODEL_SEASONAL_NAIVE
    assert bool(pooled.loc[other, "is_selected"]) is False

    fc_df = forecast_result["forecast_df"]
    for city in CITY_ORDER:
        sub = fc_df[fc_df["city"] == city]
        act = sub[sub["kind"] == "actual"]
        fc = sub[sub["kind"] == "forecast"]
        assert len(act) == 56
        assert len(fc) == 28
        assert fc["date"].min() == date(2026, 11, 23)
        assert fc["date"].max() == date(2026, 12, 20)
        assert (fc["lo95"] >= 0.0).all()
        assert (fc["lo95"] <= fc["value"]).all()
        assert (fc["value"] <= fc["hi95"]).all()
        assert (fc["model"] == expected_winner).all()


def test_precomputed_parquets_match_pipeline(
    forecast_result: dict[str, object],
) -> None:
    assert FORECAST_PARQUET.exists()
    assert BACKTEST_PARQUET.exists()

    pq_fc = load_forecast_data(FORECAST_PARQUET)
    pq_bt = load_forecast_backtest(BACKTEST_PARQUET)

    expected_fc = forecast_result["forecast_df"].sort_values(["city", "date"]).reset_index(drop=True)
    pq_fc_sorted = pq_fc.sort_values(["city", "date"]).reset_index(drop=True)
    assert len(pq_fc_sorted) == len(expected_fc) == 4 * (56 + 28)
    np.testing.assert_allclose(
        pq_fc_sorted["value"].to_numpy(dtype=float),
        expected_fc["value"].to_numpy(dtype=float),
        rtol=1e-9,
        atol=1e-9,
    )

    expected_bt = forecast_result["backtest_df"].reset_index(drop=True)
    assert len(pq_bt) == len(expected_bt) == 10
    np.testing.assert_allclose(
        pq_bt["mae"].to_numpy(dtype=float),
        expected_bt["mae"].to_numpy(dtype=float),
        rtol=1e-9,
        atol=1e-9,
    )
