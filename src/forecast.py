"""28-day night-order demand forecast by city (Bonus Item 2).

Compares a 7-day seasonal-naive baseline against a statsmodels damped-trend
additive ETS model on a 14-day holdout across all four cities, selects one model
using pooled holdout MAE, refits on all post-launch history, and exports compact
Parquet files for the Streamlit dashboard.
"""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path
from typing import Any
import warnings

import duckdb
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.tsa.exponential_smoothing.ets import ETSModel

CITY_ORDER = ["Bengaluru", "Mumbai", "Gurugram", "Hyderabad"]
HOLDOUT_DAYS = 14
HORIZON_DAYS = 28
SEASONAL_PERIOD = 7
ALPHA_95 = 0.05

MODEL_SEASONAL_NAIVE = "seasonal_naive"
MODEL_ETS = "ets"
MODEL_LABELS = {
    MODEL_SEASONAL_NAIVE: "Seasonal naive (7-day)",
    MODEL_ETS: "ETS (damped trend, 7-day seasonal)",
}


def _sql_path(path: Path) -> str:
    """Return a forward-slash path string safe for DuckDB SQL literals."""
    return str(path.resolve()).replace("\\", "/").replace("'", "''")


def extract_daily_night_orders(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Extract a complete daily panel of post-launch delivered night orders by city."""
    raw = con.execute(
        """
        SELECT
            city,
            order_date,
            COUNT(*)::DOUBLE AS night_orders
        FROM orders_fact
        WHERE since_launch AND is_night
        GROUP BY city, order_date
        ORDER BY city, order_date
        """
    ).fetchdf()

    if raw.empty:
        raise ValueError("No post-launch delivered night orders found in orders_fact.")

    bounds = con.execute(
        """
        SELECT
            MIN(order_date) FILTER (WHERE since_launch) AS start_date,
            MAX(order_date) AS end_date
        FROM orders_fact
        """
    ).fetchone()
    start_dt = pd.Timestamp(bounds[0])
    end_dt = pd.Timestamp(bounds[1])
    full_dates = pd.date_range(start=start_dt, end=end_dt, freq="D")

    raw["order_date"] = pd.to_datetime(raw["order_date"])
    cities_present = [c for c in CITY_ORDER if c in set(raw["city"].unique())]
    if not cities_present:
        cities_present = sorted(raw["city"].unique().tolist())

    frames: list[pd.DataFrame] = []
    for city in cities_present:
        sub = (
            raw.loc[raw["city"] == city, ["order_date", "night_orders"]]
            .set_index("order_date")
            .reindex(full_dates, fill_value=0.0)
            .rename_axis("order_date")
            .reset_index()
        )
        sub["city"] = city
        frames.append(sub[["city", "order_date", "night_orders"]])

    return pd.concat(frames, ignore_index=True)


def fit_predict_seasonal_naive(
    series: pd.Series,
    horizon: int,
    alpha: float = ALPHA_95,
    seasonal_period: int = SEASONAL_PERIOD,
) -> pd.DataFrame:
    """Forecast daily counts using the last observed seasonal cycle.

    Prediction intervals follow the standard seasonal-naive variance formula
    sigma * sqrt(k), where sigma is the sample SD of in-sample seasonal
    differences y_t - y_{t-m} and k = floor((h - 1) / m) + 1 is the number of
    complete seasonal cycles ahead.
    """
    if len(series) < 2 * seasonal_period:
        raise ValueError(
            f"Need at least {2 * seasonal_period} observations for seasonal naive, "
            f"got {len(series)}."
        )

    s = series.astype(float).asfreq("D")
    last_cycle = s.iloc[-seasonal_period:].to_numpy(dtype=float)
    yhat = np.array(
        [last_cycle[(h - 1) % seasonal_period] for h in range(1, horizon + 1)],
        dtype=float,
    )

    diffs = s.diff(seasonal_period).dropna().to_numpy(dtype=float)
    sigma = float(np.std(diffs, ddof=1)) if len(diffs) > 1 else 0.0
    z = float(stats.norm.ppf(1.0 - alpha / 2.0))
    k_cycles = np.array(
        [((h - 1) // seasonal_period) + 1 for h in range(1, horizon + 1)],
        dtype=float,
    )
    half_width = z * sigma * np.sqrt(k_cycles)

    forecast_dates = pd.date_range(
        start=s.index[-1] + timedelta(days=1), periods=horizon, freq="D"
    )
    yhat_clipped = np.maximum(0.0, yhat)
    lo = np.maximum(0.0, yhat_clipped - half_width)
    hi = np.maximum(yhat_clipped, yhat_clipped + half_width)

    return pd.DataFrame(
        {
            "date": forecast_dates,
            "value": yhat_clipped,
            "lo95": lo,
            "hi95": hi,
        }
    )


def fit_predict_ets(
    series: pd.Series,
    horizon: int,
    alpha: float = ALPHA_95,
    seasonal_period: int = SEASONAL_PERIOD,
) -> pd.DataFrame:
    """Fit additive ETS with damped trend and weekly seasonality via MLE."""
    if len(series) < 2 * seasonal_period:
        raise ValueError(
            f"Need at least {2 * seasonal_period} observations for ETS, got {len(series)}."
        )

    s = series.astype(float).asfreq("D")
    forecast_dates = pd.date_range(
        start=s.index[-1] + timedelta(days=1), periods=horizon, freq="D"
    )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = ETSModel(
            s,
            error="add",
            trend="add",
            damped_trend=True,
            seasonal="add",
            seasonal_periods=seasonal_period,
        )
        fit = model.fit(disp=False)
        pred_summary = fit.get_prediction(
            start=forecast_dates[0], end=forecast_dates[-1]
        ).summary_frame(alpha=alpha)

    yhat = np.maximum(0.0, pred_summary["mean"].to_numpy(dtype=float))
    lo = np.maximum(0.0, np.minimum(yhat, pred_summary["pi_lower"].to_numpy(dtype=float)))
    hi = np.maximum(yhat, pred_summary["pi_upper"].to_numpy(dtype=float))

    return pd.DataFrame(
        {
            "date": forecast_dates,
            "value": yhat,
            "lo95": lo,
            "hi95": hi,
        }
    )


def _predict_by_model(
    model_name: str, series: pd.Series, horizon: int
) -> pd.DataFrame:
    if model_name == MODEL_SEASONAL_NAIVE:
        return fit_predict_seasonal_naive(series, horizon)
    if model_name == MODEL_ETS:
        return fit_predict_ets(series, horizon)
    raise ValueError(f"Unknown forecast model: {model_name}")


def _eval_errors(
    actual: np.ndarray, pred: np.ndarray, lo: np.ndarray, hi: np.ndarray
) -> dict[str, float]:
    abs_err = np.abs(actual - pred)
    mae = float(np.mean(abs_err))
    pos_mask = actual > 0
    mape_pct = (
        float(np.mean(abs_err[pos_mask] / actual[pos_mask]) * 100.0)
        if np.any(pos_mask)
        else float("nan")
    )
    coverage_pct = float(np.mean((actual >= lo) & (actual <= hi)) * 100.0)
    return {"mae": mae, "mape_pct": mape_pct, "coverage_95_pct": coverage_pct}


def compute_night_forecast(
    con: duckdb.DuckDBPyConnection,
    holdout_days: int = HOLDOUT_DAYS,
    horizon_days: int = HORIZON_DAYS,
) -> dict[str, Any]:
    """Run 14-day holdout backtest, pick best model on pooled MAE, and refit for 28 days."""
    daily_df = extract_daily_night_orders(con)
    cities = [c for c in CITY_ORDER if c in set(daily_df["city"].unique())]

    backtest_rows: list[dict[str, Any]] = []
    holdout_detail_frames: list[pd.DataFrame] = []
    pooled_eval: dict[str, dict[str, list[float]]] = {
        m: {"actual": [], "pred": [], "lo": [], "hi": []}
        for m in [MODEL_SEASONAL_NAIVE, MODEL_ETS]
    }

    series_by_city: dict[str, pd.Series] = {}
    train_start = train_end = holdout_start = holdout_end = None

    for city in cities:
        s = (
            daily_df.loc[daily_df["city"] == city, ["order_date", "night_orders"]]
            .set_index("order_date")["night_orders"]
            .asfreq("D")
        )
        if len(s) < holdout_days + 2 * SEASONAL_PERIOD:
            raise ValueError(
                f"City {city} has only {len(s)} days; need at least "
                f"{holdout_days + 2 * SEASONAL_PERIOD}."
            )
        series_by_city[city] = s
        train = s.iloc[:-holdout_days]
        test = s.iloc[-holdout_days:]

        train_start = train.index[0].date()
        train_end = train.index[-1].date()
        holdout_start = test.index[0].date()
        holdout_end = test.index[-1].date()
        actual_vals = test.to_numpy(dtype=float)

        for model_name in [MODEL_SEASONAL_NAIVE, MODEL_ETS]:
            pred_df = _predict_by_model(model_name, train, holdout_days)
            pred_vals = pred_df["value"].to_numpy(dtype=float)
            lo_vals = pred_df["lo95"].to_numpy(dtype=float)
            hi_vals = pred_df["hi95"].to_numpy(dtype=float)

            metrics = _eval_errors(actual_vals, pred_vals, lo_vals, hi_vals)
            backtest_rows.append(
                {
                    "city": city,
                    "model": model_name,
                    "model_label": MODEL_LABELS[model_name],
                    "train_start": train_start,
                    "train_end": train_end,
                    "holdout_start": holdout_start,
                    "holdout_end": holdout_end,
                    "holdout_days": int(holdout_days),
                    "mae": metrics["mae"],
                    "mape_pct": metrics["mape_pct"],
                    "coverage_95_pct": metrics["coverage_95_pct"],
                }
            )
            pooled_eval[model_name]["actual"].extend(actual_vals.tolist())
            pooled_eval[model_name]["pred"].extend(pred_vals.tolist())
            pooled_eval[model_name]["lo"].extend(lo_vals.tolist())
            pooled_eval[model_name]["hi"].extend(hi_vals.tolist())

            detail = pred_df.copy()
            detail["city"] = city
            detail["model"] = model_name
            detail["actual"] = actual_vals
            holdout_detail_frames.append(detail)

    # Pooled holdout metrics across all cities (tie goes to simpler baseline)
    pooled_maes: dict[str, float] = {}
    for model_name in [MODEL_SEASONAL_NAIVE, MODEL_ETS]:
        pe = pooled_eval[model_name]
        metrics = _eval_errors(
            np.asarray(pe["actual"], dtype=float),
            np.asarray(pe["pred"], dtype=float),
            np.asarray(pe["lo"], dtype=float),
            np.asarray(pe["hi"], dtype=float),
        )
        pooled_maes[model_name] = metrics["mae"]
        backtest_rows.append(
            {
                "city": "All cities",
                "model": model_name,
                "model_label": MODEL_LABELS[model_name],
                "train_start": train_start,
                "train_end": train_end,
                "holdout_start": holdout_start,
                "holdout_end": holdout_end,
                "holdout_days": int(holdout_days),
                "mae": metrics["mae"],
                "mape_pct": metrics["mape_pct"],
                "coverage_95_pct": metrics["coverage_95_pct"],
            }
        )

    selected_model = (
        MODEL_SEASONAL_NAIVE
        if pooled_maes[MODEL_SEASONAL_NAIVE] <= pooled_maes[MODEL_ETS]
        else MODEL_ETS
    )

    backtest_df = pd.DataFrame(backtest_rows)
    backtest_df["is_selected"] = backtest_df["model"] == selected_model
    backtest_df = backtest_df[
        [
            "city",
            "model",
            "model_label",
            "is_selected",
            "train_start",
            "train_end",
            "holdout_start",
            "holdout_end",
            "holdout_days",
            "mae",
            "mape_pct",
            "coverage_95_pct",
        ]
    ]

    # Refit selected model on all history per city and forecast next horizon_days
    forecast_frames: list[pd.DataFrame] = []
    city_summary_rows: list[dict[str, Any]] = []
    forecast_start = forecast_end = None

    for city in cities:
        s = series_by_city[city]
        actual_part = pd.DataFrame(
            {
                "city": city,
                "date": s.index.date,
                "kind": "actual",
                "value": s.to_numpy(dtype=float),
                "lo95": np.nan,
                "hi95": np.nan,
                "model": selected_model,
            }
        )
        pred_full = _predict_by_model(selected_model, s, horizon_days)
        forecast_start = pred_full["date"].iloc[0].date()
        forecast_end = pred_full["date"].iloc[-1].date()

        forecast_part = pd.DataFrame(
            {
                "city": city,
                "date": pred_full["date"].dt.date,
                "kind": "forecast",
                "value": pred_full["value"].to_numpy(dtype=float),
                "lo95": pred_full["lo95"].to_numpy(dtype=float),
                "hi95": pred_full["hi95"].to_numpy(dtype=float),
                "model": selected_model,
            }
        )
        forecast_frames.extend([actual_part, forecast_part])

        vals = forecast_part["value"].to_numpy(dtype=float)
        city_summary_rows.append(
            {
                "city": city,
                "last_14d_mean_actual": float(s.iloc[-14:].mean()),
                "forecast_mean_daily": float(np.mean(vals)),
                "forecast_28d_point_total": float(np.sum(vals)),
                "week1_point_total": float(np.sum(vals[:7])),
                "week4_point_total": float(np.sum(vals[-7:])),
                "min_lo95": float(forecast_part["lo95"].min()),
                "max_hi95": float(forecast_part["hi95"].max()),
                "avg_daily_pi_half_width": float(
                    np.mean(
                        (forecast_part["hi95"] - forecast_part["lo95"]).to_numpy(
                            dtype=float
                        )
                        / 2.0
                    )
                ),
            }
        )

    forecast_df = pd.concat(forecast_frames, ignore_index=True)
    holdout_detail_df = pd.concat(holdout_detail_frames, ignore_index=True)
    city_summary_df = pd.DataFrame(city_summary_rows)

    return {
        "selected_model": selected_model,
        "selected_model_label": MODEL_LABELS[selected_model],
        "pooled_mae": pooled_maes,
        "history_start": train_start,
        "history_end": holdout_end,
        "train_start": train_start,
        "train_end": train_end,
        "holdout_start": holdout_start,
        "holdout_end": holdout_end,
        "forecast_start": forecast_start,
        "forecast_end": forecast_end,
        "holdout_days": int(holdout_days),
        "horizon_days": int(horizon_days),
        "forecast_df": forecast_df,
        "backtest_df": backtest_df,
        "holdout_detail_df": holdout_detail_df,
        "city_summary_df": city_summary_df,
    }


def export_forecast_data(
    con: duckdb.DuckDBPyConnection,
    forecast_res: dict[str, Any],
    forecast_path: Path,
    backtest_path: Path,
) -> None:
    """Export precomputed forecast and backtest tables to compact ZSTD Parquet files."""
    forecast_path.parent.mkdir(parents=True, exist_ok=True)
    backtest_path.parent.mkdir(parents=True, exist_ok=True)

    f_df = forecast_res["forecast_df"].copy()
    f_df["date"] = pd.to_datetime(f_df["date"]).dt.date
    b_df = forecast_res["backtest_df"].copy()
    for dcol in ["train_start", "train_end", "holdout_start", "holdout_end"]:
        b_df[dcol] = pd.to_datetime(b_df[dcol]).dt.date

    con.register("_forecast_export_df", f_df)
    con.register("_backtest_export_df", b_df)
    try:
        con.execute(
            f"COPY (SELECT * FROM _forecast_export_df ORDER BY city, date) "
            f"TO '{_sql_path(forecast_path)}' (FORMAT PARQUET, COMPRESSION ZSTD);"
        )
        con.execute(
            f"COPY (SELECT * FROM _backtest_export_df) "
            f"TO '{_sql_path(backtest_path)}' (FORMAT PARQUET, COMPRESSION ZSTD);"
        )
    finally:
        con.unregister("_forecast_export_df")
        con.unregister("_backtest_export_df")
