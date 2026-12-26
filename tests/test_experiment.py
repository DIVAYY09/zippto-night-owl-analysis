"""Tests for Phase 3 experiment analysis (M4): ITT reconciliation, stats, waiver math, and notebook."""

from __future__ import annotations

from pathlib import Path
import re
import sys

import duckdb
import nbformat
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.experiment import _welch_stats, compute_all_experiment_metrics
from src.pipeline import load_raw_tables, run_cleaning

DATA_DIR = REPO_ROOT / "data"
EXPERIMENT_NB = REPO_ROOT / "notebooks" / "experiment.ipynb"


@pytest.fixture(scope="module")
def exp_bundle():
    """Run cleaning once and compute all Phase 3 experiment outputs."""
    con = duckdb.connect(":memory:")
    load_raw_tables(con, DATA_DIR)
    run_cleaning(con)
    exp = compute_all_experiment_metrics(con)
    yield con, exp
    con.close()


def test_itt_population_fees_and_q12_reconciliation(exp_bundle) -> None:
    """All 42,000 assigned users included; exact fee schedule verified; Q12 matches answers.md."""
    _, exp = exp_bundle
    users = exp["users"]
    srm = exp["randomisation"]["srm"]
    fees = exp["fees"].set_index(["period", "experiment_group"])
    me = exp["main_effects"]["summary"].set_index("metric_key")

    # Exact ITT population
    assert len(users) == 42000
    assert srm["n_total"] == 42000
    assert srm["n_free"] == 21098
    assert srm["n_control"] == 20902
    assert srm["chi2_p_value"] > 0.05  # no SRM

    # Clean fee schedule: Night 0 vs 25; Day 15 in both arms
    assert len(exp["fees"]) == 4
    assert float(fees.loc[("Night", "free_delivery"), "delivery_fee"]) == 0.0
    assert float(fees.loc[("Night", "control"), "delivery_fee"]) == 25.0
    assert float(fees.loc[("Day", "free_delivery"), "delivery_fee"]) == 15.0
    assert float(fees.loc[("Day", "control"), "delivery_fee"]) == 15.0
    assert int(fees.loc[("Night", "free_delivery"), "delivered_orders"]) == 15754
    assert int(fees.loc[("Night", "control"), "delivered_orders"]) == 13589

    # Reconcile primary metric with Q12 in reports/answers.md
    ord_row = me.loc["night_orders"]
    assert round(float(ord_row["free_mean"]), 4) == 0.7467
    assert round(float(ord_row["control_mean"]), 4) == 0.6501
    assert round(float(ord_row["lift_pct"]), 2) == 14.85
    assert float(ord_row["p_value"]) < 1e-8


def test_lift_ci_includes_control_mean_uncertainty(exp_bundle) -> None:
    """Delta-method % lift CI must be strictly wider than a naive fixed-control-mean CI."""
    _, exp = exp_bundle
    users = exp["users"]
    xf = users.loc[users["is_free"] == 1, "night_orders"].to_numpy(dtype=float)
    xc = users.loc[users["is_free"] == 0, "night_orders"].to_numpy(dtype=float)

    st = _welch_stats(xf, xc, compute_lift=True)
    delta_width = st["lift_ci_high_pct"] - st["lift_ci_low_pct"]

    # Naive CI holding control mean fixed: only uses se_diff / control_mean
    naive_se_lift = np.sqrt(np.var(xf, ddof=1) / len(xf)) / np.mean(xc)
    naive_width = 2.0 * 1.959963984540054 * 100.0 * naive_se_lift
    assert delta_width > naive_width

    # Also check exact delta-method formula match
    sef = np.sqrt(np.var(xf, ddof=1) / len(xf))
    sec = np.sqrt(np.var(xc, ddof=1) / len(xc))
    mf, mc = np.mean(xf), np.mean(xc)
    expected_se = np.sqrt((sef / mc) ** 2 + ((mf * sec) / (mc ** 2)) ** 2)
    assert np.isclose(delta_width, 2.0 * 1.959963984540054 * 100.0 * expected_se, atol=1e-6)


def test_regression_adjustment_consistent_with_unadjusted(exp_bundle) -> None:
    """Regression adjustment for city, signup date, and pre-launch orders leaves conclusions intact."""
    _, exp = exp_bundle
    me = exp["main_effects"]["summary"].set_index("metric_key")

    # Signup tenure is the imbalanced baseline covariate at p < 0.05
    bal = exp["randomisation"]["balance_table"].set_index("covariate")
    assert bool(bal.loc["Signup tenure (days before launch)", "imbalanced_p05"]) is True
    assert bool(bal.loc["Pre-launch orders (Weeks 1-8)", "imbalanced_p05"]) is False
    assert bool(bal.loc["Pre-launch GMV (Weeks 1-8)", "imbalanced_p05"]) is False

    # Unadjusted and adjusted effects agree closely in sign, magnitude, and significance
    for key in ["night_orders", "night_contrib_pre_store", "night_contrib_post_store"]:
        assert np.sign(me.loc[key, "diff"]) == np.sign(me.loc[key, "adj_diff"])
        assert float(me.loc[key, "adj_p_value"]) < 1e-8
    assert abs(float(me.loc["night_orders", "adj_shift"])) < 0.005
    assert abs(float(me.loc["night_contrib_pre_store", "adj_shift"])) < 0.50
    assert float(me.loc["night_converted", "adj_p_value"]) > 0.05
    assert float(me.loc["night_aov", "adj_p_value"]) > 0.05


def test_novelty_pooled_and_primary_within_user_decay_test(exp_bundle) -> None:
    """Weekly counts reconcile; primary within-user decay test is significant; late CI > 0."""
    _, exp = exp_bundle
    wk = exp["novelty"]["weekly"]
    pooled = exp["novelty"]["pooled"].set_index("period")
    decay = exp["novelty"]["primary_decay_test"]

    assert list(wk["week"]) == list(range(9, 17))
    assert int(wk["free_orders"].sum()) == 15754
    assert int(wk["control_orders"].sum()) == 13589

    early = pooled.loc["Weeks 9-10 (Early, 2 wks)"]
    late = pooled.loc["Weeks 13-16 (Late, 4 wks)"]

    # Lift drops sharply from early to late, but late 95% CI remains above 0
    assert float(early["lift_pct"]) > float(late["lift_pct"])
    assert float(late["lift_ci_low_pct"]) > 0.0
    assert float(late["p_value"]) < 0.01

    # Primary within-user change test reconciles with pooled rate differences
    expected_diff_in_change = (
        (float(late["free_weekly_rate"]) - float(early["free_weekly_rate"]))
        - (float(late["control_weekly_rate"]) - float(early["control_weekly_rate"]))
    )
    assert np.isclose(decay["diff_in_change"], expected_diff_in_change, atol=1e-10)
    assert decay["diff_in_change"] < 0.0
    assert decay["ci_high"] < 0.0
    assert decay["p_value"] < 1e-10


def test_waiver_economics_exact_reconciliation(exp_bundle) -> None:
    """(a) + (b) + non-fee mix residual == (c) == diff_contrib_pre_per_user * N_free exactly."""
    _, exp = exp_bundle
    we = exp["waiver_economics"].set_index("period")
    me = exp["main_effects"]["summary"].set_index("metric_key")
    n_free = 21098

    # All-weeks net effect (c) matches main_effects per-user diff x N_free
    expected_net_all = float(me.loc["night_contrib_pre_store", "diff"]) * n_free
    assert np.isclose(
        float(we.loc["All Post-Launch (Weeks 9-16)", "net_contrib_effect_c_inr"]),
        expected_net_all,
        atol=1e-6,
    )

    for period in ["All Post-Launch (Weeks 9-16)", "Late Period (Weeks 13-16)"]:
        r = we.loc[period]
        assert np.isclose(
            float(r["reconciliation_check_inr"]),
            float(r["net_contrib_effect_c_inr"]),
            atol=1e-6,
        )
        # Net effect (c) and its 95% CI are strictly negative
        assert float(r["net_contrib_effect_c_inr"]) < 0.0
        assert float(r["net_contrib_ci_high_inr"]) < 0.0
        # Inframarginal fees given up (a) < 0 and strictly smaller in magnitude than nominal waived fees
        assert float(r["inframarginal_fees_given_up_a_inr"]) < 0.0
        assert abs(float(r["inframarginal_fees_given_up_a_inr"])) < float(
            r["total_nominal_waived_fees_inr"]
        )
        # Incremental orders + inframarginal orders == free_night_orders
        assert np.isclose(
            float(r["inframarginal_orders_est"]) + float(r["incremental_night_orders"]),
            float(r["free_night_orders"]),
            atol=1e-6,
        )
        # Per-incremental-order decomposition reconciles: -inframarginal + contrib_free + mix == net
        assert np.isclose(
            -float(r["inframarginal_fees_per_inc_order"])
            + float(r["contrib_pre_store_per_free_order"])
            + float(r["non_fee_mix_residual_per_inc_order"]),
            float(r["net_effect_per_inc_order"]),
            atol=1e-6,
        )


def test_robustness_and_subgroups_reconcile(exp_bundle) -> None:
    """Subgroup counts sum to 42,000; rank and capped checks confirm direction and significance."""
    _, exp = exp_bundle
    by_city = exp["by_city"]
    by_freq = exp["by_prior_frequency"]
    rank_df = exp["robustness"]["rank_tests"]
    cap_df = exp["robustness"]["capped_outliers"]

    assert int(by_city["n_free"].sum() + by_city["n_control"].sum()) == 42000
    assert int(by_freq["n_free"].sum() + by_freq["n_control"].sum()) == 42000
    assert (by_city["contrib_pre_store_diff"] < 0).all()
    assert (by_freq["contrib_pre_store_diff"] < 0).all()

    # Rank test and 99th-pct cap confirm positive night-order lift
    assert float(rank_df.iloc[0]["p_value"]) < 0.05
    assert float(cap_df.iloc[1]["diff"]) > 0.0
    assert float(cap_df.iloc[1]["p_value"]) < 1e-6


def test_experiment_notebook_executed_cleanly_no_warnings_or_local_paths() -> None:
    """notebooks/experiment.ipynb exists, has static PNG charts, no errors, no warnings, no local paths."""
    assert EXPERIMENT_NB.exists(), "Run scripts/run_pipeline.py to build notebooks/experiment.ipynb"
    nb = nbformat.read(EXPERIMENT_NB, as_version=4)

    code_cells = [c for c in nb.cells if c.cell_type == "code"]
    assert len(code_cells) >= 8

    png_count = 0
    local_path_pattern = re.compile(r"[A-Za-z]:\\Users\\|/Users/|/home/", re.IGNORECASE)

    for idx, cell in enumerate(nb.cells):
        # No local paths in markdown or code source or outputs
        assert not local_path_pattern.search(cell.source), f"Local path leaked in cell {idx} source"
        if cell.cell_type != "code":
            continue
        assert cell.execution_count is not None, f"Code cell {idx} was not executed"
        for out in cell.outputs:
            assert out.output_type != "error", f"Notebook cell {idx} raised error: {out}"
            if out.output_type == "stream":
                assert out.get("name") != "stderr", f"Unexpected stderr/warning in cell {idx}: {out}"
                text = out.get("text", "")
                assert "Warning" not in text, f"Warning leaked into stdout in cell {idx}: {text}"
                assert not local_path_pattern.search(text), f"Local path in cell {idx} output: {text}"
                assert "NaN" not in text, f"NaN leaked into stream output in cell {idx}"
            elif out.output_type in ("display_data", "execute_result"):
                data = out.get("data", {})
                if "image/png" in data:
                    png_count += 1
                plain = data.get("text/plain", "")
                html = data.get("text/html", "")
                assert not local_path_pattern.search(plain), f"Local path in cell {idx} result: {plain}"
                assert "NaN" not in plain, f"NaN leaked into text/plain output in cell {idx}"
                assert "NaN" not in html, f"NaN leaked into text/html output in cell {idx}"

    # Expect all 5 static matplotlib charts (Balance, Main Effects, Novelty, Heterogeneity, Waiver Econ)
    assert png_count == 5, f"Expected 5 embedded static PNG charts, found {png_count}"

    # Verify raw notebook JSON contains no local paths and follows prose/method rules
    raw_text = EXPERIMENT_NB.read_text(encoding="utf-8")
    assert not local_path_pattern.search(raw_text), "Local path leaked in notebook JSON"
    assert "C:\\\\Users\\\\" not in raw_text, "Escaped Windows local path leaked in notebook JSON"
    assert "did **not** disappear" in raw_text or "had not vanished" in raw_text
    assert "Nominal Waived Fees" in raw_text
    assert "Within-user change" in raw_text
    assert "not new night buyers" not in raw_text
    assert "exact causal estimates" not in raw_text
    assert "causal estimates with the intervals shown" in raw_text
    assert "re-allocation" in raw_text
    assert "non-fee mix residual" in raw_text
    assert "descriptive" in raw_text.lower()
    assert "p = < 1e-16" not in raw_text
    assert "p < 1e-16" in raw_text
    assert "(de..." not in raw_text
    assert "Night contribution/order before store cost (descriptive)" in raw_text
    assert "Night contribution/order after store cost (descriptive)" in raw_text
