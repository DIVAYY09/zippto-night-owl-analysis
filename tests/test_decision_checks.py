"""Tests for pre-Phase 6 decision checks (`src/decision_checks.py` and `reports/decision_checks.md`)."""

from __future__ import annotations

from pathlib import Path
import re
import sys

import duckdb
import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.decision_checks import CITY_ORDER, REFUND_RATES, compute_decision_checks
from src.metrics import compute_universal_fee_estimate
from src.pipeline import load_raw_tables, run_cleaning

DATA_DIR = REPO_ROOT / "data"
PARQUET_ORDERS = REPO_ROOT / "app" / "data" / "orders_fact.parquet"
PARQUET_ASSIGNED = REPO_ROOT / "app" / "data" / "experiment_assigned_counts.parquet"
REPORT_PATH = REPO_ROOT / "reports" / "decision_checks.md"


@pytest.fixture(scope="module")
def dc_bundle():
    """Run cleaning once and compute decision checks + universal fee reference."""
    con = duckdb.connect(":memory:")
    load_raw_tables(con, DATA_DIR)
    run_cleaning(con)
    dc = compute_decision_checks(con, n_boot=2000, seed=20260928)
    uf = compute_universal_fee_estimate(con)
    yield con, dc, uf
    con.close()


def test_8wk_primary_matches_universal_fee_estimate(dc_bundle) -> None:
    """8-week, 0%-refund point estimates must match `compute_universal_fee_estimate`."""
    _, dc, uf = dc_bundle
    uf_city = uf[uf["city"] != "All Cities"].set_index("city")
    c8 = dc["contrib_by_city"]
    c8_0 = c8[(c8["window_key"] == "w9_16") & (c8["refund_key"] == "0pct")].set_index("city")
    be8 = dc["breakeven_by_city"]
    be8 = be8[be8["window_key"] == "w9_16"].set_index("city")

    for city in CITY_ORDER:
        assert np.isclose(
            c8_0.loc[city, "est_night_orders"],
            uf_city.loc[city, "est_night_orders"],
            rtol=1e-9,
        )
        assert np.isclose(
            c8_0.loc[city, "post_store_per_order"],
            uf_city.loc[city, "est_contribution_per_order"],
            atol=1e-9,
        )
        assert np.isclose(
            c8_0.loc[city, "post_store_total"],
            uf_city.loc[city, "est_contribution_total"],
            atol=1e-6,
        )
        assert np.isclose(
            be8.loc[city, "be_orders_per_sn"],
            uf_city.loc[city, "breakeven_orders_per_store_night_at_25"],
            atol=1e-9,
        )


def test_independent_pandas_recomputation_from_parquet(dc_bundle) -> None:
    """Independently recompute city point estimates in pandas from committed Parquet files."""
    _, dc, _ = dc_bundle
    pcon = duckdb.connect(":memory:")
    try:
        orders_path = str(PARQUET_ORDERS.resolve()).replace("\\", "/")
        assigned_path = str(PARQUET_ASSIGNED.resolve()).replace("\\", "/")
        orders = pcon.execute(f"SELECT * FROM read_parquet('{orders_path}')").fetchdf()
        assigned = pcon.execute(f"SELECT * FROM read_parquet('{assigned_path}')").fetchdf()
    finally:
        pcon.close()

    # Aggregate assigned counts per city
    all_users_city = assigned.groupby("city")["assigned_users"].sum()
    ctrl_users_city = (
        assigned[assigned["experiment_group"] == "control"]
        .groupby("city")["assigned_users"]
        .sum()
    )

    night_ctrl = orders[
        orders["since_launch"] & orders["is_night"] & (orders["experiment_group"] == "control")
    ].copy()
    night_ctrl["pre_0"] = (
        night_ctrl["net_revenue"] - night_ctrl["rider_cost"] - night_ctrl["packaging_cost"]
    )

    cdf = dc["contrib_by_city"]
    for win_key, wk_min, wk_max, n_nights in [("w9_16", 9, 16, 56), ("w13_16", 13, 16, 28)]:
        sub_ord = night_ctrl[night_ctrl["week"].between(wk_min, wk_max)]
        store_cost_city = 4 * n_nights * 2300.0
        for city in CITY_ORDER:
            co = sub_ord[sub_ord["city"] == city]
            scale = float(all_users_city.loc[city]) / float(ctrl_users_city.loc[city])
            est_q = scale * len(co)
            for ref_key, _, rate in REFUND_RATES:
                est_pre_tot = scale * float((co["pre_0"] - rate * co["refund_amount"]).sum())
                est_post_tot = est_pre_tot - store_cost_city
                est_post_po = est_post_tot / est_q

                row = cdf[
                    (cdf["window_key"] == win_key)
                    & (cdf["city"] == city)
                    & (cdf["refund_key"] == ref_key)
                ].iloc[0]
                assert np.isclose(row["est_night_orders"], est_q, rtol=1e-9)
                assert np.isclose(row["post_store_total"], est_post_tot, atol=1e-6)
                assert np.isclose(row["post_store_per_order"], est_post_po, atol=1e-9)


def test_fixed_seed_reproducibility_and_ci_bracketing(dc_bundle) -> None:
    """Same seed yields identical CIs; every CI satisfies lo <= point <= hi."""
    con, dc, _ = dc_bundle
    dc_small_1 = compute_decision_checks(con, n_boot=300, seed=20260928)
    dc_small_2 = compute_decision_checks(con, n_boot=300, seed=20260928)

    pd.testing.assert_frame_equal(
        dc_small_1["contrib_by_city"], dc_small_2["contrib_by_city"]
    )
    pd.testing.assert_frame_equal(
        dc_small_1["breakeven_by_city"], dc_small_2["breakeven_by_city"]
    )
    pd.testing.assert_frame_equal(
        dc_small_1["waiver_by_city"]["by_city"], dc_small_2["waiver_by_city"]["by_city"]
    )

    # Check lo <= point <= hi across all tables in the main 2,000-rep run
    for _, r in dc["contrib_by_city"].iterrows():
        assert r["post_store_ci_low"] <= r["post_store_per_order"] <= r["post_store_ci_high"]
        assert r["post_total_ci_low"] <= r["post_store_total"] <= r["post_total_ci_high"]
        assert r["pre_store_ci_low"] <= r["pre_store_per_order"] <= r["pre_store_ci_high"]

    for _, r in dc["breakeven_by_city"].iterrows():
        assert r["be_gross_margin_ci_low"] <= r["be_gross_margin_pct"] <= r["be_gross_margin_ci_high"]
        assert r["be_orders_per_sn_ci_low"] <= r["be_orders_per_sn"] <= r["be_orders_per_sn_ci_high"]
        assert r["est_orders_per_sn_ci_low"] <= r["est_orders_per_sn"] <= r["est_orders_per_sn_ci_high"]
        assert r["demand_fall_ci_low"] <= r["demand_fall_pct"] <= r["demand_fall_ci_high"]
        assert (
            r["retention_2stores_ci_low"]
            <= r["retention_2stores_pct"]
            <= r["retention_2stores_ci_high"]
        )

    for _, r in dc["blr_mum_8wk"].iterrows():
        assert r["post_store_ci_low"] <= r["post_store_total"] <= r["post_store_ci_high"]

    for _, r in dc["policy_comparison"].iterrows():
        if r["is_estimate"]:
            for ref_key, _, _ in REFUND_RATES:
                assert (
                    r[f"post_{ref_key}_ci_low"]
                    <= r[f"post_{ref_key}"]
                    <= r[f"post_{ref_key}_ci_high"]
                )
                assert (
                    r[f"unavoidable_post_{ref_key}_ci_low"]
                    <= r[f"unavoidable_post_{ref_key}"]
                    <= r[f"unavoidable_post_{ref_key}_ci_high"]
                )
            assert r["pre_0pct_ci_low"] <= r["pre_0pct"] <= r["pre_0pct_ci_high"]

    w_city = dc["waiver_by_city"]
    for _, r in w_city["by_city"].iterrows():
        assert r["ci_low_inr"] <= r["net_effect_inr"] <= r["ci_high_inr"]
    assert w_city["city_sum_ci_low_inr"] <= w_city["city_sum_inr"] <= w_city["city_sum_ci_high_inr"]


def test_refund_ordering(dc_bundle) -> None:
    """0% refund >= 22% refund >= 100% refund in every city, window, and policy."""
    _, dc, _ = dc_bundle
    cdf = dc["contrib_by_city"]
    for win_key in ["w9_16", "w13_16"]:
        for city in CITY_ORDER:
            sub = cdf[(cdf["window_key"] == win_key) & (cdf["city"] == city)].set_index("refund_key")
            assert sub.loc["0pct", "post_store_per_order"] >= sub.loc["22pct", "post_store_per_order"]
            assert sub.loc["22pct", "post_store_per_order"] >= sub.loc["100pct", "post_store_per_order"]

    bm = dc["blr_mum_8wk"].set_index("refund_key")
    assert bm.loc["0pct", "post_store_total"] >= bm.loc["22pct", "post_store_total"]
    assert bm.loc["22pct", "post_store_total"] >= bm.loc["100pct", "post_store_total"]

    for _, r in dc["policy_comparison"].iterrows():
        assert r["post_0pct"] >= r["post_22pct"] >= r["post_100pct"]
        assert (
            r["unavoidable_post_0pct"]
            >= r["unavoidable_post_22pct"]
            >= r["unavoidable_post_100pct"]
        )


def test_algebraic_identities(dc_bundle) -> None:
    """Verify break-even gross margin, break-even orders/SN, demand fall, and 2-store retention."""
    con, dc, _ = dc_bundle
    be_df = dc["breakeven_by_city"]
    sc_per_night = dc["cost_params"]["night_store_cost_per_store_per_night_inr"]

    for win_key, wk_min, wk_max in [("w9_16", 9, 16), ("w13_16", 13, 16)]:
        ctrl_sums = con.execute(
            """
            SELECT
                city,
                COUNT(*) AS q_ctrl,
                SUM(gmv - discount) AS g_ctrl,
                SUM(delivery_fee) AS f_ctrl,
                SUM(rider_cost) AS r_ctrl,
                SUM(packaging_cost) AS p_ctrl
            FROM orders_fact
            WHERE since_launch AND is_night
              AND experiment_group = 'control'
              AND week BETWEEN ? AND ?
            GROUP BY city
            """,
            [wk_min, wk_max],
        ).fetchdf().set_index("city")

        sub = be_df[be_df["window_key"] == win_key].set_index("city")
        for city in CITY_ORDER:
            r = sub.loc[city]
            cs = ctrl_sums.loc[city]
            scale = r["est_night_orders"] / cs["q_ctrl"]

            # 1. Contribution = 0 at break-even gross margin
            gm_be = r["be_gross_margin_pct"] / 100.0
            contrib_at_be = (
                scale * (gm_be * cs["g_ctrl"] + cs["f_ctrl"] - cs["r_ctrl"] - cs["p_ctrl"])
                - r["store_cost_total"]
            )
            assert np.isclose(contrib_at_be, 0.0, atol=1e-6)

            # 2. Break-even orders/SN * pre-store margin/order == 2300
            assert np.isclose(
                r["be_orders_per_sn"] * r["pre_store_per_order_0pct"],
                sc_per_night,
                atol=1e-9,
            )

            # 3. 2-store retention * est_orders * pre-store margin == 0.5 * store_cost_total
            assert np.isclose(
                (r["retention_2stores_pct"] / 100.0)
                * r["est_night_orders"]
                * r["pre_store_per_order_0pct"],
                0.5 * r["store_cost_total"],
                atol=1e-6,
            )

            # 4. Demand fall cushion identity
            expected_fall = 100.0 * (1.0 - r["be_orders_per_sn"] / r["est_orders_per_sn"])
            assert np.isclose(r["demand_fall_pct"], expected_fall, atol=1e-9)


def test_blr_mum_and_policy_reconciliation(dc_bundle) -> None:
    """Bengaluru+Mumbai total, policy comparison rows, and weekly city sums reconcile."""
    _, dc, _ = dc_bundle
    c8 = dc["contrib_by_city"]
    c8 = c8[c8["window_key"] == "w9_16"]
    bm = dc["blr_mum_8wk"].set_index("refund_key")
    pol = dc["policy_comparison"].set_index("policy_key")

    for ref_key, _, _ in REFUND_RATES:
        sub = c8[c8["refund_key"] == ref_key].set_index("city")
        blr_mum_sum = sub.loc["Bengaluru", "post_store_total"] + sub.loc["Mumbai", "post_store_total"]
        assert np.isclose(bm.loc[ref_key, "post_store_total"], blr_mum_sum, atol=1e-6)
        assert np.isclose(pol.loc["fee25_blr_mum", f"post_{ref_key}"], blr_mum_sum, atol=1e-6)
        assert np.isclose(
            pol.loc["fee25_blr_only", f"post_{ref_key}"],
            sub.loc["Bengaluru", "post_store_total"],
            atol=1e-6,
        )
        assert np.isclose(
            pol.loc["fee25_all4", f"post_{ref_key}"],
            sub["post_store_total"].sum(),
            atol=1e-6,
        )
        assert pol.loc["all_stopped", f"post_{ref_key}"] == 0.0

    # Status quo matches unit_economics.md observed 8-week totals
    assert np.isclose(pol.loc["status_quo", "post_0pct"], -631513.43, atol=0.02)

    # Unavoidable store-cost policy totals equal pre-store total minus sunk Rs 2,060,800.00
    all4_sunk = float(pol.loc["status_quo", "store_cost_total"])
    assert np.isclose(all4_sunk, 2_060_800.0, atol=1e-6)
    for _, r in pol.iterrows():
        assert np.isclose(r["unavoidable_store_cost_total"], all4_sunk, atol=1e-6)
        for ref_key, _, _ in REFUND_RATES:
            expected_pre = r[f"post_{ref_key}"] + r["store_cost_total"]
            assert np.isclose(r[f"pre_{ref_key}"], expected_pre, atol=1e-6)
            assert np.isclose(
                r[f"unavoidable_post_{ref_key}"],
                expected_pre - all4_sunk,
                atol=1e-6,
            )
    # When store cost is unavoidable, Rs 25 fee across all 4 cities beats every other policy
    for ref_key, _, _ in REFUND_RATES:
        best_val = pol.loc["fee25_all4", f"unavoidable_post_{ref_key}"]
        for other_key in ["status_quo", "fee25_blr_mum", "fee25_blr_only", "all_stopped"]:
            assert best_val > pol.loc[other_key, f"unavoidable_post_{ref_key}"]

    # Weekly city estimates sum to 8-week city totals (0% refund) and use each week's own break-even
    wk = dc["weekly_by_city"]
    assert len(wk) == 32  # 4 cities x 8 weeks
    sc_per_night = dc["cost_params"]["night_store_cost_per_store_per_night_inr"]
    for _, r in wk.iterrows():
        assert np.isclose(
            r["week_be_orders_per_sn"] * r["week_pre_store_per_order"],
            sc_per_night,
            atol=1e-9,
        )
        assert np.isclose(
            r["gap_vs_be_orders_per_sn"],
            r["est_orders_per_sn"] - r["week_be_orders_per_sn"],
            atol=1e-9,
        )
        # Because each week uses its own break-even, gap and contribution/order always share the same sign
        assert np.sign(r["gap_vs_be_orders_per_sn"]) == np.sign(r["est_contrib_per_order"])

    c8_0 = c8[c8["refund_key"] == "0pct"].set_index("city")
    for city in CITY_ORDER:
        w_sub = wk[wk["city"] == city]
        assert list(w_sub["week"]) == list(range(9, 17))
        assert np.isclose(w_sub["est_night_orders"].sum(), c8_0.loc[city, "est_night_orders"], rtol=1e-9)
        assert np.isclose(
            w_sub["est_contrib_post_total"].sum(),
            c8_0.loc[city, "post_store_total"],
            atol=1e-6,
        )


def test_waiver_city_sum_close_to_overall(dc_bundle) -> None:
    """City-stratified waiver sum is close to the unstratified overall Welch figure (-Rs 263,247.90)."""
    _, dc, _ = dc_bundle
    w = dc["waiver_by_city"]
    assert np.isclose(w["overall_welch_inr"], -263247.90, atol=0.05)
    assert abs(w["city_sum_inr"] - w["overall_welch_inr"]) < 5000.0


def test_report_content_and_no_decision_wording() -> None:
    """Generated reports/decision_checks.md has required labels/assumptions and no decision words."""
    assert REPORT_PATH.exists(), "Run scripts/run_pipeline.py to generate reports/decision_checks.md"
    text = REPORT_PATH.read_text(encoding="utf-8")
    lower = text.lower()

    assert "store-cost assumption" in lower
    assert "estimate" in lower
    assert "optimistic" in lower
    assert "minimum" in lower
    assert "weeks 13–16" in lower or "weeks 13-16" in lower
    assert "bengaluru + mumbai" in lower
    assert "policy comparison" in lower
    assert "cannot be avoided" in lower
    assert "waiver net effect by city" in lower
    assert "weekly estimate by city" in lower
    assert "week break-even orders / sn" in lower

    # Ensure no prescriptive decision wording leaked into the report
    for forbidden in [r"\brecommend\w*\b", r"\bshould\b", r"\bwe decide\b", r"\bour decision\b"]:
        assert re.search(forbidden, lower) is None, f"Forbidden decision wording matched: {forbidden}"
