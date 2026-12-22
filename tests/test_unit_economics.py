"""Tests for Phase 2 unit economics, break-even math, robustness, and notebook outputs."""

from __future__ import annotations

from pathlib import Path
import sys

import duckdb
import nbformat
import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.metrics import compute_all_unit_economics, compute_store_night_economics, compute_waterfall
from src.pipeline import load_raw_tables, run_cleaning

DATA_DIR = REPO_ROOT / "data"
UNIT_ECON_MD = REPO_ROOT / "reports" / "unit_economics.md"
ROBUSTNESS_NB = REPO_ROOT / "notebooks" / "robustness.ipynb"


@pytest.fixture(scope="module")
def ue_bundle():
    """Run cleaning once and compute all Phase 2 unit-economics outputs."""
    con = duckdb.connect(":memory:")
    load_raw_tables(con, DATA_DIR)
    run_cleaning(con)
    ue = compute_all_unit_economics(con)
    yield con, ue
    con.close()


def test_waterfall_reconciles_with_orders_fact_and_answers(ue_bundle) -> None:
    con, ue = ue_bundle
    wf = ue["waterfalls"]
    nvd = wf["night_vs_day"].set_index("period")

    # Reconcile against Q3, Q4, Q6 from Phase 1
    assert int(nvd.loc["Night", "orders"]) == 29343
    assert int(nvd.loc["Day", "orders"]) == 144383
    assert round(float(nvd.loc["Night", "gmv_per_order"]), 2) == 475.08
    assert round(float(nvd.loc["Day", "gmv_per_order"]), 2) == 575.30
    assert round(float(nvd.loc["Night", "contribution_per_order"]), 2) == -21.52
    assert round(float(nvd.loc["Day", "contribution_per_order"]), 2) == 97.17
    assert round(float(nvd.loc["Night", "night_store_cost_total"]), 2) == 2060800.00
    assert round(float(nvd.loc["Day", "night_store_cost_total"]), 2) == 0.00

    # Hour bands sum to post-launch totals
    hb = wf["by_hour_band"]
    assert int(hb["orders"].sum()) == 173726
    assert np.isclose(hb["contribution_total"].sum(), nvd["contribution_total"].sum(), atol=1e-6)
    assert np.isclose(hb["night_store_cost_total"].sum(), 2060800.00, atol=1e-6)

    # City x Period reconciles with Q7 and totals
    cp_df = wf["by_city_period"]
    night_cities = cp_df[cp_df["period"] == "Night"].set_index("city")
    assert round(float(night_cities.loc["Hyderabad", "contribution_per_order"]), 2) == -52.14
    assert round(float(night_cities.loc["Gurugram", "contribution_per_order"]), 2) == -50.65
    assert round(float(night_cities.loc["Mumbai", "contribution_per_order"]), 2) == -9.41
    assert round(float(night_cities.loc["Bengaluru", "contribution_per_order"]), 2) == -1.77
    assert np.isclose(
        cp_df["contribution_total"].sum(),
        wf["by_city_hour_band"]["contribution_total"].sum(),
        atol=1e-6,
    )


def test_night_by_hour_reconciles_and_equal_hour_illustration(ue_bundle) -> None:
    _, ue = ue_bundle
    nbh = ue["night_by_hour"]
    nvd_night = ue["waterfalls"]["night_vs_day"].set_index("period").loc["Night"]

    assert list(nbh["ist_hour"]) == [0, 1, 2, 3]
    assert int(nbh["orders"].sum()) == int(nvd_night["orders"])
    assert np.isclose(
        nbh["contrib_before_store_total"].sum(),
        float(nvd_night["contrib_before_store_total"]),
        atol=1e-6,
    )
    assert np.isclose(
        nbh["allocated_store_cost_total"].sum(),
        float(nvd_night["night_store_cost_total"]),
        atol=1e-6,
    )
    assert np.isclose(
        nbh["contrib_after_store_total"].sum(),
        float(nvd_night["contribution_total"]),
        atol=1e-6,
    )

    # Illustrative equal 1/4 split = 2,060,800 / 4 = 515,200 per hour
    assert np.allclose(nbh["equal_hour_store_cost_total"], 515200.0, atol=1e-6)
    assert list(nbh["covers_equal_hour_share"]) == [True, False, False, False]


def test_store_level_and_weekly_reconcile_and_breakeven_exact(ue_bundle) -> None:
    _, ue = ue_bundle
    st = ue["store_night"]
    city_be = ue["city_breakeven"]
    wk = ue["weekly_night"]
    nvd_night = ue["waterfalls"]["night_vs_day"].set_index("period").loc["Night"]
    store_cost_rate = ue["cost_params"]["night_store_cost_per_store_per_night_inr"]

    # 16 night stores x 56 nights = 896 store-nights
    assert len(st) == 16
    assert int(st["store_nights"].sum()) == 896
    assert int(st["night_orders"].sum()) == int(nvd_night["orders"])
    assert np.isclose(st["contribution_total"].sum(), float(nvd_night["contribution_total"]), atol=1e-6)

    # Plugging breakeven_orders_per_store_night back into margin formula gives 0
    for df in (st, city_be):
        residual = (
            df["breakeven_orders_per_store_night"] * df["contrib_before_store_per_order"]
            - store_cost_rate
        )
        assert np.allclose(residual, 0.0, atol=1e-6)

    # Weeks 9-16 reconcile to total night orders & contribution
    assert list(wk["week"]) == list(range(9, 17))
    assert (wk["store_nights"] == 112).all()
    assert int(wk["night_orders"].sum()) == int(nvd_night["orders"])
    assert np.isclose(wk["contribution_total"].sum(), float(nvd_night["contribution_total"]), atol=1e-6)


def test_robustness_breakeven_levers_and_refund_treatments(ue_bundle) -> None:
    con, ue = ue_bundle
    rb = ue["robustness"]
    be = rb["breakeven"]
    ref = rb["refund_sensitivity"]

    # Re-fetch raw night totals per scope to verify each break-even lever yields Rs 0.00
    totals = con.execute(
        """
        WITH ord AS (
            SELECT
                city AS scope,
                COUNT(*) AS orders,
                SUM(gmv - discount) AS gmv_net_disc,
                SUM(delivery_fee) AS deliv_fee,
                SUM(net_revenue) AS net_rev,
                SUM(rider_cost) AS rider,
                SUM(packaging_cost) AS pkg,
                SUM(net_revenue - rider_cost - packaging_cost) AS cbs
            FROM orders_fact
            WHERE since_launch AND is_night
            GROUP BY 1
        ),
        sn AS (
            SELECT city AS scope, COUNT(*) AS store_nights, SUM(night_store_cost_total) AS sc
            FROM store_nights
            GROUP BY 1
        )
        SELECT o.*, s.store_nights, s.sc
        FROM ord o JOIN sn s ON o.scope = s.scope
        """
    ).fetchdf()
    all_row = {c: totals[c].sum() for c in totals.columns if c != "scope"}
    all_row["scope"] = "All Cities"
    totals = pd.concat([pd.DataFrame([all_row]), totals], ignore_index=True).set_index("scope")

    for _, r in be.iterrows():
        t = totals.loc[r["scope"]]
        # 1. Store cost break-even
        c_sc = t["cbs"] - t["store_nights"] * r["breakeven_store_cost_per_night"]
        assert abs(c_sc) < 1e-6
        # 2. Gross margin break-even
        gm_be = r["breakeven_gross_margin_pct"] / 100.0
        c_gm = gm_be * t["gmv_net_disc"] + t["deliv_fee"] - t["rider"] - t["pkg"] - t["sc"]
        assert abs(c_gm) < 1e-6
        # 3. Rider cost break-even
        c_rc = t["net_rev"] - t["orders"] * r["breakeven_rider_cost_per_order"] - t["pkg"] - t["sc"]
        assert abs(c_rc) < 1e-6

    # Refund sensitivity ordering & exact match to orders_fact columns
    assert (ref["after_store_0pct_total"] >= ref["after_store_22pct_total"]).all()
    assert (ref["after_store_22pct_total"] >= ref["after_store_100pct_total"]).all()
    assert (ref["before_store_0pct_total"] >= ref["before_store_22pct_total"]).all()
    assert (ref["before_store_22pct_total"] >= ref["before_store_100pct_total"]).all()

    fact_ref_totals = con.execute(
        """
        SELECT
            SUM(contribution_refund_22pct) AS c22,
            SUM(contribution_refund_100pct) AS c100
        FROM orders_fact
        WHERE since_launch AND is_night
        """
    ).fetchone()
    ref_all = ref.set_index("scope").loc["All Cities"]
    assert np.isclose(ref_all["after_store_22pct_total"], float(fact_ref_totals[0]), atol=1e-4)
    assert np.isclose(ref_all["after_store_100pct_total"], float(fact_ref_totals[1]), atol=1e-4)


def test_universal_fee_estimate_and_cancellations(ue_bundle) -> None:
    _, ue = ue_bundle
    uf = ue["universal_fee"]
    uf_all = uf.set_index("city").loc["All Cities"]
    uf_cities = uf[uf["city"] != "All Cities"]

    assert int(uf_all["all_assigned_users"]) == 42000
    assert np.allclose(uf_cities["control_avg_delivery_fee"], 25.0, atol=1e-6)
    assert np.isclose(uf_cities["est_night_orders"].sum(), uf_all["est_night_orders"], atol=1e-6)
    assert np.isclose(
        uf_cities["est_contribution_total"].sum(),
        uf_all["est_contribution_total"],
        atol=1e-6,
    )

    canc = ue["cancellations"]
    canc_all = canc[canc["scope"] == "All Cities"].set_index("period")
    assert int(canc_all.loc["Night", "delivered_orders"]) == 29343
    assert int(canc_all.loc["Day", "delivered_orders"]) == 144383
    assert float(canc_all.loc["Night", "cancellation_rate_pct"]) > float(
        canc_all.loc["Day", "cancellation_rate_pct"]
    )


def test_synthetic_empty_store_night_and_negative_prestore_breakeven(tmp_path: Path) -> None:
    """Verify empty store-nights count in waterfall and non-positive pre-store margin gives NaN break-even."""
    pd.DataFrame(
        [
            {
                "order_id": "O1",
                "customer_id": "C1",
                "store_id": "S1",
                "rider_id": "R1",
                "city": "Mumbai",
                # Very low GMV (Rs 100) + Rs 0 delivery fee -> net rev Rs 22 - rider 58 - pkg 7 = -43/order
                "created_at": "2026-09-28 01:00:00",
                "source_system": "app",
                "status": "DELIVERED",
                "gmv": "100.0",
                "discount": "0.0",
                "delivery_fee": "0.0",
                "promo_code": "",
                "promised_minutes": "15",
                "delivered_minutes": "10.0",
                "is_test": "False",
            },
            {
                "order_id": "O2",
                "customer_id": "C1",
                "store_id": "S1",
                "rider_id": "R1",
                "city": "Mumbai",
                # Day order on 2026-09-29 creates a 2nd night (2026-09-29) with 0 night orders!
                "created_at": "2026-09-29 12:00:00",
                "source_system": "app",
                "status": "DELIVERED",
                "gmv": "500.0",
                "discount": "0.0",
                "delivery_fee": "15.0",
                "promo_code": "",
                "promised_minutes": "15",
                "delivered_minutes": "10.0",
                "is_test": "False",
            },
        ]
    ).to_csv(tmp_path / "orders.csv", index=False)
    pd.DataFrame([{"store_id": "S1", "city": "Mumbai", "night_enabled": True}]).to_csv(
        tmp_path / "stores.csv", index=False
    )
    pd.DataFrame([{"customer_id": "C1", "city": "Mumbai", "signup_date": "2026-07-01"}]).to_csv(
        tmp_path / "customers.csv", index=False
    )
    pd.DataFrame([{"rider_id": "R1", "city": "Mumbai"}]).to_csv(
        tmp_path / "riders.csv", index=False
    )
    pd.DataFrame(
        [{"customer_id": "C1", "experiment_group": "free_delivery", "assigned_at": "2026-09-28"}]
    ).to_csv(tmp_path / "experiment_assignment.csv", index=False)
    (tmp_path / "cost_rider_by_hour.csv").write_text(
        (DATA_DIR / "cost_rider_by_hour.csv").read_text(encoding="utf-8"), encoding="utf-8"
    )
    (tmp_path / "cost_sheet.json").write_text(
        (DATA_DIR / "cost_sheet.json").read_text(encoding="utf-8"), encoding="utf-8"
    )

    con = duckdb.connect(":memory:")
    try:
        load_raw_tables(con, tmp_path)
        run_cleaning(con)
        wf = compute_waterfall(con)["night_vs_day"].set_index("period")
        # 2 store-nights (1 empty) x Rs 2,300 = Rs 4,600
        assert np.isclose(float(wf.loc["Night", "night_store_cost_total"]), 4600.0, atol=1e-6)

        st, _ = compute_store_night_economics(con)
        assert int(st.loc[0, "empty_store_nights"]) == 1
        assert float(st.loc[0, "contrib_before_store_per_order"]) < 0
        assert pd.isna(st.loc[0, "breakeven_orders_per_store_night"])
    finally:
        con.close()


def test_unit_economics_report_and_robustness_notebook_artifacts() -> None:
    assert UNIT_ECON_MD.exists(), "Missing reports/unit_economics.md"
    md_text = UNIT_ECON_MD.read_text(encoding="utf-8")
    assert "avoidable" in md_text.lower()
    assert "unavoidable" in md_text.lower()
    assert "does not confirm" in md_text.lower()
    assert "Labelled Estimate" in md_text

    assert ROBUSTNESS_NB.exists(), "Missing notebooks/robustness.ipynb"
    nb = nbformat.read(ROBUSTNESS_NB, as_version=4)
    code_cells = [c for c in nb.cells if c.cell_type == "code"]
    assert len(code_cells) >= 6
    assert all(c.execution_count is not None for c in code_cells)
    png_count = sum(
        1
        for c in code_cells
        for out in c.get("outputs", [])
        if out.get("output_type") == "display_data" and "image/png" in out.get("data", {})
    )
    assert png_count >= 4, f"Expected at least 4 static PNG charts in notebook, found {png_count}"

    # Verify no stderr warnings or local user paths leaked into saved outputs, and no stale 50/50 order wording.
    nb_raw_text = ROBUSTNESS_NB.read_text(encoding="utf-8")
    assert "50% Free" not in nb_raw_text
    assert "C:\\\\Users\\\\" not in nb_raw_text
    for c in code_cells:
        for out in c.get("outputs", []):
            if out.get("output_type") == "stream":
                assert out.get("name") != "stderr", f"Unexpected stderr in notebook output: {out}"
                assert "C:\\Users\\" not in out.get("text", "")
