"""Reconciliation, integrity, and synthetic edge-case tests for Phase 1 cleaning."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
import sys

import duckdb
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.pipeline import load_raw_tables, run_cleaning, run_questions

DATA_DIR = REPO_ROOT / "data"
PARQUET_PATH = REPO_ROOT / "app" / "data" / "orders_fact.parquet"


def _write_synthetic_dataset(
    tmp_path: Path,
    orders_rows: list[dict],
    stores_rows: list[dict] | None = None,
    customers_rows: list[dict] | None = None,
    riders_rows: list[dict] | None = None,
    exp_rows: list[dict] | None = None,
) -> Path:
    """Create a minimal valid dataset directory for synthetic unit tests."""
    if stores_rows is None:
        stores_rows = [
            {"store_id": "SMUM00", "city": "Mumbai", "night_enabled": True},
        ]
    if customers_rows is None:
        customers_rows = [
            {"customer_id": "C000001", "city": "Mumbai", "signup_date": "2026-07-01"},
        ]
    if riders_rows is None:
        riders_rows = [
            {"rider_id": "RMUM001", "city": "Mumbai"},
        ]
    if exp_rows is None:
        exp_rows = [
            {
                "customer_id": "C000001",
                "experiment_group": "control",
                "assigned_at": "2026-09-28",
            },
        ]

    pd.DataFrame(orders_rows).to_csv(tmp_path / "orders.csv", index=False)
    pd.DataFrame(stores_rows).to_csv(tmp_path / "stores.csv", index=False)
    pd.DataFrame(customers_rows).to_csv(tmp_path / "customers.csv", index=False)
    pd.DataFrame(riders_rows).to_csv(tmp_path / "riders.csv", index=False)
    pd.DataFrame(exp_rows).to_csv(tmp_path / "experiment_assignment.csv", index=False)

    # Copy actual cost tables so synthetic tests use real cost schedules.
    (tmp_path / "cost_rider_by_hour.csv").write_text(
        (DATA_DIR / "cost_rider_by_hour.csv").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    (tmp_path / "cost_sheet.json").write_text(
        (DATA_DIR / "cost_sheet.json").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    return tmp_path


def _base_order(**overrides) -> dict:
    """Return a single valid DELIVERED order row with optional overrides."""
    row = {
        "order_id": "O0000001",
        "customer_id": "C000001",
        "store_id": "SMUM00",
        "rider_id": "RMUM001",
        "city": "Mumbai",
        "created_at": "2026-09-28 01:00:00",
        "source_system": "app",
        "status": "DELIVERED",
        "gmv": "500.0",
        "discount": "0.0",
        "delivery_fee": "25.0",
        "promo_code": "",
        "promised_minutes": "15",
        "delivered_minutes": "12.0",
        "is_test": "False",
    }
    row.update(overrides)
    return row


@pytest.fixture(scope="module")
def cleaned_con():
    """DuckDB connection with the full real dataset cleaned once for read-only assertions."""
    con = duckdb.connect(":memory:")
    load_raw_tables(con, DATA_DIR)
    run_cleaning(con)
    yield con
    con.close()


def test_row_count_reconciliation(cleaned_con: duckdb.DuckDBPyConnection) -> None:
    raw_cnt = cleaned_con.execute("SELECT COUNT(*) FROM raw_orders").fetchone()[0]
    step1_cnt = cleaned_con.execute("SELECT COUNT(*) FROM orders_step1_time").fetchone()[0]
    step2_cnt = cleaned_con.execute("SELECT COUNT(*) FROM orders_step2_city").fetchone()[0]
    step3_cnt = cleaned_con.execute("SELECT COUNT(*) FROM orders_step3_dedup").fetchone()[0]
    step4_cnt = cleaned_con.execute("SELECT COUNT(*) FROM orders_step4_no_test").fetchone()[0]
    deliv_cnt = cleaned_con.execute("SELECT COUNT(*) FROM orders_fact").fetchone()[0]
    canc_cnt = cleaned_con.execute("SELECT COUNT(*) FROM cancelled_orders").fetchone()[0]
    ref_cnt = cleaned_con.execute("SELECT COUNT(*) FROM refunds_clean").fetchone()[0]

    assert raw_cnt == step1_cnt == step2_cnt
    assert step2_cnt - step3_cnt == 3702
    assert step4_cnt == deliv_cnt + canc_cnt + ref_cnt
    assert deliv_cnt == 316981

    # Verify exported Parquet matches orders_fact exactly.
    assert PARQUET_PATH.exists(), "app/data/orders_fact.parquet must exist"
    pq_path = str(PARQUET_PATH.resolve()).replace("\\", "/")
    pq_cnt = cleaned_con.execute(f"SELECT COUNT(*) FROM read_parquet('{pq_path}')").fetchone()[0]
    assert pq_cnt == deliv_cnt


def test_all_refunds_match_and_inherit_original_attributes(
    cleaned_con: duckdb.DuckDBPyConnection,
) -> None:
    raw_ref_cnt = cleaned_con.execute("SELECT COUNT(*) FROM refunds_raw").fetchone()[0]
    clean_ref_cnt = cleaned_con.execute("SELECT COUNT(*) FROM refunds_clean").fetchone()[0]
    assert raw_ref_cnt == clean_ref_cnt == 10005

    mismatches = cleaned_con.execute(
        """
        SELECT COUNT(*)
        FROM refunds_clean r
        JOIN orders_fact o ON r.original_order_id = o.order_id
        WHERE r.created_at_ist <> o.created_at_ist
           OR r.city <> o.city
           OR r.experiment_group <> o.experiment_group
           OR r.is_night <> o.is_night
           OR r.since_launch <> o.since_launch
           OR r.refund_amount <= 0
        """
    ).fetchone()[0]
    assert mismatches == 0


def test_unknown_city_fails(tmp_path: Path) -> None:
    ds = _write_synthetic_dataset(tmp_path, [_base_order(city="Pune")])
    con = duckdb.connect(":memory:")
    try:
        load_raw_tables(con, ds)
        with pytest.raises(ValueError, match="Unknown city"):
            run_cleaning(con)
    finally:
        con.close()


def test_unknown_timestamp_format_fails(tmp_path: Path) -> None:
    ds = _write_synthetic_dataset(tmp_path, [_base_order(created_at="28/09/2026 01:00")])
    con = duckdb.connect(":memory:")
    try:
        load_raw_tables(con, ds)
        with pytest.raises(ValueError, match="Unknown timestamp"):
            run_cleaning(con)
    finally:
        con.close()


def test_duplicate_business_column_conflict_fails(tmp_path: Path) -> None:
    ds = _write_synthetic_dataset(
        tmp_path,
        [
            _base_order(gmv="500.0"),
            _base_order(gmv="550.0", source_system="legacy_pos"),
        ],
    )
    con = duckdb.connect(":memory:")
    try:
        load_raw_tables(con, ds)
        with pytest.raises(ValueError, match="disagree on business columns"):
            run_cleaning(con)
    finally:
        con.close()


def test_unmatched_refund_fails(tmp_path: Path) -> None:
    ds = _write_synthetic_dataset(
        tmp_path,
        [
            _base_order(order_id="O0000001"),
            _base_order(
                order_id="O9999999-R",
                status="REFUNDED",
                gmv="-100.0",
                delivery_fee="0.0",
                delivered_minutes="",
            ),
        ],
    )
    con = duckdb.connect(":memory:")
    try:
        load_raw_tables(con, ds)
        with pytest.raises(ValueError, match="Refund match failure"):
            run_cleaning(con)
    finally:
        con.close()


def test_empty_store_night_counted_in_total_store_cost(tmp_path: Path) -> None:
    # Two night-enabled stores on 2026-09-28, but only SMUM00 gets a night order.
    # Total night store cost must be 2 * 2300 = 4600, and Q6 must deduct all 4600.
    ds = _write_synthetic_dataset(
        tmp_path,
        orders_rows=[
            _base_order(
                order_id="O0000001",
                store_id="SMUM00",
                created_at="2026-09-28 01:00:00",
                gmv="500.0",
                discount="0.0",
                delivery_fee="25.0",
            )
        ],
        stores_rows=[
            {"store_id": "SMUM00", "city": "Mumbai", "night_enabled": True},
            {"store_id": "SMUM01", "city": "Mumbai", "night_enabled": True},
        ],
    )
    con = duckdb.connect(":memory:")
    try:
        load_raw_tables(con, ds)
        run_cleaning(con)

        sn = con.execute(
            "SELECT COUNT(*), SUM(CASE WHEN delivered_night_orders = 0 THEN 1 ELSE 0 END), "
            "SUM(night_store_cost_total) FROM store_nights"
        ).fetchone()
        assert sn == (2, 1, 4600.0)

        # Q6 contribution per night order = (0.22*500 + 25 - 58 - 7 - 4600) / 1 = -4530.00
        q_results = {item["qid"]: item["df"] for item in run_questions(con)}
        q6 = q_results["Q6"]
        night_contrib = float(q6.loc[q6["period"] == "Night", "contribution_per_order"].iloc[0])
        assert night_contrib == pytest.approx(-4530.0, abs=1e-6)
    finally:
        con.close()


def test_legacy_pos_utc_boundary_becomes_launch_night_hour0(tmp_path: Path) -> None:
    """2026-09-27T18:30:00Z must become 2026-09-28 00:00:00 IST (night, since_launch, hour-0 rider cost)."""
    ds = _write_synthetic_dataset(
        tmp_path,
        orders_rows=[
            _base_order(
                order_id="O0000001",
                created_at="2026-09-27T18:30:00Z",
                source_system="legacy_pos",
            )
        ],
    )
    con = duckdb.connect(":memory:")
    try:
        load_raw_tables(con, ds)
        run_cleaning(con)

        row = con.execute(
            """
            SELECT created_at_ist, order_date, ist_hour, hour_band, is_night,
                   since_launch, week, rider_cost
            FROM orders_fact
            """
        ).fetchone()

        assert row[0] == dt.datetime(2026, 9, 28, 0, 0, 0)
        assert row[1] == dt.date(2026, 9, 28)
        assert row[2] == 0
        assert row[3] == "Night 00-04"
        assert row[4] is True
        assert row[5] is True
        assert row[6] == 9
        assert float(row[7]) == pytest.approx(58.0, abs=1e-6)
    finally:
        con.close()
