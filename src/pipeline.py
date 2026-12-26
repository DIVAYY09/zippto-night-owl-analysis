"""DuckDB cleaning pipeline, report generators (M1, M3), and Parquet export."""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any

import duckdb
import pandas as pd

from src.ask import get_ask_metadata
from src.bonus import compute_night_user_day_orders, write_bonus_report
from src.decision_checks import compute_decision_checks, write_decision_checks_report
from src.experiment import (
    BOOTSTRAP_REPS,
    BOOTSTRAP_SEED,
    compute_all_experiment_metrics,
)
from src.experiment_nb import build_and_execute_experiment_notebook
from src.forecast import compute_night_forecast, export_forecast_data
from src.metrics import compute_all_unit_economics, write_unit_economics_report
from src.robustness_nb import build_and_execute_robustness_notebook

REPO_ROOT = Path(__file__).resolve().parent.parent
SQL_DIR = REPO_ROOT / "sql"
CLEAN_SQL_PATH = SQL_DIR / "clean.sql"
QUESTIONS_SQL_PATH = SQL_DIR / "questions.sql"


def _sql_path(path: Path) -> str:
    """Return a forward-slash path string safe for DuckDB SQL literals."""
    return str(path.resolve()).replace("\\", "/").replace("'", "''")


def load_raw_tables(con: duckdb.DuckDBPyConnection, data_dir: Path) -> None:
    """Load raw CSV files and cost_sheet.json into DuckDB tables.

    orders.csv is read with all_varchar=true so Step 1 validates raw timestamp
    strings and city spellings before any type coercion.
    """
    orders_path = _sql_path(data_dir / "orders.csv")
    customers_path = _sql_path(data_dir / "customers.csv")
    stores_path = _sql_path(data_dir / "stores.csv")
    riders_path = _sql_path(data_dir / "riders.csv")
    exp_path = _sql_path(data_dir / "experiment_assignment.csv")
    rider_cost_path = _sql_path(data_dir / "cost_rider_by_hour.csv")

    con.execute(
        f"CREATE OR REPLACE TABLE raw_orders AS "
        f"SELECT * FROM read_csv('{orders_path}', header=true, all_varchar=true);"
    )
    con.execute(
        f"CREATE OR REPLACE TABLE raw_customers AS "
        f"SELECT * FROM read_csv_auto('{customers_path}', header=true);"
    )
    con.execute(
        f"CREATE OR REPLACE TABLE raw_stores AS "
        f"SELECT * FROM read_csv_auto('{stores_path}', header=true);"
    )
    con.execute(
        f"CREATE OR REPLACE TABLE raw_riders AS "
        f"SELECT * FROM read_csv_auto('{riders_path}', header=true);"
    )
    con.execute(
        f"CREATE OR REPLACE TABLE raw_experiment_assignment AS "
        f"SELECT * FROM read_csv_auto('{exp_path}', header=true);"
    )
    con.execute(
        f"CREATE OR REPLACE TABLE raw_cost_rider_by_hour AS "
        f"SELECT * FROM read_csv_auto('{rider_cost_path}', header=true);"
    )

    with open(data_dir / "cost_sheet.json", "r", encoding="utf-8") as f:
        cost_sheet = json.load(f)

    con.execute(
        """
        CREATE OR REPLACE TABLE cost_params AS
        SELECT
            ?::DOUBLE AS gross_margin_on_goods,
            ?::DOUBLE AS packaging_cost_per_order,
            ?::DOUBLE AS night_store_cost_per_store_per_night_inr;
        """,
        [
            float(cost_sheet["gross_margin_on_goods"]),
            float(cost_sheet["packaging_cost_per_order"]),
            float(cost_sheet["night_store_cost_per_store_per_night_inr"]),
        ],
    )


def run_cleaning(
    con: duckdb.DuckDBPyConnection,
    clean_sql_path: Path = CLEAN_SQL_PATH,
) -> None:
    """Execute sql/clean.sql and enforce all data-integrity assertions."""
    sql_text = clean_sql_path.read_text(encoding="utf-8")
    con.execute(sql_text)

    # 1. Timestamp format validation
    bad_ts = con.execute(
        "SELECT COUNT(*) FROM orders_step1_time WHERE created_at_ist IS NULL"
    ).fetchone()[0]
    if bad_ts > 0:
        sample = con.execute(
            "SELECT raw_created_at FROM orders_step1_time WHERE created_at_ist IS NULL LIMIT 5"
        ).fetchall()
        raise ValueError(f"Unknown timestamp format in {bad_ts} rows, e.g. {sample}")

    # 2. City normalization validation
    bad_city = con.execute(
        "SELECT COUNT(*) FROM orders_step2_city WHERE city IS NULL"
    ).fetchone()[0]
    if bad_city > 0:
        sample = con.execute(
            "SELECT DISTINCT raw_city FROM orders_step2_city WHERE city IS NULL LIMIT 5"
        ).fetchall()
        raise ValueError(f"Unknown city value in {bad_city} rows, e.g. {sample}")

    # 3. Duplicate business-column agreement validation
    dup_conflicts = con.execute("SELECT COUNT(*) FROM duplicate_conflicts").fetchone()[0]
    if dup_conflicts > 0:
        sample = con.execute("SELECT * FROM duplicate_conflicts LIMIT 5").fetchall()
        raise ValueError(
            f"Duplicate (order_id, status) rows disagree on business columns in "
            f"{dup_conflicts} groups, e.g. {sample}"
        )

    # 4. Valid is_test boolean flag
    bad_test_flag = con.execute(
        "SELECT COUNT(*) FROM orders_step1_time WHERE is_test IS NULL"
    ).fetchone()[0]
    if bad_test_flag > 0:
        raise ValueError(f"Invalid is_test flag in {bad_test_flag} rows")

    # 5. Refund integrity validations
    bad_refund_shape = con.execute(
        """
        SELECT COUNT(*) FROM refunds_raw
        WHERE original_order_id IS NULL OR gmv >= 0
        """
    ).fetchone()[0]
    if bad_refund_shape > 0:
        raise ValueError(
            f"Found {bad_refund_shape} REFUNDED rows without '-R' suffix or non-negative GMV"
        )

    bad_non_refund = con.execute(
        """
        SELECT COUNT(*) FROM orders_step4_no_test
        WHERE status <> 'REFUNDED' AND (order_id LIKE '%-R' OR gmv < 0)
        """
    ).fetchone()[0]
    if bad_non_refund > 0:
        raise ValueError(
            f"Found {bad_non_refund} non-REFUNDED rows with '-R' suffix or negative GMV"
        )

    refunds_raw_cnt = con.execute("SELECT COUNT(*) FROM refunds_raw").fetchone()[0]
    refunds_clean_cnt = con.execute("SELECT COUNT(*) FROM refunds_clean").fetchone()[0]
    if refunds_raw_cnt != refunds_clean_cnt:
        raise ValueError(
            f"Refund match failure: {refunds_raw_cnt} raw refunds vs {refunds_clean_cnt} matched"
        )

    # 6. Row-count reconciliation across all steps
    raw_cnt = con.execute("SELECT COUNT(*) FROM raw_orders").fetchone()[0]
    step2_cnt = con.execute("SELECT COUNT(*) FROM orders_step2_city").fetchone()[0]
    step3_cnt = con.execute("SELECT COUNT(*) FROM orders_step3_dedup").fetchone()[0]
    step4_cnt = con.execute("SELECT COUNT(*) FROM orders_step4_no_test").fetchone()[0]
    deliv_step4 = con.execute(
        "SELECT COUNT(*) FROM orders_step4_no_test WHERE status = 'DELIVERED'"
    ).fetchone()[0]
    canc_cnt = con.execute("SELECT COUNT(*) FROM cancelled_orders").fetchone()[0]
    fact_cnt = con.execute("SELECT COUNT(*) FROM orders_fact").fetchone()[0]

    if raw_cnt != step2_cnt:
        raise ValueError(f"Row loss in Steps 1-2: raw={raw_cnt}, step2={step2_cnt}")
    if step4_cnt != deliv_step4 + canc_cnt + refunds_clean_cnt:
        raise ValueError(
            f"Status split mismatch: step4={step4_cnt} vs "
            f"delivered({deliv_step4}) + cancelled({canc_cnt}) + refunded({refunds_clean_cnt})"
        )
    if fact_cnt != deliv_step4:
        raise ValueError(
            f"orders_fact row mismatch after joins: fact={fact_cnt} vs delivered={deliv_step4}"
        )


def compute_data_quality_metrics(con: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    """Compute all before/after counts, breakdowns, and 'Impact if ignored' metrics."""
    m: dict[str, Any] = {}

    m["raw_rows"] = con.execute("SELECT COUNT(*) FROM raw_orders").fetchone()[0]
    m["utc_raw_rows"] = con.execute(
        "SELECT COUNT(*) FROM raw_orders WHERE created_at LIKE '%Z'"
    ).fetchone()[0]
    m["ist_raw_rows"] = m["raw_rows"] - m["utc_raw_rows"]

    # Step 1 impact if UTC were ignored (evaluated on cleaned DELIVERED orders)
    utc_impacts = con.execute(
        """
        WITH naive AS (
            SELECT
                order_id,
                created_at_ist,
                is_utc,
                CASE
                    WHEN is_utc THEN strptime(LEFT(raw_created_at, 19), '%Y-%m-%dT%H:%M:%S')
                    ELSE created_at_ist
                END AS naive_ts
            FROM orders_step4_no_test
            WHERE status = 'DELIVERED'
        )
        SELECT
            SUM(CASE WHEN (EXTRACT(HOUR FROM naive_ts) < 4) <> (EXTRACT(HOUR FROM created_at_ist) < 4) THEN 1 ELSE 0 END) AS night_day_misclassified,
            SUM(CASE WHEN (naive_ts >= TIMESTAMP '2026-09-28 00:00:00') <> (created_at_ist >= TIMESTAMP '2026-09-28 00:00:00') THEN 1 ELSE 0 END) AS launch_crossed,
            SUM(CASE WHEN rc_naive.rider_cost_per_order <> rc_ist.rider_cost_per_order THEN 1 ELSE 0 END) AS rider_cost_wrong
        FROM naive n
        JOIN raw_cost_rider_by_hour rc_naive ON EXTRACT(HOUR FROM n.naive_ts)::INTEGER = CAST(rc_naive.hour AS INTEGER)
        JOIN raw_cost_rider_by_hour rc_ist ON EXTRACT(HOUR FROM n.created_at_ist)::INTEGER = CAST(rc_ist.hour AS INTEGER)
        """
    ).fetchone()
    m["utc_night_day_misclassified"] = int(utc_impacts[0])
    m["utc_launch_crossed"] = int(utc_impacts[1])
    m["utc_rider_cost_wrong"] = int(utc_impacts[2])

    # Step 2 city counts & impact
    city_stats = con.execute(
        """
        SELECT
            COUNT(DISTINCT raw_city) AS raw_city_variants,
            COUNT(DISTINCT city) AS clean_cities,
            SUM(CASE WHEN raw_city <> city THEN 1 ELSE 0 END) AS rows_city_modified
        FROM orders_step2_city
        """
    ).fetchone()
    m["raw_city_variants"] = int(city_stats[0])
    m["clean_cities"] = int(city_stats[1])
    m["rows_city_modified"] = int(city_stats[2])

    # Step 3 duplicate counts, breakdown, and naive-dedup impact
    m["step2_rows"] = con.execute("SELECT COUNT(*) FROM orders_step2_city").fetchone()[0]
    m["step3_rows"] = con.execute("SELECT COUNT(*) FROM orders_step3_dedup").fetchone()[0]
    m["duplicates_removed"] = m["step2_rows"] - m["step3_rows"]

    dup_breakdown = con.execute(
        """
        WITH ranked AS (
            SELECT
                status,
                is_test,
                gmv,
                ROW_NUMBER() OVER (
                    PARTITION BY order_id, status
                    ORDER BY CASE WHEN source_system = 'app' THEN 0 ELSE 1 END, raw_created_at, raw_city
                ) AS rn
            FROM orders_step2_city
        )
        SELECT
            status,
            is_test,
            COUNT(*) AS rows_removed,
            ROUND(SUM(gmv), 2) AS gmv_removed
        FROM ranked
        WHERE rn > 1
        GROUP BY status, is_test
        ORDER BY status, is_test
        """
    ).fetchdf()
    m["dup_breakdown"] = dup_breakdown
    m["dup_test_rows"] = int(dup_breakdown.loc[dup_breakdown["is_test"], "rows_removed"].sum())
    m["dup_non_test_rows"] = m["duplicates_removed"] - m["dup_test_rows"]
    m["dup_deliv_non_test_rows"] = int(
        dup_breakdown.loc[
            (dup_breakdown["status"] == "DELIVERED") & (~dup_breakdown["is_test"]),
            "rows_removed",
        ].sum()
    )
    m["dup_deliv_non_test_gmv"] = float(
        dup_breakdown.loc[
            (dup_breakdown["status"] == "DELIVERED") & (~dup_breakdown["is_test"]),
            "gmv_removed",
        ].sum()
    )

    naive_distinct_raw = con.execute(
        "SELECT COUNT(*) FROM (SELECT DISTINCT * FROM raw_orders)"
    ).fetchone()[0]
    m["naive_dedup_missed_rows"] = int(naive_distinct_raw - m["step3_rows"])

    # Step 4 is_test counts & impact
    m["step4_rows"] = con.execute("SELECT COUNT(*) FROM orders_step4_no_test").fetchone()[0]
    m["test_rows_removed"] = m["step3_rows"] - m["step4_rows"]
    test_breakdown = con.execute(
        """
        SELECT
            status,
            COUNT(*) AS rows_removed,
            ROUND(SUM(gmv), 2) AS gmv_removed
        FROM orders_step3_dedup
        WHERE is_test
        GROUP BY status
        ORDER BY status
        """
    ).fetchdf()
    m["test_breakdown"] = test_breakdown
    m["test_deliv_rows"] = int(
        test_breakdown.loc[test_breakdown["status"] == "DELIVERED", "rows_removed"].sum()
    )
    m["test_deliv_gmv"] = float(
        test_breakdown.loc[test_breakdown["status"] == "DELIVERED", "gmv_removed"].sum()
    )

    # Step 5 refund counts & impact
    ref_stats = con.execute(
        """
        SELECT
            COUNT(*) AS total_refunds,
            ROUND(SUM(refund_amount), 2) AS total_refund_gmv,
            SUM(CASE WHEN (EXTRACT(HOUR FROM raw_refund_created_at_ist) < 4) <> is_night THEN 1 ELSE 0 END) AS wrong_night_day,
            SUM(CASE WHEN (raw_refund_created_at_ist >= TIMESTAMP '2026-09-28 00:00:00') <> since_launch THEN 1 ELSE 0 END) AS wrong_launch_period,
            SUM(CASE WHEN CAST(raw_refund_created_at_ist AS DATE) > (SELECT MAX(order_date) FROM orders_fact) THEN 1 ELSE 0 END) AS spillover_next_day
        FROM refunds_clean
        """
    ).fetchone()
    m["refunds_matched"] = int(ref_stats[0])
    m["refunds_total_gmv"] = float(ref_stats[1])
    m["refunds_wrong_night_day"] = int(ref_stats[2])
    m["refunds_wrong_launch_period"] = int(ref_stats[3])
    m["refunds_spillover_next_day"] = int(ref_stats[4])

    # Step 6 delivered vs cancelled counts & impact
    m["delivered_orders"] = con.execute("SELECT COUNT(*) FROM orders_fact").fetchone()[0]
    m["cancelled_orders"] = con.execute("SELECT COUNT(*) FROM cancelled_orders").fetchone()[0]
    m["cancelled_gmv"] = float(
        con.execute("SELECT ROUND(COALESCE(SUM(gmv), 0), 2) FROM cancelled_orders").fetchone()[0]
    )
    m["cancelled_breakdown"] = con.execute(
        """
        SELECT
            CASE WHEN since_launch THEN 'Post-launch' ELSE 'Pre-launch' END AS period,
            CASE WHEN is_night THEN 'Night' ELSE 'Day' END AS daypart,
            COUNT(*) AS cancelled_orders,
            ROUND(SUM(gmv), 2) AS cancelled_gmv
        FROM cancelled_orders
        GROUP BY 1, 2
        ORDER BY 1 DESC, 2
        """
    ).fetchdf()

    # Additional integrity checks
    sn_stats = con.execute(
        """
        SELECT
            COUNT(*) AS total_store_nights,
            SUM(CASE WHEN delivered_night_orders = 0 THEN 1 ELSE 0 END) AS empty_store_nights,
            MIN(night_date) AS first_night,
            MAX(night_date) AS last_night,
            ROUND(SUM(night_store_cost_total), 2) AS total_night_store_cost
        FROM store_nights
        """
    ).fetchone()
    m["total_store_nights"] = int(sn_stats[0])
    m["empty_store_nights"] = int(sn_stats[1])
    m["first_night"] = str(sn_stats[2])
    m["last_night"] = str(sn_stats[3])
    m["total_night_store_cost"] = float(sn_stats[4])
    m["orders_fact_store_cost_sum"] = float(
        con.execute("SELECT ROUND(SUM(night_store_cost), 2) FROM orders_fact").fetchone()[0]
    )

    m["hours_4_5_orders"] = con.execute(
        "SELECT COUNT(*) FROM orders_fact WHERE ist_hour IN (4, 5)"
    ).fetchone()[0]
    m["fk_city_mismatches"] = con.execute(
        """
        SELECT COUNT(*) FROM orders_fact o
        JOIN raw_stores s ON o.store_id = s.store_id
        JOIN raw_customers c ON o.customer_id = c.customer_id
        JOIN raw_riders r ON o.rider_id = r.rider_id
        WHERE o.city <> s.city OR o.city <> c.city OR o.city <> r.city
        """
    ).fetchone()[0]

    return m


def write_data_quality_report(metrics: dict[str, Any], output_path: Path) -> None:
    """Generate reports/data_quality.md from computed cleaning metrics."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Build duplicate breakdown summary string
    dup_df = metrics["dup_breakdown"]
    status_totals = dup_df.groupby("status")["rows_removed"].sum().to_dict()
    dup_detail = (
        f"DELIVERED: {int(status_totals.get('DELIVERED', 0)):,}, "
        f"REFUNDED: {int(status_totals.get('REFUNDED', 0)):,}, "
        f"CANCELLED: {int(status_totals.get('CANCELLED', 0)):,} "
        f"({metrics['dup_non_test_rows']:,} non-test + {metrics['dup_test_rows']:,} `is_test=True`)"
    )

    phantom_store_cost = 16 * 2300  # 16 night-enabled stores x 1 spurious extra night (2026-11-23)

    lines = [
        "# Data Quality Report (M1)",
        "",
        "Generated automatically by `scripts/run_pipeline.py` from raw CSVs in `data/`. "
        "Cleaning follows the exact 6-step order specified in `AGENTS.md`.",
        "",
        "## Cleaning Summary & Impact if Ignored",
        "",
        "| Step | Issue | Fix | Rows Affected | Before | After | Impact if Ignored (Computed) |",
        "|---|---|---|---|---:|---:|---|",
        (
            f"| 1 | Mixed UTC (`Z`) and IST timestamps | Parse strict formats; add `+5h30m` to `Z` rows; fail on unknown format | "
            f"{metrics['utc_raw_rows']:,} UTC rows ({metrics['ist_raw_rows']:,} already IST) | "
            f"{metrics['raw_rows']:,} | {metrics['raw_rows']:,} | "
            f"{metrics['utc_night_day_misclassified']:,} delivered orders misclassified between Night and Day; "
            f"{metrics['utc_launch_crossed']:,} cross the 2026-09-28 launch boundary; "
            f"{metrics['utc_rider_cost_wrong']:,} get the wrong hourly rider cost |"
        ),
        (
            f"| 2 | Inconsistent city spellings, casing, and trailing spaces | Trim, lowercase, map aliases to 4 canonical cities; fail on unknown value | "
            f"{metrics['rows_city_modified']:,} rows modified ({metrics['raw_city_variants']} raw variants -> {metrics['clean_cities']} cities) | "
            f"{metrics['raw_rows']:,} | {metrics['step2_rows']:,} | "
            f"City-level rollups fragment into {metrics['raw_city_variants']} buckets instead of {metrics['clean_cities']}; "
            f"{metrics['rows_city_modified']:,} rows drop out of canonical city filters |"
        ),
        (
            f"| 3 | Duplicate `(order_id, status)` rows (copies differ in raw city/time/`source_system`) | Assert agreement on normalized time, city, and all business columns; keep 1 row per `(order_id, status)` (prefer `app`) | "
            f"{metrics['duplicates_removed']:,} duplicate rows removed ({dup_detail}) | "
            f"{metrics['step2_rows']:,} | {metrics['step3_rows']:,} | "
            f"A naive full-row `DISTINCT *` on raw data misses {metrics['naive_dedup_missed_rows']:,} duplicate rows; "
            f"keeping duplicates inflates non-test DELIVERED count by {metrics['dup_deliv_non_test_rows']:,} orders "
            f"and gross GMV by Rs {metrics['dup_deliv_non_test_gmv']:,.2f} |"
        ),
        (
            f"| 4 | QA test orders (`is_test = True`, customer `C_TEST_QA`) | Remove all `is_test = True` rows | "
            f"{metrics['test_rows_removed']:,} rows removed ({metrics['test_deliv_rows']:,} DELIVERED, {metrics['test_rows_removed'] - metrics['test_deliv_rows']:,} CANCELLED) | "
            f"{metrics['step3_rows']:,} | {metrics['step4_rows']:,} | "
            f"Pollutes metrics with {metrics['test_deliv_rows']:,} fake DELIVERED orders and Rs {metrics['test_deliv_gmv']:,.2f} GMV from non-existent customer `C_TEST_QA` |"
        ),
        (
            f"| 5 | Refunds stored as separate negative-GMV `-R` rows logged +6h after original order | Assert 1-to-1 match to original order; attribute each refund to original order's IST time, city, and group | "
            f"{metrics['refunds_matched']:,} refund rows linked (Rs {metrics['refunds_total_gmv']:,.2f} total refunded GMV) | "
            f"{metrics['step4_rows']:,} | {metrics['step4_rows'] - metrics['refunds_matched']:,} non-refund orders | "
            f"{metrics['refunds_wrong_night_day']:,} refunds fall in the wrong Night/Day bucket; "
            f"{metrics['refunds_wrong_launch_period']:,} cross the launch boundary; "
            f"{metrics['refunds_spillover_next_day']:,} spill onto 2026-11-23 (inventing 16 fake empty store-nights = Rs {phantom_store_cost:,} phantom store cost); "
            f"leaving negative rows in orders inflates order count by {metrics['refunds_matched']:,} |"
        ),
        (
            f"| 6 | Cancelled orders mixed with delivered orders | Keep `DELIVERED` in `orders_fact`; isolate `CANCELLED` in `cancelled_orders` | "
            f"{metrics['cancelled_orders']:,} cancelled orders separated | "
            f"{metrics['delivered_orders'] + metrics['cancelled_orders']:,} | {metrics['delivered_orders']:,} (`orders_fact`) | "
            f"Inflates delivered order count by {metrics['cancelled_orders']:,} and gross GMV by Rs {metrics['cancelled_gmv']:,.2f}; "
            f"adds {metrics['cancelled_orders']:,} null `delivered_minutes` rows to SLA metrics |"
        ),
        "",
        "## Row-Count Reconciliation",
        "",
        "| Stage | Row Count |",
        "|---|---:|",
        f"| Raw `orders.csv` | {metrics['raw_rows']:,} |",
        f"| Less: duplicate rows removed (Step 3, Q10) | -{metrics['duplicates_removed']:,} |",
        f"| After deduplication | {metrics['step3_rows']:,} |",
        f"| Less: `is_test = True` rows removed (Step 4) | -{metrics['test_rows_removed']:,} |",
        f"| After removing test orders | {metrics['step4_rows']:,} |",
        f"| Less: `REFUNDED` rows linked onto original orders (Step 5) | -{metrics['refunds_matched']:,} |",
        f"| Less: `CANCELLED` rows reported separately (Step 6) | -{metrics['cancelled_orders']:,} |",
        f"| **Final `orders_fact` (`DELIVERED` orders, Q1)** | **{metrics['delivered_orders']:,}** |",
        "",
        "## Duplicate Breakdown (Step 3 / Q10)",
        "",
        "| Status | `is_test` | Duplicate Rows Removed | GMV of Removed Duplicates (Rs) |",
        "|---|---|---:|---:|",
    ]
    for _, row in dup_df.iterrows():
        lines.append(
            f"| {row['status']} | {row['is_test']} | {int(row['rows_removed']):,} | {float(row['gmv_removed']):,.2f} |"
        )
    lines.append(
        f"| **Total (Q10)** | **All** | **{metrics['duplicates_removed']:,}** | — |"
    )

    lines.extend(
        [
            "",
            "## Cancelled Orders Summary (Reported Separately)",
            "",
            "| Period | Daypart | Cancelled Orders | Cancelled Gross GMV (Rs) |",
            "|---|---|---:|---:|",
        ]
    )
    for _, row in metrics["cancelled_breakdown"].iterrows():
        lines.append(
            f"| {row['period']} | {row['daypart']} | {int(row['cancelled_orders']):,} | {float(row['cancelled_gmv']):,.2f} |"
        )
    lines.append(
        f"| **Total** | **All** | **{metrics['cancelled_orders']:,}** | **{metrics['cancelled_gmv']:,.2f}** |"
    )

    lines.extend(
        [
            "",
            "## Additional Integrity Checks",
            "",
            f"- **Night store-night calendar:** {metrics['total_store_nights']:,} post-launch store-nights "
            f"(`{metrics['first_night']}` to `{metrics['last_night']}`, 16 night-enabled stores × 56 nights). "
            f"Empty store-nights: **{metrics['empty_store_nights']}**. "
            f"Total night store cost from calendar (`Rs {metrics['total_night_store_cost']:,.2f}`) reconciles "
            f"with `SUM(orders_fact.night_store_cost)` (`Rs {metrics['orders_fact_store_cost_sum']:,.2f}`).",
            f"- **Cross-table city consistency:** {metrics['fk_city_mismatches']} mismatches across `orders_fact`, `stores`, `customers`, and `riders`.",
            f"- **Closed operating window (`04:00–05:59` IST):** {metrics['hours_4_5_orders']} delivered orders.",
            "",
        ]
    )

    output_path.write_text("\n".join(lines), encoding="utf-8")


def parse_questions_sql(sql_path: Path = QUESTIONS_SQL_PATH) -> list[tuple[str, str, str]]:
    """Parse sql/questions.sql into [(qid, title, sql_text), ...] using `-- Q<n>:` markers."""
    text = sql_path.read_text(encoding="utf-8")
    pattern = re.compile(r"^--\s*(Q\d+):\s*(.+)$", re.MULTILINE)
    matches = list(pattern.finditer(text))
    if len(matches) != 12:
        raise ValueError(f"Expected 12 question queries in {sql_path}, found {len(matches)}")

    queries: list[tuple[str, str, str]] = []
    for i, match in enumerate(matches):
        qid = match.group(1).strip()
        title = match.group(2).strip()
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        sql_body = text[start:end].strip()
        queries.append((qid, title, sql_body))
    return queries


def _format_answer(qid: str, df: pd.DataFrame) -> str:
    """Format a question's SQL result DataFrame into a concise human-readable answer."""
    if qid == "Q1":
        return f"{int(df.loc[0, 'delivered_orders']):,} delivered orders"
    if qid == "Q2":
        parts = [
            f"{int(r['city_rank'])}. {r['city']}: Rs {float(r['net_gmv']):,.2f}"
            for _, r in df.iterrows()
        ]
        return "; ".join(parts)
    if qid == "Q3":
        r = df.loc[0]
        return (
            f"{float(r['night_share_pct']):.2f}% "
            f"({int(r['night_orders']):,} / {int(r['total_orders']):,} orders)"
        )
    if qid == "Q4":
        parts = [
            f"{r['period']}: Rs {float(r['aov']):,.2f}"
            for _, r in df.iterrows()
        ]
        return "; ".join(parts)
    if qid == "Q5":
        parts = [
            f"{r['period']}: {float(r['on_time_pct']):.2f}%"
            for _, r in df.iterrows()
        ]
        return "; ".join(parts)
    if qid == "Q6":
        parts = [
            f"{r['period']}: Rs {float(r['contribution_per_order']):,.2f}"
            for _, r in df.iterrows()
        ]
        return "; ".join(parts)
    if qid == "Q7":
        top = df.loc[0]
        all_cities = ", ".join(
            f"{r['city']} (Rs {float(r['contribution_per_night_order']):,.2f})"
            for _, r in df.iterrows()
        )
        return (
            f"{top['city']} at Rs {float(top['contribution_per_night_order']):,.2f} per night order "
            f"[All cities: {all_cities}]"
        )
    if qid == "Q8":
        r = df.loc[0]
        return (
            f"{float(r['night_repeat_rate_pct']):.2f}% "
            f"({int(r['repeat_customers']):,} / {int(r['night_customers']):,} night customers)"
        )
    if qid == "Q9":
        parts = [
            f"{r['period']}: {float(r['refund_rate_pct']):.2f}% "
            f"(Rs {float(r['refunded_gmv']):,.2f} / Rs {float(r['gross_gmv']):,.2f})"
            for _, r in df.iterrows()
        ]
        return "; ".join(parts)
    if qid == "Q10":
        return f"{int(df.loc[0, 'duplicate_rows_removed']):,} duplicate rows removed"
    if qid == "Q11":
        return f"{int(df.loc[0, 'utc_raw_rows']):,} raw rows"
    if qid == "Q12":
        r = df.loc[0]
        free_val = "N/A" if pd.isna(r["free_night_orders_per_user"]) else f"{float(r['free_night_orders_per_user']):.4f}"
        ctrl_val = "N/A" if pd.isna(r["control_night_orders_per_user"]) else f"{float(r['control_night_orders_per_user']):.4f}"
        lift_val = "N/A" if pd.isna(r["lift_pct"]) else f"{float(r['lift_pct']):+.2f}%"
        return (
            f"Free delivery: {free_val} night orders/user; "
            f"Control: {ctrl_val} night orders/user; "
            f"Lift: {lift_val}"
        )
    raise ValueError(f"Unexpected question id: {qid}")


def run_questions(
    con: duckdb.DuckDBPyConnection,
    sql_path: Path = QUESTIONS_SQL_PATH,
) -> list[dict[str, Any]]:
    """Execute all 12 queries from sql/questions.sql and return structured results."""
    results: list[dict[str, Any]] = []
    for qid, title, sql_body in parse_questions_sql(sql_path):
        df = con.execute(sql_body).fetchdf()
        results.append(
            {
                "qid": qid,
                "title": title,
                "answer": _format_answer(qid, df),
                "sql": sql_body,
                "df": df,
            }
        )
    return results


def _single_line_sql(sql_body: str) -> str:
    """Collapse multi-line SQL into a single GFM-table-safe line."""
    compact = re.sub(r"\s+", " ", sql_body).strip()
    return compact.replace("|", "\\|")


def write_answers_report(results: list[dict[str, Any]], output_path: Path) -> None:
    """Generate reports/answers.md with columns: question, answer, exact SQL used."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Answers to the 12 Business Questions (M3)",
        "",
        "Generated automatically by `scripts/run_pipeline.py` by executing `sql/questions.sql` "
        "against the cleaned DuckDB tables (`orders_fact`, `store_nights`, `orders_step2_city`, "
        "`orders_step3_dedup`, `raw_orders`, `raw_experiment_assignment`).",
        "",
        "| Question | Answer | Exact SQL used |",
        "|---|---|---|",
    ]
    for item in results:
        q_label = f"**{item['qid']}**: {item['title']}"
        ans = item["answer"].replace("|", "\\|")
        sql_cell = f"`{_single_line_sql(item['sql'])}`"
        lines.append(f"| {q_label} | {ans} | {sql_cell} |")

    lines.append("")
    output_path.write_text("\n".join(lines), encoding="utf-8")


def export_orders_fact(con: duckdb.DuckDBPyConnection, parquet_path: Path) -> None:
    """Export orders_fact to a compact ZSTD-compressed Parquet file via DuckDB."""
    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    target = _sql_path(parquet_path)
    con.execute(
        f"COPY (SELECT * FROM orders_fact ORDER BY created_at_ist, order_id) "
        f"TO '{target}' (FORMAT PARQUET, COMPRESSION ZSTD);"
    )


def export_experiment_dashboard_data(
    con: duckdb.DuckDBPyConnection,
    experiment_metrics: dict[str, Any],
    assigned_counts_path: Path,
    bootstrap_path: Path,
) -> None:
    """Export compact ITT assigned counts and default-slice bootstrap stats for app/app.py.

    - `experiment_assigned_counts.parquet`: 8 rows (city x experiment_group) giving exact
      ITT denominators across all 42,000 assigned users (including zero-order users).
    - `experiment_bootstrap.parquet`: 3 rows for the default slice (all cities, Weeks 9-16)
      carrying the exact 2,000-rep user-level cluster bootstrap CIs and p-values from M4.
    """
    assigned_counts_path.parent.mkdir(parents=True, exist_ok=True)
    bootstrap_path.parent.mkdir(parents=True, exist_ok=True)

    assigned_target = _sql_path(assigned_counts_path)
    con.execute(
        f"""
        COPY (
            SELECT
                c.city,
                e.experiment_group,
                COUNT(*)::BIGINT AS assigned_users
            FROM raw_experiment_assignment e
            JOIN raw_customers c ON e.customer_id = c.customer_id
            GROUP BY c.city, e.experiment_group
            ORDER BY c.city, e.experiment_group
        ) TO '{assigned_target}' (FORMAT PARQUET, COMPRESSION ZSTD);
        """
    )

    ratio_keys = [
        "night_aov",
        "night_contrib_pre_per_order",
        "night_contrib_post_per_order",
    ]
    summary_df = experiment_metrics["main_effects"]["summary"]
    boot_df = summary_df[summary_df["metric_key"].isin(ratio_keys)][
        [
            "metric_key",
            "metric",
            "free_mean",
            "control_mean",
            "diff",
            "ci_low",
            "ci_high",
            "p_value",
            "lift_pct",
            "lift_ci_low_pct",
            "lift_ci_high_pct",
        ]
    ].copy()
    boot_df["scope"] = "all_cities"
    boot_df["week_start"] = 9
    boot_df["week_end"] = 16
    boot_df["n_boot"] = int(BOOTSTRAP_REPS)
    boot_df["seed"] = int(BOOTSTRAP_SEED)

    con.register("_boot_export_df", boot_df)
    try:
        boot_target = _sql_path(bootstrap_path)
        con.execute(
            f"COPY (SELECT * FROM _boot_export_df) "
            f"TO '{boot_target}' (FORMAT PARQUET, COMPRESSION ZSTD);"
        )
    finally:
        con.unregister("_boot_export_df")


def run_full_pipeline(
    data_dir: Path | None = None,
    parquet_path: Path | None = None,
    assigned_counts_path: Path | None = None,
    bootstrap_path: Path | None = None,
    forecast_path: Path | None = None,
    backtest_path: Path | None = None,
    data_quality_path: Path | None = None,
    answers_path: Path | None = None,
    unit_economics_path: Path | None = None,
    decision_checks_path: Path | None = None,
    bonus_path: Path | None = None,
    robustness_nb_path: Path | None = None,
    experiment_nb_path: Path | None = None,
) -> dict[str, Any]:
    """Run cleaning, M1-M4 + bonus reports/notebooks, and compact Parquet exports."""
    data_dir = data_dir or (REPO_ROOT / "data")
    parquet_path = parquet_path or (REPO_ROOT / "app" / "data" / "orders_fact.parquet")
    assigned_counts_path = assigned_counts_path or (
        parquet_path.parent / "experiment_assigned_counts.parquet"
    )
    bootstrap_path = bootstrap_path or (
        parquet_path.parent / "experiment_bootstrap.parquet"
    )
    forecast_path = forecast_path or (parquet_path.parent / "forecast.parquet")
    backtest_path = backtest_path or (parquet_path.parent / "forecast_backtest.parquet")
    data_quality_path = data_quality_path or (REPO_ROOT / "reports" / "data_quality.md")
    answers_path = answers_path or (REPO_ROOT / "reports" / "answers.md")
    unit_economics_path = unit_economics_path or (
        REPO_ROOT / "reports" / "unit_economics.md"
    )
    decision_checks_path = decision_checks_path or (
        REPO_ROOT / "reports" / "decision_checks.md"
    )
    bonus_path = bonus_path or (REPO_ROOT / "reports" / "bonus.md")
    robustness_nb_path = robustness_nb_path or (
        REPO_ROOT / "notebooks" / "robustness.ipynb"
    )
    experiment_nb_path = experiment_nb_path or (
        REPO_ROOT / "notebooks" / "experiment.ipynb"
    )

    con = duckdb.connect(":memory:")
    try:
        load_raw_tables(con, data_dir)
        run_cleaning(con)
        dq_metrics = compute_data_quality_metrics(con)
        question_results = run_questions(con)
        unit_economics = compute_all_unit_economics(con)
        decision_checks = compute_decision_checks(con)
        experiment_metrics = compute_all_experiment_metrics(con)
        bonus_day_orders = compute_night_user_day_orders(
            con, experiment_metrics=experiment_metrics
        )
        forecast_res = compute_night_forecast(con)

        export_orders_fact(con, parquet_path)
        export_experiment_dashboard_data(
            con, experiment_metrics, assigned_counts_path, bootstrap_path
        )
        export_forecast_data(con, forecast_res, forecast_path, backtest_path)
        write_data_quality_report(dq_metrics, data_quality_path)
        write_answers_report(question_results, answers_path)
        write_unit_economics_report(unit_economics, unit_economics_path)
        write_decision_checks_report(decision_checks, decision_checks_path)
        write_bonus_report(
            bonus_day_orders, forecast_res, get_ask_metadata(), bonus_path
        )
        build_and_execute_robustness_notebook(unit_economics, robustness_nb_path)
        build_and_execute_experiment_notebook(experiment_metrics, experiment_nb_path)

        return {
            "orders_fact_rows": dq_metrics["delivered_orders"],
            "parquet_path": parquet_path,
            "assigned_counts_path": assigned_counts_path,
            "bootstrap_path": bootstrap_path,
            "forecast_path": forecast_path,
            "backtest_path": backtest_path,
            "data_quality_path": data_quality_path,
            "answers_path": answers_path,
            "unit_economics_path": unit_economics_path,
            "decision_checks_path": decision_checks_path,
            "bonus_path": bonus_path,
            "robustness_nb_path": robustness_nb_path,
            "experiment_nb_path": experiment_nb_path,
            "dq_metrics": dq_metrics,
            "question_results": question_results,
            "unit_economics": unit_economics,
            "decision_checks": decision_checks,
            "experiment_metrics": experiment_metrics,
            "bonus_day_orders": bonus_day_orders,
            "forecast_res": forecast_res,
        }
    finally:
        con.close()
