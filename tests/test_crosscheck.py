"""Independent pandas cross-check of all 12 answers against reports/answers.md.

This test intentionally shares NO code with sql/clean.sql, sql/questions.sql, or
src/pipeline.py. It reads raw files directly from data/ and verifies every answer
reported in reports/answers.md.
"""

from __future__ import annotations

import json
from pathlib import Path
import re

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
ANSWERS_MD = REPO_ROOT / "reports" / "answers.md"

CITY_MAP = {
    "mumbai": "Mumbai",
    "bombay": "Mumbai",
    "bengaluru": "Bengaluru",
    "bangalore": "Bengaluru",
    "blr": "Bengaluru",
    "gurugram": "Gurugram",
    "gurgaon": "Gurugram",
    "hyderabad": "Hyderabad",
    "hyd": "Hyderabad",
}


def _parse_answers_md(path: Path) -> dict[str, str]:
    """Extract {Q1: answer_text, ..., Q12: answer_text} from reports/answers.md."""
    assert path.exists(), f"Missing {path}; run scripts/run_pipeline.py first."
    answers: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^\|\s*\*\*(Q\d+)\*\*:[^|]*\|\s*([^|]+?)\s*\|", line)
        if m:
            answers[m.group(1)] = m.group(2).strip()
    assert len(answers) == 12, f"Expected 12 answers in {path}, parsed {len(answers)}"
    return answers


def _recompute_all_12_in_pandas() -> dict[str, object]:
    """Independently clean raw data and compute all 12 answers in pure pandas."""
    orders = pd.read_csv(DATA_DIR / "orders.csv", dtype=str, keep_default_na=False)
    stores = pd.read_csv(DATA_DIR / "stores.csv")
    exp = pd.read_csv(DATA_DIR / "experiment_assignment.csv")
    rider_costs = pd.read_csv(DATA_DIR / "cost_rider_by_hour.csv")
    with open(DATA_DIR / "cost_sheet.json", "r", encoding="utf-8") as f:
        costs = json.load(f)

    # Q11: raw rows with UTC timestamps
    q11_utc_raw = int(orders["created_at"].str.endswith("Z").sum())

    # Step 1: Time normalization
    is_utc = orders["created_at"].str.endswith("Z")
    ts_parsed = pd.to_datetime(orders["created_at"].str.rstrip("Z"), format="mixed")
    orders["ts_ist"] = ts_parsed.where(~is_utc, ts_parsed + pd.Timedelta(hours=5, minutes=30))

    # Step 2: City normalization
    orders["city_clean"] = orders["city"].str.strip().str.lower().map(CITY_MAP)
    assert orders["city_clean"].isna().sum() == 0

    # Step 3: Deduplication on (order_id, status)
    before_dedup = len(orders)
    orders["_prio"] = (orders["source_system"] != "app").astype(int)
    dedup = (
        orders.sort_values(["order_id", "status", "_prio", "created_at", "city"])
        .drop_duplicates(subset=["order_id", "status"], keep="first")
        .drop(columns=["_prio"])
        .copy()
    )
    q10_dups_removed = before_dedup - len(dedup)

    # Step 4: Remove is_test rows
    clean = dedup[dedup["is_test"].str.lower() == "false"].copy()
    for col in ["gmv", "discount", "delivery_fee", "promised_minutes"]:
        clean[col] = clean[col].astype(float)
    clean["delivered_minutes"] = pd.to_numeric(clean["delivered_minutes"], errors="coerce")

    # Step 5: Refunds matched to original orders
    refunds = clean[clean["status"] == "REFUNDED"].copy()
    refunds["orig_order_id"] = refunds["order_id"].str.removesuffix("-R")
    refunds["refund_amount"] = refunds["gmv"].abs()
    refund_by_order = refunds.groupby("orig_order_id", as_index=False)["refund_amount"].sum()

    # Step 6: Delivered orders
    deliv = clean[clean["status"] == "DELIVERED"].copy()
    deliv = deliv.merge(
        refund_by_order, left_on="order_id", right_on="orig_order_id", how="left"
    )
    deliv["refund_amount"] = deliv["refund_amount"].fillna(0.0)
    deliv["net_gmv"] = deliv["gmv"] - deliv["refund_amount"]
    deliv["ist_hour"] = deliv["ts_ist"].dt.hour
    deliv["order_date"] = deliv["ts_ist"].dt.date
    deliv["is_night"] = deliv["ist_hour"] < 4
    deliv["since_launch"] = deliv["ts_ist"] >= pd.Timestamp("2026-09-28 00:00:00")
    deliv["is_on_time"] = deliv["delivered_minutes"] <= deliv["promised_minutes"]

    deliv = deliv.merge(rider_costs, left_on="ist_hour", right_on="hour", how="left")
    gm = float(costs["gross_margin_on_goods"])
    pkg = float(costs["packaging_cost_per_order"])
    store_night_rate = float(costs["night_store_cost_per_store_per_night_inr"])

    deliv["net_revenue"] = gm * (deliv["gmv"] - deliv["discount"]) + deliv["delivery_fee"]
    deliv["contrib_before_store"] = deliv["net_revenue"] - deliv["rider_cost_per_order"] - pkg

    # Store-night calendar (including any empty store-nights)
    launch_date = pd.Timestamp("2026-09-28").date()
    max_date = deliv["order_date"].max()
    num_nights = (max_date - launch_date).days + 1
    ne_stores = stores[stores["night_enabled"].astype(bool)]
    total_night_store_cost = len(ne_stores) * num_nights * store_night_rate
    city_night_store_cost = (
        ne_stores.groupby("city").size() * num_nights * store_night_rate
    ).to_dict()

    post = deliv[deliv["since_launch"]].copy()
    post_night = post[post["is_night"]]
    post_day = post[~post["is_night"]]

    # Q1
    q1 = len(deliv)

    # Q2: Net GMV by city since launch, ranked
    q2 = (
        post.groupby("city_clean")["net_gmv"]
        .sum()
        .sort_values(ascending=False)
        .round(2)
        .to_dict()
    )

    # Q3: Night share (%) since launch
    q3 = round(100.0 * len(post_night) / len(post), 2)

    # Q4: AOV night and day since launch
    q4 = {
        "Night": round(post_night["gmv"].sum() / len(post_night), 2),
        "Day": round(post_day["gmv"].sum() / len(post_day), 2),
    }

    # Q5: On-time % night and day since launch
    q5 = {
        "Night": round(100.0 * post_night["is_on_time"].mean(), 2),
        "Day": round(100.0 * post_day["is_on_time"].mean(), 2),
    }

    # Q6: Contribution margin per order night and day since launch
    q6 = {
        "Night": round(
            (post_night["contrib_before_store"].sum() - total_night_store_cost) / len(post_night),
            2,
        ),
        "Day": round(post_day["contrib_before_store"].sum() / len(post_day), 2),
    }

    # Q7: Contribution per night order by city (most negative first)
    q7 = {}
    for city, grp in post_night.groupby("city_clean"):
        q7[city] = round(
            (grp["contrib_before_store"].sum() - city_night_store_cost[city]) / len(grp),
            2,
        )
    q7_worst_city = min(q7, key=q7.get)

    # Q8: Night repeat rate
    cust_night_counts = post_night.groupby("customer_id").size()
    q8 = round(100.0 * (cust_night_counts >= 2).mean(), 2)

    # Q9: Refund rate night and day since launch
    q9 = {
        "Night": round(100.0 * post_night["refund_amount"].sum() / post_night["gmv"].sum(), 2),
        "Day": round(100.0 * post_day["refund_amount"].sum() / post_day["gmv"].sum(), 2),
    }

    # Q12: Experiment night orders per assigned user and lift %
    night_by_user = post_night.groupby("customer_id").size().rename("night_orders")
    exp_m = exp.merge(night_by_user, on="customer_id", how="left")
    exp_m["night_orders"] = exp_m["night_orders"].fillna(0)
    rates = exp_m.groupby("experiment_group")["night_orders"].mean()
    free_rate = float(rates["free_delivery"])
    ctrl_rate = float(rates["control"])
    lift_pct = 100.0 * (free_rate / ctrl_rate - 1.0)
    q12 = {
        "free": round(free_rate, 4),
        "control": round(ctrl_rate, 4),
        "lift_pct": round(lift_pct, 2),
    }

    return {
        "Q1": q1,
        "Q2": q2,
        "Q3": q3,
        "Q4": q4,
        "Q5": q5,
        "Q6": q6,
        "Q7": (q7_worst_city, q7),
        "Q8": q8,
        "Q9": q9,
        "Q10": q10_dups_removed,
        "Q11": q11_utc_raw,
        "Q12": q12,
    }


def test_all_12_answers_match_independent_pandas() -> None:
    md_answers = _parse_answers_md(ANSWERS_MD)
    expected = _recompute_all_12_in_pandas()

    # Q1
    assert f"{expected['Q1']:,}" in md_answers["Q1"]

    # Q2: check city order and net GMV values
    q2_expected_order = list(expected["Q2"].keys())
    for rank, city in enumerate(q2_expected_order, start=1):
        val = expected["Q2"][city]
        assert f"{rank}. {city}: Rs {val:,.2f}" in md_answers["Q2"]

    # Q3
    assert f"{expected['Q3']:.2f}%" in md_answers["Q3"]

    # Q4
    assert f"Night: Rs {expected['Q4']['Night']:,.2f}" in md_answers["Q4"]
    assert f"Day: Rs {expected['Q4']['Day']:,.2f}" in md_answers["Q4"]

    # Q5
    assert f"Night: {expected['Q5']['Night']:.2f}%" in md_answers["Q5"]
    assert f"Day: {expected['Q5']['Day']:.2f}%" in md_answers["Q5"]

    # Q6
    assert f"Night: Rs {expected['Q6']['Night']:,.2f}" in md_answers["Q6"]
    assert f"Day: Rs {expected['Q6']['Day']:,.2f}" in md_answers["Q6"]

    # Q7
    worst_city, city_margins = expected["Q7"]
    assert md_answers["Q7"].startswith(
        f"{worst_city} at Rs {city_margins[worst_city]:,.2f}"
    )
    for city, val in city_margins.items():
        assert f"{city} (Rs {val:,.2f})" in md_answers["Q7"]

    # Q8
    assert f"{expected['Q8']:.2f}%" in md_answers["Q8"]

    # Q9
    assert f"Night: {expected['Q9']['Night']:.2f}%" in md_answers["Q9"]
    assert f"Day: {expected['Q9']['Day']:.2f}%" in md_answers["Q9"]

    # Q10
    assert f"{expected['Q10']:,}" in md_answers["Q10"]

    # Q11
    assert f"{expected['Q11']:,}" in md_answers["Q11"]

    # Q12
    assert f"Free delivery: {expected['Q12']['free']:.4f}" in md_answers["Q12"]
    assert f"Control: {expected['Q12']['control']:.4f}" in md_answers["Q12"]
    assert f"Lift: +{expected['Q12']['lift_pct']:.2f}%" in md_answers["Q12"]
