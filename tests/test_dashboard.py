"""Streamlit AppTest and metric reconciliation tests for the M5 editorial dashboard.

All expected figures are read dynamically from pipeline outputs (`reports/answers.md`
and `src/experiment.py` / `src/pipeline.py` DuckDB runs) — never hardcoded numbers.
"""

from __future__ import annotations

from html import unescape
from pathlib import Path
import re
import sys
import time

import duckdb
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.dashboard import (
    CITY_ORDER,
    DEFAULT_WEEK_RANGE,
    EXP_GROUP_OPTIONS,
    HOUR_BAND_ORDER,
    HOURS_FILTER_OPTIONS,
    NIGHT_BANDS,
    ci_excludes_zero,
    compute_drilldown_city_table,
    compute_experiment_slice,
    compute_free_delivery_summary,
    compute_overview_metrics,
    compute_unit_economics_waterfall,
    filter_orders,
    fmt_inr,
    fmt_inr_compact,
    fmt_pct_1,
    fmt_receipt_num,
    load_experiment_assigned_counts,
    load_experiment_bootstrap,
    load_orders_core,
    load_orders_drilldown,
    paginate_orders,
)
from src.experiment import compute_all_experiment_metrics
from src.pipeline import load_raw_tables, run_cleaning

APP_PATH = REPO_ROOT / "app" / "app.py"
ANSWERS_MD = REPO_ROOT / "reports" / "answers.md"
DATA_DIR = REPO_ROOT / "data"


def _parse_answers_md(path: Path = ANSWERS_MD) -> dict[str, str]:
    """Parse {Q1: answer, ..., Q12: answer} from reports/answers.md."""
    assert path.exists(), f"Missing {path}; run scripts/run_pipeline.py first."
    parsed: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^\|\s*\*\*(Q\d+)\*\*:[^|]*\|\s*([^|]+?)\s*\|", line)
        if m:
            parsed[m.group(1)] = m.group(2).strip()
    assert len(parsed) == 12
    return parsed


@pytest.fixture(scope="module")
def answers_md() -> dict[str, str]:
    return _parse_answers_md()


@pytest.fixture(scope="module")
def core_df() -> pd.DataFrame:
    return load_orders_core()


@pytest.fixture(scope="module")
def assigned_df() -> pd.DataFrame:
    return load_experiment_assigned_counts()


@pytest.fixture(scope="module")
def bootstrap_df() -> pd.DataFrame:
    return load_experiment_bootstrap()


@pytest.fixture(scope="module")
def pipeline_experiment_metrics() -> dict[str, object]:
    """Run pipeline experiment metrics in memory to obtain authoritative expected values."""
    con = duckdb.connect(":memory:")
    try:
        load_raw_tables(con, DATA_DIR)
        run_cleaning(con)
        return compute_all_experiment_metrics(con)
    finally:
        con.close()


def _new_app() -> AppTest:
    at = AppTest.from_file(str(APP_PATH), default_timeout=30)
    at.run()
    assert not at.exception, f"App raised exception on load: {at.exception}"
    return at


def _all_markdown(at: AppTest) -> str:
    return unescape("\n".join(m.value for m in at.markdown))


def _extract_headline(at: AppTest) -> str:
    text = _all_markdown(at)
    m = re.search(r'<h1 class="zno-headline">(.*?)</h1>', text)
    assert m is not None, "Expected <h1 class='zno-headline'> in rendered markdown"
    return m.group(1).strip()


# ---------------------------------------------------------------------------
# 1. Shared module reconciliation against answers.md (Q1-Q8, Q12) & M4 waiver
# ---------------------------------------------------------------------------

def test_reconcile_q1_to_q8_and_q12_via_shared_module(
    answers_md: dict[str, str],
    core_df: pd.DataFrame,
    assigned_df: pd.DataFrame,
    bootstrap_df: pd.DataFrame,
    pipeline_experiment_metrics: dict[str, object],
) -> None:
    # Q1: All 16 weeks delivered orders
    full_ov = compute_overview_metrics(
        filter_orders(core_df, CITY_ORDER, HOUR_BAND_ORDER, (1, 16), "All")
    )
    assert f"{full_ov['total_orders']:,} delivered orders" == answers_md["Q1"]

    # Default Weeks 9-16
    post_df = filter_orders(core_df, CITY_ORDER, HOUR_BAND_ORDER, DEFAULT_WEEK_RANGE, "All")
    post_ov = compute_overview_metrics(post_df)
    night = post_ov["night"]
    day = post_ov["day"]
    assert night is not None and day is not None

    # Q2: Net GMV by city since launch, ranked
    city_tbl = compute_drilldown_city_table(post_df)
    q2_built = "; ".join(
        f"{idx}. {row['city']}: Rs {row['net_gmv']:,.2f}"
        for idx, (_, row) in enumerate(city_tbl.iterrows(), start=1)
    )
    assert q2_built == answers_md["Q2"]

    # Q3, Q4, Q5, Q6, Q8
    assert (
        f"{night['share_pct']:.2f}% ({night['orders']:,} / {post_ov['total_orders']:,} orders)"
        == answers_md["Q3"]
    )
    assert f"Night: Rs {night['aov']:,.2f}; Day: Rs {day['aov']:,.2f}" == answers_md["Q4"]
    assert (
        f"Night: {night['on_time_pct']:.2f}%; Day: {day['on_time_pct']:.2f}%"
        == answers_md["Q5"]
    )
    assert (
        f"Night: Rs {night['contribution_per_order']:,.2f}; "
        f"Day: Rs {day['contribution_per_order']:,.2f}"
        == answers_md["Q6"]
    )
    assert (
        f"{night['repeat_rate_pct']:.2f}% "
        f"({night['repeat_customers']:,} / {night['customers']:,} night customers)"
        == answers_md["Q8"]
    )

    # Q7: Contribution per night order by city (most negative first)
    night_post = filter_orders(core_df, CITY_ORDER, NIGHT_BANDS, DEFAULT_WEEK_RANGE, "All")
    night_cities = compute_drilldown_city_table(night_post).sort_values(
        "contribution_per_order", ascending=True
    )
    worst = night_cities.iloc[0]
    assert answers_md["Q7"].startswith(
        f"{worst['city']} at Rs {worst['contribution_per_order']:,.2f} per night order"
    )
    for _, row in night_cities.iterrows():
        assert f"{row['city']} (Rs {row['contribution_per_order']:,.2f})" in answers_md["Q7"]

    # Q12 & M4 waiver net effect + bootstrap vs analytical method
    exp = compute_experiment_slice(
        core_df, assigned_df, bootstrap_df, CITY_ORDER, DEFAULT_WEEK_RANGE
    )
    assert exp["status"] == "ok"
    assert exp["is_default_slice"] is True
    assert "Precomputed" in exp["ratio_method_label"]

    arm = exp["arm_table"].set_index("metric_key")
    q12_expected = (
        f"Free delivery: {arm.loc['night_orders', 'free_mean']:.4f} night orders/user; "
        f"Control: {arm.loc['night_orders', 'control_mean']:.4f} night orders/user; "
        f"Lift: {arm.loc['night_orders', 'lift_pct']:+.2f}%"
    )
    assert q12_expected == answers_md["Q12"]

    pipe_waiver = pipeline_experiment_metrics["waiver_economics"].iloc[0]
    assert exp["waiver"]["net_contrib_effect_c_inr"] == pytest.approx(
        float(pipe_waiver["net_contrib_effect_c_inr"]), rel=1e-9, abs=1e-6
    )

    # Non-default slice uses analytical user-clustered SE
    exp_hyd = compute_experiment_slice(
        core_df, assigned_df, bootstrap_df, ["Hyderabad"], DEFAULT_WEEK_RANGE
    )
    assert exp_hyd["status"] == "ok"
    assert exp_hyd["is_default_slice"] is False
    assert exp_hyd["ratio_method_label"] == "Analytical user-clustered SE"


# ---------------------------------------------------------------------------
# 2. Rendered AppTest reconciliation (Q1-Q8) & no st.metric truncation/arrows
# ---------------------------------------------------------------------------

def test_apptest_the_answer_and_explore_reconcile_answers_md(
    core_df: pd.DataFrame,
    answers_md: dict[str, str],
) -> None:
    at = _new_app()
    assert len(at.metric) == 0, "Should not use st.metric (avoids truncation & arrows)"

    post_df = filter_orders(core_df, CITY_ORDER, HOUR_BAND_ORDER, DEFAULT_WEEK_RANGE, "All")
    post_ov = compute_overview_metrics(post_df)
    night = post_ov["night"]
    day = post_ov["day"]
    assert night is not None and day is not None

    md = _all_markdown(at)
    hl = _extract_headline(at)
    assert len(hl.split()) <= 12
    assert fmt_inr(abs(night["contribution_per_order"])) in hl

    # Verify Q3, Q4, Q5, Q6, Q8 rendered values in table & receipt
    assert f"{night['orders']:,}" in md
    assert f"{day['orders']:,}" in md
    assert fmt_inr(night["aov"]) in md
    assert fmt_inr(day["aov"]) in md
    assert fmt_pct_1(night["repeat_rate_pct"]) in md
    assert fmt_pct_1(night["on_time_pct"]) in md
    assert fmt_pct_1(day["on_time_pct"]) in md
    assert fmt_receipt_num(night["contribution_per_order"], signed=True) in md
    assert fmt_receipt_num(day["contribution_per_order"], signed=True) in md

    # Reconcile Q1 (Weeks 1-16) via slider inside popover
    at.slider(key="filter_weeks").set_value((1, 16)).run()
    assert not at.exception
    full_ov = compute_overview_metrics(
        filter_orders(core_df, CITY_ORDER, HOUR_BAND_ORDER, (1, 16), "All")
    )
    md_full = _all_markdown(at)
    assert f"{full_ov['night']['orders']:,}" in md_full
    assert f"{full_ov['day']['orders']:,}" in md_full
    assert (
        f"{full_ov['night']['orders'] + full_ov['day']['orders']:,} delivered orders"
        == answers_md["Q1"]
    )

    # Reset back to 9-16 and check Explore city table reconciles Q2 (Net GMV) and Q7 (Left over / night)
    at.button(key="btn_reset_filters").click().run()
    at.button(key="nav_explore").click().run()
    assert not at.exception
    md_exp = _all_markdown(at)
    city_tbl = compute_drilldown_city_table(post_df)
    assert "Net GMV" in md_exp
    assert "Left over / night" in md_exp
    assert "within that store" in md_exp
    for _, r in city_tbl.iterrows():
        assert fmt_inr_compact(r["net_gmv"]) in md_exp
        assert fmt_inr(r["night_contribution_per_order"], signed=True) in md_exp


# ---------------------------------------------------------------------------
# 3. Navigation, CTA buttons, all views, and <=12-word headlines
# ---------------------------------------------------------------------------

def test_apptest_navigation_views_and_cta_buttons() -> None:
    at = _new_app()

    # Visit all 6 views via top nav; clicking active nav button must never blank
    for nav_key in [
        "nav_the_answer",
        "nav_why",
        "nav_free_delivery",
        "nav_explore",
        "nav_forecast",
        "nav_ask",
    ]:
        at.button(key=nav_key).click().run()
        assert not at.exception
        hl = _extract_headline(at)
        assert hl != "" and len(hl.split()) <= 12

        at.button(key=nav_key).click().run()
        assert not at.exception
        assert _extract_headline(at) == hl

    # Test CTA buttons from The answer -> Why and -> Free delivery
    at.button(key="nav_the_answer").click().run()
    at.button(key="cta_to_why").click().run()
    assert not at.exception
    assert "Count night store cost?" in _all_markdown(at)

    at.button(key="nav_the_answer").click().run()
    at.button(key="cta_to_free_delivery").click().run()
    assert not at.exception
    assert "Free vs paid (₹25)" in _all_markdown(at)


# ---------------------------------------------------------------------------
# 4. All filter values, Night/Day "-" rule, Reset
# ---------------------------------------------------------------------------

def test_apptest_all_filters_night_day_dash_and_reset() -> None:
    at = _new_app()

    # Night-only: Day column shows "-" in summary table and receipt
    at.selectbox(key="filter_hours").set_value("Night").run()
    assert not at.exception
    md_n = _all_markdown(at)
    assert "Day is shown as '-'" in md_n
    assert '<td class="num">-</td>' in md_n

    # Day-only: Night column shows "-" in summary table and receipt
    at.selectbox(key="filter_hours").set_value("Day").run()
    assert not at.exception
    md_d = _all_markdown(at)
    assert "Night is shown as '-'" in md_d
    assert '<td class="num">-</td>' in md_d

    # Every individual hour option
    for h_opt in HOURS_FILTER_OPTIONS:
        at.selectbox(key="filter_hours").set_value(h_opt).run()
        assert not at.exception

    # Every city option
    for city in ["All"] + CITY_ORDER:
        at.selectbox(key="filter_city").set_value(city).run()
        assert not at.exception

    # Every group option + single-group store cost note
    at.button(key="btn_reset_filters").click().run()
    for grp in EXP_GROUP_OPTIONS:
        at.selectbox(key="filter_exp_group").set_value(grp).run()
        assert not at.exception
    assert "Free delivery for the waiver effect" in _all_markdown(at)

    # Modify all filters, then click Reset
    at.selectbox(key="filter_city").set_value("Hyderabad").run()
    at.selectbox(key="filter_hours").set_value("Night").run()
    at.slider(key="filter_weeks").set_value((1, 8)).run()
    at.selectbox(key="filter_exp_group").set_value("control").run()
    at.button(key="btn_reset_filters").click().run()
    assert not at.exception
    assert at.selectbox(key="filter_city").value == "All"
    assert at.selectbox(key="filter_hours").value == "All"
    assert at.slider(key="filter_weeks").value == DEFAULT_WEEK_RANGE
    assert at.selectbox(key="filter_exp_group").value == "All"


# ---------------------------------------------------------------------------
# 5. Why view: Count night store cost? Yes/No & break-even gating
# ---------------------------------------------------------------------------

def test_apptest_why_store_cost_switch_and_breakeven_rules(
    core_df: pd.DataFrame,
) -> None:
    at = _new_app()
    at.button(key="nav_why").click().run()
    assert not at.exception

    post_df = filter_orders(core_df, CITY_ORDER, HOUR_BAND_ORDER, DEFAULT_WEEK_RANGE, "All")
    wf_avoid = compute_unit_economics_waterfall(post_df, "Avoidable", "Night")
    wf_fixed = compute_unit_economics_waterfall(post_df, "Fixed", "Night")

    md_avoid = _all_markdown(at)
    assert fmt_inr(abs(wf_avoid["summary"]["contribution_per_order"])) in _extract_headline(at)
    assert "Orders per store-night" in md_avoid
    assert "to break even at the fees charged" in md_avoid

    # Switch to No, it is fixed
    at.button(key="btn_store_cost_fixed").click().run()
    assert not at.exception
    assert fmt_inr(wf_fixed["summary"]["contribution_per_order"]) in _extract_headline(at)

    # Single experiment group hides break-even and explains why
    at.button(key="btn_store_cost_avoidable").click().run()
    at.selectbox(key="filter_exp_group").set_value("free_delivery").run()
    assert not at.exception
    md_grp = _all_markdown(at)
    assert "Orders per store-night" not in md_grp
    assert "Group = All users" in md_grp
    assert "Free delivery for the waiver effect" in md_grp


# ---------------------------------------------------------------------------
# 6. Free delivery: CI-strict headline & rows, whiskers caption, City = Hyderabad
# ---------------------------------------------------------------------------

def test_apptest_free_delivery_ci_strict_and_hyderabad(
    core_df: pd.DataFrame,
    assigned_df: pd.DataFrame,
    bootstrap_df: pd.DataFrame,
    pipeline_experiment_metrics: dict[str, object],
) -> None:
    at = _new_app()
    at.button(key="nav_free_delivery").click().run()
    assert not at.exception

    md_all = _all_markdown(at)
    hl_all = _extract_headline(at)
    assert len(hl_all.split()) <= 12

    pipe_net = float(
        pipeline_experiment_metrics["waiver_economics"].iloc[0]["net_contrib_effect_c_inr"]
    )
    assert fmt_inr_compact(abs(pipe_net), unit_style="prose") in hl_all
    assert "Users who ordered at night" in md_all
    assert "New night buyers" not in md_all
    assert "95% confidence intervals" in md_all
    assert "City and week apply here. Hours and group do not." in md_all
    assert "Precomputed 2,000-rep user-cluster bootstrap" in md_all

    # Test City = Hyderabad strictly obeys 95% confidence intervals
    at.selectbox(key="filter_city").set_value("Hyderabad").run()
    assert not at.exception

    exp_hyd = compute_experiment_slice(
        core_df, assigned_df, bootstrap_df, ["Hyderabad"], DEFAULT_WEEK_RANGE
    )
    summary_hyd = compute_free_delivery_summary(
        exp_hyd, core_df, assigned_df, ["Hyderabad"]
    )
    arm_hyd = exp_hyd["arm_table"].set_index("metric_key")
    w_hyd = exp_hyd["waiver"]

    lift_pos = float(arm_hyd.loc["night_orders", "lift_ci_low_pct"]) > 0.0
    net_loss = float(w_hyd["net_contrib_ci_high_inr"]) < 0.0
    conv_clear = ci_excludes_zero(
        arm_hyd.loc["night_converted", "ci_low"],
        arm_hyd.loc["night_converted", "ci_high"],
    )
    aov_clear = ci_excludes_zero(
        arm_hyd.loc["night_aov", "ci_low"],
        arm_hyd.loc["night_aov", "ci_high"],
    )

    hl_hyd = _extract_headline(at)
    md_hyd = _all_markdown(at)
    assert hl_hyd == summary_hyd["headline"]
    assert len(hl_hyd.split()) <= 12
    assert ("added" in hl_hyd.lower()) == lift_pos
    assert ("lost" in hl_hyd.lower()) == net_loss
    if not lift_pos or not net_loss:
        assert "no clear" in hl_hyd.lower()

    row_map = {r["label"]: r["value"] for r in summary_hyd["rows"]}
    assert (row_map["Night orders"] == "No clear change") == (not lift_pos and float(arm_hyd.loc["night_orders", "lift_ci_high_pct"]) >= 0.0)
    assert (row_map["Users who ordered at night"] == "No clear change") == (not conv_clear)
    assert (row_map["Order value"] == "No clear change") == (not aov_clear)
    for lbl, val in row_map.items():
        assert lbl in md_hyd and val in md_hyd
    assert "Analytical user-clustered SE" in md_hyd

    # Pre-launch weeks (1-8) shows launch notice cleanly
    at.slider(key="filter_weeks").set_value((1, 8)).run()
    assert not at.exception
    assert "week 9" in _all_markdown(at).lower()


# ---------------------------------------------------------------------------
# 7. Empty selection, retrospective label, small sample (<30), Explore CSV
# ---------------------------------------------------------------------------

def test_apptest_empty_retrospective_small_sample_and_explore_orders(
    core_df: pd.DataFrame,
) -> None:
    at = _new_app()

    # Pre-launch retrospective note
    at.slider(key="filter_weeks").set_value((1, 8)).run()
    assert not at.exception
    assert "retrospective" in _all_markdown(at).lower()

    # Empty selection: Night + Weeks 1-8 across The answer, Why, Explore
    at.selectbox(key="filter_hours").set_value("Night").run()
    for nav_key in ["nav_the_answer", "nav_why", "nav_explore"]:
        at.button(key=nav_key).click().run()
        assert not at.exception
        assert "No orders match this selection." == _extract_headline(at)

    # Reset and verify Explore city -> store -> View orders -> pagination + CSV
    at.button(key="btn_reset_filters").click().run()
    at.button(key="nav_explore").click().run()
    assert not at.exception
    assert "Orders appear after you choose a store." in _all_markdown(at)

    at.button(key="btn_explore_city_Mumbai").click().run()
    assert not at.exception
    assert "All cities › Mumbai" in _all_markdown(at)

    chosen_store = at.selectbox(key="explore_store_picker").options[0]
    at.selectbox(key="explore_store_picker").set_value(chosen_store).run()
    at.button(key="btn_view_store_orders").click().run()
    assert not at.exception
    assert f"All cities › Mumbai › {chosen_store}" in _all_markdown(at)

    at.number_input(key="explore_page").set_value(2).run()
    assert not at.exception
    assert len(at.dataframe) == 1 and len(at.dataframe[0].value) > 0

    dl_btn = at.download_button(key="btn_download_orders_csv")
    dd_all = load_orders_drilldown()
    dd_filt = filter_orders(dd_all, CITY_ORDER, HOUR_BAND_ORDER, DEFAULT_WEEK_RANGE, "All")
    _, full_slice, total_rows, _ = paginate_orders(
        dd_filt, selected_city="Mumbai", selected_store=chosen_store, page=2
    )
    assert f"{total_rows:,} rows" in dl_btn.label
    assert len(full_slice.to_csv(index=False).splitlines()) == total_rows + 1

    # Small sample warning (<30 orders): locate a real <30 slice dynamically
    grp_counts = (
        core_df.groupby(
            ["city", "store_id", "week", "hour_band", "experiment_group"],
            observed=True,
        )
        .size()
        .reset_index(name="n")
    )
    small = grp_counts[grp_counts["n"] < 30].sort_values("n").iloc[0]

    at.button(key="btn_reset_filters").click().run()
    at.button(key="nav_explore").click().run()
    at.selectbox(key="filter_city").set_value(str(small["city"])).run()
    h_opt = "Night" if str(small["hour_band"]) == "Night 00-04" else str(small["hour_band"])
    at.selectbox(key="filter_hours").set_value(h_opt).run()
    wk = int(small["week"])
    at.slider(key="filter_weeks").set_value((wk, wk)).run()
    at.selectbox(key="filter_exp_group").set_value(str(small["experiment_group"])).run()
    at.selectbox(key="explore_store_picker").set_value(str(small["store_id"])).run()
    at.button(key="btn_view_store_orders").click().run()
    assert not at.exception
    assert "fewer than 30 orders" in _all_markdown(at)


# ---------------------------------------------------------------------------
# 8. Filter-change latency (< 2s locally)
# ---------------------------------------------------------------------------

def test_filter_change_latency_under_two_seconds() -> None:
    at = _new_app()  # Warm cache

    timings: list[float] = []
    for action in [
        lambda: at.selectbox(key="filter_city").set_value("Bengaluru").run(),
        lambda: at.selectbox(key="filter_hours").set_value("Night").run(),
        lambda: at.button(key="nav_why").click().run(),
        lambda: at.button(key="btn_store_cost_fixed").click().run(),
        lambda: at.button(key="nav_free_delivery").click().run(),
        lambda: at.button(key="nav_explore").click().run(),
    ]:
        t0 = time.perf_counter()
        action()
        timings.append(time.perf_counter() - t0)

    assert not at.exception
    assert max(timings) < 2.0, f"Filter change took {max(timings):.3f}s (limit 2.0s)"


# ---------------------------------------------------------------------------
# 9. Forecast & Ask views render cleanly in the editorial style
# ---------------------------------------------------------------------------

def test_apptest_forecast_and_ask_views() -> None:
    at = _new_app()

    # Forecast view: global filters hidden, city switcher works, backtest & daily table present
    at.button(key="nav_forecast").click().run()
    assert not at.exception
    assert len(at.selectbox) == 0, "Global filter bar should be hidden on Forecast view"
    md_fc = _all_markdown(at)
    assert "Bengaluru" in _extract_headline(at)
    assert "14-day holdout backtest" in md_fc
    assert "23 Nov 2026" in md_fc and "20 Dec 2026" in md_fc

    for city in CITY_ORDER:
        at.button(key=f"btn_forecast_city_{city}").click().run()
        assert not at.exception
        assert city in _extract_headline(at)

    # Ask view: global filters hidden, 6 preset buttons work offline
    at.button(key="nav_ask").click().run()
    assert not at.exception
    assert len(at.selectbox) == 0, "Global filter bar should be hidden on Ask view"
    assert _extract_headline(at) == "Ask the data"
    at.button(key="btn_ask_preset_q5_ontime_night_vs_day").click().run()
    assert not at.exception
    assert len(at.dataframe) == 1
    assert any("is_on_time" in c.value for c in at.code)

    # Switching back to The answer restores the global filter bar cleanly
    at.button(key="nav_the_answer").click().run()
    assert not at.exception
    assert len(at.selectbox) >= 3
