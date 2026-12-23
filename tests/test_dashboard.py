"""Streamlit AppTest and metric reconciliation tests for the M5 dashboard.

All expected figures are read dynamically from pipeline outputs (`reports/answers.md`
and `src/experiment.py` / `src/pipeline.py` DuckDB runs) — never hardcoded numbers.
"""

from __future__ import annotations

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
    DAY_BANDS,
    DEFAULT_WEEK_RANGE,
    EXP_GROUP_OPTIONS,
    HOUR_BAND_ORDER,
    NIGHT_BANDS,
    compute_drilldown_city_table,
    compute_experiment_slice,
    compute_overview_metrics,
    compute_unit_economics_waterfall,
    filter_orders,
    fmt_pct,
    fmt_rs,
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


# ---------------------------------------------------------------------------
# 1. Reconciliation against reports/answers.md (Q1-Q8, Q12) & M4 waiver effect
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

    # Weeks 9-16 default slice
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

    # Q3: Night share %
    assert (
        f"{night['share_pct']:.2f}% ({night['orders']:,} / {post_ov['total_orders']:,} orders)"
        == answers_md["Q3"]
    )

    # Q4: Night and Day AOV
    assert f"Night: Rs {night['aov']:,.2f}; Day: Rs {day['aov']:,.2f}" == answers_md["Q4"]

    # Q5: On-time %
    assert (
        f"Night: {night['on_time_pct']:.2f}%; Day: {day['on_time_pct']:.2f}%"
        == answers_md["Q5"]
    )

    # Q6: Contribution per order
    assert (
        f"Night: Rs {night['contribution_per_order']:,.2f}; "
        f"Day: Rs {day['contribution_per_order']:,.2f}"
        == answers_md["Q6"]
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

    # Q8: Night repeat rate
    assert (
        f"{night['repeat_rate_pct']:.2f}% "
        f"({night['repeat_customers']:,} / {night['customers']:,} night customers)"
        == answers_md["Q8"]
    )

    # Q12 & M4 waiver net effect + precomputed bootstrap match pipeline outputs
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

    # Waiver net effect matches src/experiment.py pipeline output exactly
    pipe_waiver = pipeline_experiment_metrics["waiver_economics"].iloc[0]
    assert exp["waiver"]["net_contrib_effect_c_inr"] == pytest.approx(
        float(pipe_waiver["net_contrib_effect_c_inr"]), rel=1e-9, abs=1e-6
    )
    # Exact algebraic reconciliation: (a) + (b) + (mix) == (c)
    w = exp["waiver"]
    assert (
        w["inframarginal_fees_given_up_a_inr"]
        + w["incremental_orders_contrib_b_inr"]
        + w["non_fee_mix_residual_inr"]
    ) == pytest.approx(w["net_contrib_effect_c_inr"], abs=1e-6)

    # Non-default slice uses analytical user-clustered SE (not precomputed bootstrap)
    exp_city = compute_experiment_slice(
        core_df, assigned_df, bootstrap_df, ["Bengaluru"], DEFAULT_WEEK_RANGE
    )
    assert exp_city["status"] == "ok"
    assert exp_city["is_default_slice"] is False
    assert "Analytical user-clustered SE" == exp_city["ratio_method_label"]


def test_apptest_default_overview_and_drilldown_match_answers_md(
    core_df: pd.DataFrame,
    answers_md: dict[str, str],
) -> None:
    at = _new_app()

    # Check Overview rendered metrics match Weeks 9-16 answers.md (Q3-Q6, Q8)
    post_ov = compute_overview_metrics(
        filter_orders(core_df, CITY_ORDER, HOUR_BAND_ORDER, DEFAULT_WEEK_RANGE, "All")
    )
    night = post_ov["night"]
    day = post_ov["day"]
    assert night is not None and day is not None

    metric_vals = [(m.label, m.value) for m in at.metric]
    # First 6 metrics are Night, next 6 are Day
    night_metrics = dict(metric_vals[:6])
    day_metrics = dict(metric_vals[6:12])

    assert night_metrics["Orders"] == f"{night['orders']:,}"
    assert day_metrics["Orders"] == f"{day['orders']:,}"
    assert night_metrics["AOV"] == fmt_rs(night["aov"])
    assert day_metrics["AOV"] == fmt_rs(day["aov"])
    assert night_metrics["Contribution / order"] == fmt_rs(
        night["contribution_per_order"], signed=True
    )
    assert day_metrics["Contribution / order"] == fmt_rs(
        day["contribution_per_order"], signed=True
    )
    assert night_metrics["Repeat rate"] == fmt_pct(night["repeat_rate_pct"])
    assert night_metrics["On-time %"] == fmt_pct(night["on_time_pct"])
    assert day_metrics["On-time %"] == fmt_pct(day["on_time_pct"])

    # Verify headline mentions Q3 share
    assert f"{night['share_pct']:.2f}%" in at.subheader[0].value

    # Reconcile Q1 (Weeks 1-16) in AppTest
    at.sidebar.slider(key="filter_weeks").set_value((1, 16)).run()
    assert not at.exception
    full_ov = compute_overview_metrics(
        filter_orders(core_df, CITY_ORDER, HOUR_BAND_ORDER, (1, 16), "All")
    )
    n_rendered = int(at.metric[0].value.replace(",", ""))
    d_rendered = int(at.metric[6].value.replace(",", ""))
    assert n_rendered + d_rendered == full_ov["total_orders"]
    assert f"{n_rendered + d_rendered:,} delivered orders" == answers_md["Q1"]

    # Reset back to 9-16 and check Q2 (Net GMV in Drill-down city table)
    at.sidebar.button(key="btn_reset_filters").click().run()
    at.segmented_control(key="nav_view").set_value("Drill-down").run()
    assert not at.exception
    city_df = at.dataframe[0].value
    assert "Net GMV (Rs)" in city_df.columns
    for rank, (_, r) in enumerate(city_df.iterrows(), start=1):
        assert f"{rank}. {r['City']}: Rs {r['Net GMV (Rs)']:,.2f}" in answers_md["Q2"]

    # Switch to Night shortcut on Drill-down and verify Q7 city contribution/night order
    at.sidebar.segmented_control(key="filter_period_shortcut").set_value("Night").run()
    assert not at.exception
    night_city_df = at.dataframe[0].value
    for _, r in night_city_df.iterrows():
        assert f"{r['City']} (Rs {r['Contrib / order (Rs)']:,.2f})" in answers_md["Q7"]


# ---------------------------------------------------------------------------
# 2. All 4 views, every filter value, both switches, callbacks & non-empty guards
# ---------------------------------------------------------------------------

def test_apptest_all_views_and_segmented_controls_never_blank() -> None:
    at = _new_app()

    # Visit all 4 views and confirm dynamic subheader + zero exceptions
    for view in ["Overview", "Unit Economics", "Experiment", "Drill-down"]:
        at.segmented_control(key="nav_view").set_value(view).run()
        assert not at.exception, f"Exception on view {view}: {at.exception}"
        assert len(at.subheader) >= 1 and at.subheader[0].value.strip() != ""
        # Clicking / unselecting the active option must never blank the view or widget
        at.segmented_control(key="nav_view").unselect(view).run()
        assert not at.exception
        assert at.segmented_control(key="nav_view").value == view
        assert len(at.subheader) >= 1 and at.subheader[0].value.strip() != ""

    # Period shortcut and Unit Economics store-cost switch also never become None on unselect
    at.sidebar.segmented_control(key="filter_period_shortcut").unselect("All").run()
    assert not at.exception
    assert at.sidebar.segmented_control(key="filter_period_shortcut").value == "All"

    at.segmented_control(key="nav_view").set_value("Unit Economics").run()
    at.segmented_control(key="ue_store_cost_mode").unselect("Avoidable").run()
    assert not at.exception
    assert at.segmented_control(key="ue_store_cost_mode").value == "Avoidable"

    # Verify sidebar theme hint exists
    sidebar_captions = [c.value for c in at.sidebar.caption]
    assert any("Light / Dark: menu > Settings" in c for c in sidebar_captions)


def test_apptest_period_shortcut_and_hour_bands_bidirectional_sync() -> None:
    at = _new_app()

    # 1. Shortcut -> Hour bands (Night): Day metrics must show "-", not 0
    at.sidebar.segmented_control(key="filter_period_shortcut").set_value("Night").run()
    assert not at.exception
    assert at.sidebar.multiselect(key="filter_hour_bands").value == NIGHT_BANDS
    day_values = [m.value for m in at.metric[6:12]]
    assert day_values == ["-"] * 6

    # 2. Shortcut -> Hour bands (Day): Night metrics must show "-", not 0
    at.sidebar.segmented_control(key="filter_period_shortcut").set_value("Day").run()
    assert not at.exception
    assert at.sidebar.multiselect(key="filter_hour_bands").value == DAY_BANDS
    night_values = [m.value for m in at.metric[:6]]
    assert night_values == ["-"] * 6

    # 3. Shortcut -> All
    at.sidebar.segmented_control(key="filter_period_shortcut").set_value("All").run()
    assert not at.exception
    assert at.sidebar.multiselect(key="filter_hour_bands").value == HOUR_BAND_ORDER

    # 4. Hour bands -> Shortcut (reverse sync via on_change callback)
    at.sidebar.multiselect(key="filter_hour_bands").set_value(NIGHT_BANDS).run()
    assert at.sidebar.segmented_control(key="filter_period_shortcut").value == "Night"

    at.sidebar.multiselect(key="filter_hour_bands").set_value(DAY_BANDS).run()
    assert at.sidebar.segmented_control(key="filter_period_shortcut").value == "Day"

    at.sidebar.multiselect(key="filter_hour_bands").set_value(["Evening 17-21"]).run()
    assert at.sidebar.segmented_control(key="filter_period_shortcut").value == "Custom"

    at.sidebar.multiselect(key="filter_hour_bands").set_value(HOUR_BAND_ORDER).run()
    assert at.sidebar.segmented_control(key="filter_period_shortcut").value == "All"


def test_apptest_every_city_hour_band_exp_group_and_reset() -> None:
    at = _new_app()

    # Every city individually
    for city in CITY_ORDER:
        at.sidebar.multiselect(key="filter_cities").set_value([city]).run()
        assert not at.exception
        assert len(at.subheader) >= 1

    # Reset restores all cities
    at.sidebar.button(key="btn_reset_filters").click().run()
    assert at.sidebar.multiselect(key="filter_cities").value == CITY_ORDER

    # Every hour band individually
    for band in HOUR_BAND_ORDER:
        at.sidebar.multiselect(key="filter_hour_bands").set_value([band]).run()
        assert not at.exception

    # Every experiment group value
    for grp in EXP_GROUP_OPTIONS:
        at.sidebar.selectbox(key="filter_exp_group").set_value(grp).run()
        assert not at.exception

    # Single experiment group with night orders shows store-cost note on Overview
    at.sidebar.button(key="btn_reset_filters").click().run()
    at.sidebar.selectbox(key="filter_exp_group").set_value("free_delivery").run()
    assert any("Experiment view" in info.value for info in at.info)

    # Reset restores all defaults cleanly
    at.sidebar.multiselect(key="filter_cities").set_value(["Hyderabad"]).run()
    at.sidebar.segmented_control(key="filter_period_shortcut").set_value("Night").run()
    at.sidebar.slider(key="filter_weeks").set_value((1, 8)).run()
    at.sidebar.selectbox(key="filter_exp_group").set_value("control").run()

    at.sidebar.button(key="btn_reset_filters").click().run()
    assert not at.exception
    assert at.sidebar.multiselect(key="filter_cities").value == CITY_ORDER
    assert at.sidebar.segmented_control(key="filter_period_shortcut").value == "All"
    assert at.sidebar.multiselect(key="filter_hour_bands").value == HOUR_BAND_ORDER
    assert at.sidebar.slider(key="filter_weeks").value == DEFAULT_WEEK_RANGE
    assert at.sidebar.selectbox(key="filter_exp_group").value == "All"


def test_apptest_unit_economics_switch_and_store_breakeven_rules(
    core_df: pd.DataFrame,
) -> None:
    at = _new_app()
    at.segmented_control(key="nav_view").set_value("Unit Economics").run()
    assert not at.exception

    post_df = filter_orders(core_df, CITY_ORDER, HOUR_BAND_ORDER, DEFAULT_WEEK_RANGE, "All")
    wf_avoid = compute_unit_economics_waterfall(post_df, "Avoidable", "Night")
    wf_fixed = compute_unit_economics_waterfall(post_df, "Fixed", "Night")

    # Default Avoidable mode: headline matches after-store contribution & store BE table shown (16 stores)
    assert fmt_rs(abs(wf_avoid["summary"]["contribution_per_order"])) in at.subheader[0].value
    assert len(at.dataframe) == 1
    assert len(at.dataframe[0].value) == 16

    # Switch to Fixed: headline matches before-store contribution
    at.segmented_control(key="ue_store_cost_mode").set_value("Fixed").run()
    assert not at.exception
    assert fmt_rs(wf_fixed["summary"]["contribution_per_order"], signed=True) in at.subheader[0].value

    # Single experiment group hides store break-even table and shows explanation + Experiment view note
    at.segmented_control(key="ue_store_cost_mode").set_value("Avoidable").run()
    at.sidebar.selectbox(key="filter_exp_group").set_value("free_delivery").run()
    assert not at.exception
    assert len(at.dataframe) == 0
    info_texts = " ".join(i.value for i in at.info)
    assert "Store break-even table is hidden" in info_texts
    assert "Experiment view" in info_texts

    # Day-only with All groups also hides store break-even table and explains why
    at.sidebar.selectbox(key="filter_exp_group").set_value("All").run()
    at.sidebar.segmented_control(key="filter_period_shortcut").set_value("Day").run()
    assert not at.exception
    assert len(at.dataframe) == 0
    assert any("post-launch Night" in i.value for i in at.info)


def test_apptest_experiment_view_waiver_and_non_applicable_filters(
    pipeline_experiment_metrics: dict[str, object],
) -> None:
    at = _new_app()
    at.segmented_control(key="nav_view").set_value("Experiment").run()
    assert not at.exception

    pipe_waiver = pipeline_experiment_metrics["waiver_economics"].iloc[0]
    expected_net = float(pipe_waiver["net_contrib_effect_c_inr"])
    assert fmt_rs(expected_net, signed=True) in at.subheader[0].value

    # Default slice uses precomputed bootstrap
    assert any("Precomputed 2,000-rep" in c.value for c in at.caption)

    # Filtering to one city uses analytical user-clustered SE
    at.sidebar.multiselect(key="filter_cities").set_value(["Bengaluru"]).run()
    assert not at.exception
    assert any("Analytical user-clustered SE" in c.value for c in at.caption)

    # Non-applicable filters (Hour band / Experiment group) state clearly they do not apply
    at.sidebar.segmented_control(key="filter_period_shortcut").set_value("Day").run()
    at.sidebar.selectbox(key="filter_exp_group").set_value("control").run()
    assert not at.exception
    captions = " ".join(c.value for c in at.caption)
    assert "Hour band filter does not apply" in captions
    assert "Experiment group filter does not apply" in captions

    # Pre-launch weeks (1-8) shows launch notice cleanly
    at.sidebar.slider(key="filter_weeks").set_value((1, 8)).run()
    assert not at.exception
    assert any("launched in Week 9" in i.value for i in at.info)


def test_apptest_empty_selection_prelaunch_retrospective_and_small_sample(
    core_df: pd.DataFrame,
) -> None:
    at = _new_app()

    # Pre-launch retrospective label on Weeks 1-8
    at.sidebar.slider(key="filter_weeks").set_value((1, 8)).run()
    assert not at.exception
    assert any("retrospective" in i.value.lower() for i in at.info)

    # Empty selection 1: Night + Weeks 1-8 (0 night orders pre-launch)
    at.sidebar.segmented_control(key="filter_period_shortcut").set_value("Night").run()
    assert not at.exception
    assert any("No delivered orders" in i.value for i in at.info)

    # Empty selection 2: No cities selected across Overview, Unit Economics, Drill-down
    at.sidebar.button(key="btn_reset_filters").click().run()
    at.sidebar.multiselect(key="filter_cities").set_value([]).run()
    for view in ["Overview", "Unit Economics", "Drill-down"]:
        at.segmented_control(key="nav_view").set_value(view).run()
        assert not at.exception
        assert any("No delivered orders" in i.value for i in at.info)

    # Small sample warning (< 30 orders): locate a real <30-order slice dynamically
    grp_counts = (
        core_df.groupby(
            ["city", "store_id", "week", "hour_band", "experiment_group"],
            observed=True,
        )
        .size()
        .reset_index(name="n")
    )
    small = grp_counts[grp_counts["n"] < 30].sort_values("n").iloc[0]

    at.sidebar.button(key="btn_reset_filters").click().run()
    at.segmented_control(key="nav_view").set_value("Drill-down").run()
    at.sidebar.multiselect(key="filter_cities").set_value([str(small["city"])]).run()
    at.sidebar.multiselect(key="filter_hour_bands").set_value(
        [str(small["hour_band"])]
    ).run()
    wk = int(small["week"])
    at.sidebar.slider(key="filter_weeks").set_value((wk, wk)).run()
    at.sidebar.selectbox(key="filter_exp_group").set_value(
        str(small["experiment_group"])
    ).run()
    at.selectbox(key="dd_store").set_value(str(small["store_id"])).run()
    assert not at.exception
    assert any("fewer than 30 orders" in w.value for w in at.warning)


def test_apptest_drilldown_pagination_and_csv_download() -> None:
    at = _new_app()
    at.segmented_control(key="nav_view").set_value("Drill-down").run()
    assert not at.exception

    # Drill into Bengaluru -> first store -> page 2
    at.selectbox(key="dd_city").set_value("Bengaluru").run()
    assert not at.exception
    store_opts = at.selectbox(key="dd_store").options
    first_store = store_opts[1]
    at.selectbox(key="dd_store").set_value(first_store).run()
    assert not at.exception

    at.number_input(key="dd_page").set_value(2).run()
    assert not at.exception
    assert len(at.dataframe[2].value) > 0

    # Verify download button exists and matches exact filtered row count
    dl_btn = at.download_button(key="btn_download_orders_csv")
    dd_all = load_orders_drilldown()
    dd_filt = filter_orders(dd_all, CITY_ORDER, HOUR_BAND_ORDER, DEFAULT_WEEK_RANGE, "All")
    _, full_slice, total_rows, _ = paginate_orders(
        dd_filt, selected_city="Bengaluru", selected_store=first_store, page=2
    )
    assert f"{total_rows:,} rows" in dl_btn.label
    csv_text = full_slice.to_csv(index=False)
    assert len(csv_text.splitlines()) == total_rows + 1


# ---------------------------------------------------------------------------
# 3. Efficiency: filter changes must complete in under 2 seconds locally
# ---------------------------------------------------------------------------

def test_filter_change_latency_under_two_seconds() -> None:
    at = _new_app()  # Warm cache

    timings: list[float] = []
    t0 = time.perf_counter()
    at.sidebar.multiselect(key="filter_cities").set_value(["Bengaluru", "Mumbai"]).run()
    timings.append(time.perf_counter() - t0)

    t0 = time.perf_counter()
    at.sidebar.segmented_control(key="filter_period_shortcut").set_value("Night").run()
    timings.append(time.perf_counter() - t0)

    t0 = time.perf_counter()
    at.segmented_control(key="nav_view").set_value("Unit Economics").run()
    timings.append(time.perf_counter() - t0)

    t0 = time.perf_counter()
    at.segmented_control(key="ue_store_cost_mode").set_value("Fixed").run()
    timings.append(time.perf_counter() - t0)

    t0 = time.perf_counter()
    at.segmented_control(key="nav_view").set_value("Experiment").run()
    timings.append(time.perf_counter() - t0)

    assert not at.exception
    max_s = max(timings)
    assert max_s < 2.0, f"Filter change took {max_s:.3f}s (limit 2.0s); timings={timings}"
