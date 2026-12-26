"""Build and execute notebooks/experiment.ipynb (M4) with saved outputs and static PNG charts."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
import sys
from typing import Any

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook
from nbclient import NotebookClient

REPO_ROOT = Path(__file__).resolve().parent.parent


def _fmt_p_eq(p: float) -> str:
    """Format a p-value with its operator ('p < 1e-16' or 'p = ...')."""
    if p < 1e-16:
        return "p < 1e-16"
    if p < 1e-3:
        return f"p = {p:.2e}"
    return f"p = {p:.4f}"


def _fmt_rs(val: float, signed: bool = False) -> str:
    """Format an INR amount cleanly."""
    if signed:
        sign = "+" if val >= 0 else "-"
        return f"{sign}Rs {abs(val):,.2f}"
    return f"Rs {val:,.2f}" if val >= 0 else f"-Rs {abs(val):,.2f}"


def build_and_execute_experiment_notebook(
    exp: dict[str, Any],
    output_path: Path,
) -> Path:
    """Construct notebooks/experiment.ipynb, execute all cells, and save with static PNGs."""
    cache_root = REPO_ROOT / ".cache"
    mpl_cache = cache_root / "matplotlib"
    ipy_cache = cache_root / "ipython"
    jup_runtime = cache_root / "jupyter_runtime"
    for d in (mpl_cache, ipy_cache, jup_runtime):
        d.mkdir(parents=True, exist_ok=True)
    os.environ["MPLCONFIGDIR"] = str(mpl_cache)
    os.environ["IPYTHONDIR"] = str(ipy_cache)
    os.environ["JUPYTER_RUNTIME_DIR"] = str(jup_runtime)
    if sys.platform == "win32" and hasattr(asyncio, "WindowsSelectorEventLoopPolicy"):
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

    # Pull computed figures from `exp` so every markdown readout follows exact intervals.
    srm = exp["randomisation"]["srm"]
    city_chi2 = exp["randomisation"]["city_chi2"]
    bal = exp["randomisation"]["balance_table"].set_index("covariate")
    signup_bal = bal.loc["Signup tenure (days before launch)"]
    active_bal = bal.loc["Pre-launch active share (1+ order)"]
    pre_ord_bal = bal.loc["Pre-launch orders (Weeks 1-8)"]
    pre_gmv_bal = bal.loc["Pre-launch GMV (Weeks 1-8)"]

    me = exp["main_effects"]["summary"].set_index("metric_key")
    m_ord = me.loc["night_orders"]
    m_conv = me.loc["night_converted"]
    m_aov = me.loc["night_aov"]
    m_pre_u = me.loc["night_contrib_pre_store"]
    m_post_u = me.loc["night_contrib_post_store"]
    m_pre_o = me.loc["night_contrib_pre_per_order"]
    m_post_o = me.loc["night_contrib_post_per_order"]

    nov_pooled = exp["novelty"]["pooled"].set_index("period")
    early = nov_pooled.loc["Weeks 9-10 (Early, 2 wks)"]
    late = nov_pooled.loc["Weeks 13-16 (Late, 4 wks)"]
    decay = exp["novelty"]["primary_decay_test"]
    wk16 = exp["novelty"]["weekly"].set_index("week").loc[16]

    spill = exp["spillover"].set_index("metric_key")
    sp_day = spill.loc["day_orders"]
    sp_gmv = spill.loc["day_gmv"]

    rb_rank = exp["robustness"]["rank_tests"]
    rb_cap = exp["robustness"]["capped_outliers"]
    cap_99 = rb_cap.iloc[1]

    we = exp["waiver_economics"].set_index("period")
    we_all = we.loc["All Post-Launch (Weeks 9-16)"]
    we_late = we.loc["Late Period (Weeks 13-16)"]

    th = exp["threats"]
    ops = th["ops_by_arm"].set_index("experiment_group")
    canc = th["cancellations_by_arm"].set_index("experiment_group")

    users_df = exp["users"]
    zero_night_pct = 100.0 * float((users_df["night_orders"] == 0).mean())
    max_night_orders = int(users_df["night_orders"].max())

    fees_idx = exp["fees"].set_index(["period", "experiment_group"])
    n_night_free = int(fees_idx.loc[("Night", "free_delivery"), "delivered_orders"])
    n_night_ctrl = int(fees_idx.loc[("Night", "control"), "delivered_orders"])
    n_day_free = int(fees_idx.loc[("Day", "free_delivery"), "delivered_orders"])
    n_day_ctrl = int(fees_idx.loc[("Day", "control"), "delivered_orders"])
    fee_night_free = float(fees_idx.loc[("Night", "free_delivery"), "delivery_fee"])
    fee_night_ctrl = float(fees_idx.loc[("Night", "control"), "delivery_fee"])
    fee_day_free = float(fees_idx.loc[("Day", "free_delivery"), "delivery_fee"])

    by_city_idx = exp["by_city"].set_index("city")
    hyd_city = by_city_idx.loc["Hyderabad"]
    sub_min_pre = float(
        min(
            exp["by_city"]["contrib_pre_store_diff"].min(),
            exp["by_prior_frequency"]["contrib_pre_store_diff"].min(),
        )
    )
    sub_max_pre = float(
        max(
            exp["by_city"]["contrib_pre_store_diff"].max(),
            exp["by_prior_frequency"]["contrib_pre_store_diff"].max(),
        )
    )

    # Interval-grounded wording for late-period lift
    late_above_zero = float(late["lift_ci_low_pct"]) > 0.0
    late_verdict = (
        f"remained statistically above zero in pooled Weeks 13–16 "
        f"(+{float(late['lift_pct']):.2f}%, 95% CI: +{float(late['lift_ci_low_pct']):.2f}% "
        f"to +{float(late['lift_ci_high_pct']):.2f}%, {_fmt_p_eq(float(late['p_value']))}), "
        f"so the lift decayed sharply but did **not** disappear"
        if late_above_zero
        else f"had a 95% CI spanning zero in pooled Weeks 13–16 "
        f"({float(late['lift_pct']):+.2f}%, 95% CI: {float(late['lift_ci_low_pct']):+.2f}% "
        f"to {float(late['lift_ci_high_pct']):+.2f}%, {_fmt_p_eq(float(late['p_value']))})"
    )

    cells = [
        new_markdown_cell(
            f"""# Zippto Night Owl — Free Night Delivery Experiment Analysis (M4)

## Plain-Language Readout

- **What was tested:** Starting **28 September 2026 (Week 9)**, Zippto assigned all **{int(srm['n_total']):,}** existing customers into two arms: **`free_delivery`** ({int(srm['n_free']):,} users, Rs 0 night delivery fee) versus **`control`** ({int(srm['n_control']):,} users, Rs 25 night delivery fee). Day orders carried Rs 15 in both arms with zero fee discrepancies across all delivered orders.
- **Night order volume rose, while conversion showed no clear change:** Over Weeks 9–16, free night delivery raised night orders per assigned user by **+{float(m_ord['diff']):.4f}** (**+{float(m_ord['lift_pct']):.2f}%**, 95% CI: +{float(m_ord['lift_ci_low_pct']):.2f}% to +{float(m_ord['lift_ci_high_pct']):.2f}%, {_fmt_p_eq(float(m_ord['p_value']))}). Night conversion (1+ night order) showed no clear change (**{100.0*float(m_conv['diff']):+.2f} pp**, 95% CI: {100.0*float(m_conv['ci_low']):+.2f} to {100.0*float(m_conv['ci_high']):+.2f} pp, {_fmt_p_eq(float(m_conv['p_value']))}); Night AOV (**{_fmt_rs(float(m_aov['diff']), signed=True)}**, 95% CI: {_fmt_rs(float(m_aov['ci_low']), signed=True)} to {_fmt_rs(float(m_aov['ci_high']), signed=True)}, {_fmt_p_eq(float(m_aov['p_value']))}; descriptive, since it conditions on placing a night order) also showed no clear difference.
- **The lift decayed sharply, but did not vanish in pooled Weeks 13–16:** Weekly lift dropped from **+{float(early['lift_pct']):.2f}%** (95% CI: +{float(early['lift_ci_low_pct']):.2f}% to +{float(early['lift_ci_high_pct']):.2f}%) in Weeks 9–10 to **+{float(late['lift_pct']):.2f}%** in Weeks 13–16. The primary within-user decay test confirms a highly significant drop ({float(decay['diff_in_change']):+.4f} orders/user/week, 95% CI: {float(decay['ci_low']):+.4f} to {float(decay['ci_high']):+.4f}, {_fmt_p_eq(float(decay['p_value']))}), yet the effect {late_verdict}.
- **No detectable day-order spillover:** Post-launch day orders per user differed by **{float(sp_day['diff']):+.4f}** ({float(sp_day['lift_pct']):+.2f}%, 95% CI: {float(sp_day['lift_ci_low_pct']):+.2f}% to {float(sp_day['lift_ci_high_pct']):+.2f}%, {_fmt_p_eq(float(sp_day['p_value']))}), showing neither measurable cannibalisation nor a day-order halo.
- **Economic verdict — the waiver burns cash even before store cost:** Scaling the before-store contribution difference to the {int(we_all['n_free_users']):,} free-arm users gives a **net effect of {_fmt_rs(float(we_all['net_contrib_effect_c_inr']))}** (95% CI: {_fmt_rs(float(we_all['net_contrib_ci_low_inr']))} to {_fmt_rs(float(we_all['net_contrib_ci_high_inr']))}, {_fmt_p_eq(float(we_all['net_contrib_p_value']))}) across Weeks 9–16, and **{_fmt_rs(float(we_late['net_contrib_effect_c_inr']))}** (95% CI: {_fmt_rs(float(we_late['net_contrib_ci_low_inr']))} to {_fmt_rs(float(we_late['net_contrib_ci_high_inr']))}) in Weeks 13–16 alone. Giving up Rs 25 on orders that would have occurred anyway ({_fmt_rs(float(we_all['inframarginal_fees_given_up_a_inr']))} overall) vastly outweighed the before-store contribution earned on incremental orders ({_fmt_rs(float(we_all['incremental_orders_contrib_b_inr']), signed=True)} overall).
- **Randomisation and robustness hold up:** Minor baseline imbalances exist on signup tenure ({float(signup_bal['diff']):+.2f} days, SMD = {float(signup_bal['smd']):+.4f}, {_fmt_p_eq(float(signup_bal['p_value']))}) and pre-launch active share ({100.0*float(active_bal['diff']):+.2f} pp, SMD = {float(active_bal['smd']):+.4f}, {_fmt_p_eq(float(active_bal['p_value']))}), while SRM, city, pre-launch orders, and pre-launch GMV are balanced. Regression adjustment controlling for signup date, city, and pre-launch orders leaves every main effect virtually unchanged; rank tests and 99th-percentile outlier capping confirm the same direction and significance."""
        ),
        new_code_cell(
            """import os
from pathlib import Path
import sys

# Ensure repo root is on sys.path whether executed from repo root or notebooks/
REPO_ROOT = Path.cwd().resolve()
if not (REPO_ROOT / "src").exists():
    REPO_ROOT = REPO_ROOT.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Use repo-local cache directory before importing matplotlib to keep outputs warning-free.
mpl_cache_dir = REPO_ROOT / ".cache" / "matplotlib"
mpl_cache_dir.mkdir(parents=True, exist_ok=True)
os.environ["MPLCONFIGDIR"] = str(mpl_cache_dir)

import duckdb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.pipeline import load_raw_tables, run_cleaning
from src.experiment import compute_all_experiment_metrics

pd.set_option("display.max_colwidth", None)

plt.rcParams.update({
    "figure.dpi": 120,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "font.size": 10,
})


def fmt_p(p: float) -> str:
    if pd.isna(p):
        return "-"
    if p < 1e-16:
        return "p < 1e-16"
    if p < 1e-3:
        return f"{p:.2e}"
    return f"{p:.4f}"


def fmt_p_eq(p: float) -> str:
    if pd.isna(p):
        return "-"
    if p < 1e-16:
        return "p < 1e-16"
    if p < 1e-3:
        return f"p = {p:.2e}"
    return f"p = {p:.4f}"


con = duckdb.connect(":memory:")
load_raw_tables(con, REPO_ROOT / "data")
run_cleaning(con)
exp = compute_all_experiment_metrics(con)
con.close()

srm = exp["randomisation"]["srm"]
print(
    f"ITT panel loaded: {srm['n_total']:,} assigned users "
    f"({srm['n_free']:,} free_delivery, {srm['n_control']:,} control)."
)
exp["fees"]"""
        ),
        new_markdown_cell(
            f"""The fee check above confirms clean treatment implementation across all post-launch delivered orders:
- **Night orders (00:00–03:59 IST):** Rs {fee_night_free:.2f} on all {n_night_free:,} `free_delivery` orders vs Rs {fee_night_ctrl:.2f} on all {n_night_ctrl:,} `control` orders.
- **Day orders (04:00–23:59 IST):** Rs {fee_day_free:.2f} in both arms ({n_day_free:,} `free_delivery`, {n_day_ctrl:,} `control`).

---

## 1. Randomisation & Covariate Balance

We test two requirements of valid randomisation across all **{int(srm['n_total']):,}** assigned users:
1. **Sample Ratio Mismatch (SRM):** Exact split against 50/50.
2. **Pre-launch covariate balance:** City distribution, signup tenure (days before launch), pre-launch orders (Weeks 1–8), pre-launch GMV (Weeks 1–8), and pre-launch active share (1+ pre-launch order), evaluated via standardised mean differences (SMDs) and two-sided p-values."""
        ),
        new_code_cell(
            """srm = exp["randomisation"]["srm"]
city_chi2 = exp["randomisation"]["city_chi2"]
bal = exp["randomisation"]["balance_table"].copy()

print(
    f"Sample Ratio Test (50/50): free_delivery = {srm['n_free']:,} ({srm['free_share_pct']:.3f}%), "
    f"control = {srm['n_control']:,} ({srm['control_share_pct']:.3f}%), "
    f"diff = {srm['diff_users']:+,} users | "
    f"chi2 = {srm['chi2_stat']:.4f}, {fmt_p_eq(srm['chi2_p_value'])} "
    f"(exact binomial {fmt_p_eq(srm['binom_p_value'])})"
)
print(
    f"City distribution chi-square (df={city_chi2['df']}): "
    f"chi2 = {city_chi2['chi2_stat']:.4f}, {fmt_p_eq(city_chi2['p_value'])}"
)

bal_display = pd.DataFrame({
    "Covariate": bal["covariate"],
    "Free Mean": bal["free_mean"].round(4),
    "Control Mean": bal["control_mean"].round(4),
    "Diff (Free - Ctrl)": bal["diff"].round(4),
    "SMD": bal["smd"].round(4),
    "p-value": bal["p_value"].map(fmt_p),
    "p < 0.05": bal["imbalanced_p05"],
})
bal_display"""
        ),
        new_code_cell(
            """fig, ax = plt.subplots(figsize=(9.5, 4.8))
bal_plot = bal.iloc[::-1].reset_index(drop=True)
y = np.arange(len(bal_plot))
colors = ["#dc2626" if flag else "#2563eb" for flag in bal_plot["imbalanced_p05"]]

ax.scatter(bal_plot["abs_smd"], y, s=75, color=colors, zorder=4)
ax.hlines(y, 0, bal_plot["abs_smd"], color=colors, lw=2.0, alpha=0.8)
ax.axvline(0.05, color="#d97706", ls="--", lw=1.3, label="|SMD| = 0.05 (tight balance threshold)")
ax.axvline(0.10, color="#6b7280", ls=":", lw=1.3, label="|SMD| = 0.10 (standard balance threshold)")

for yi, row in bal_plot.iterrows():
    ax.text(
        row["abs_smd"] + 0.0025,
        yi,
        f"SMD={row['smd']:+.3f} ({fmt_p_eq(row['p_value'])})",
        va="center",
        ha="left",
        fontsize=8.5,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 1.0},
    )

# Legend entries for point colours
ax.scatter([], [], s=65, color="#2563eb", label="Balanced (p >= 0.05)")
ax.scatter([], [], s=65, color="#dc2626", label="Imbalanced at p < 0.05")

ax.set_yticks(y)
ax.set_yticklabels(bal_plot["covariate"])
ax.set_xlim(0, 0.115)
ax.set_xlabel("Absolute Standardised Mean Difference (|SMD|)")
ax.set_title("Baseline Covariate Balance (Love Plot, All 42,000 Assigned Users)", fontweight="bold")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, frameon=True, fontsize=8.5)
plt.tight_layout()
plt.show()"""
        ),
        new_markdown_cell(
            f"""**Plain-language verdict on randomisation:**
- **Balanced:** Sample ratio ({int(srm['n_free']):,} vs {int(srm['n_control']):,}, {_fmt_p_eq(float(srm['chi2_p_value']))}), city shares (joint chi-square {_fmt_p_eq(float(city_chi2['p_value']))}, all per-city |SMD| <= 0.013), pre-launch orders ({float(pre_ord_bal['diff']):+.4f}, SMD = {float(pre_ord_bal['smd']):+.4f}, {_fmt_p_eq(float(pre_ord_bal['p_value']))}), and pre-launch GMV ({_fmt_rs(float(pre_gmv_bal['diff']), signed=True)}, SMD = {float(pre_gmv_bal['smd']):+.4f}, {_fmt_p_eq(float(pre_gmv_bal['p_value']))}).
- **Imbalanced at p < 0.05:** Two covariates show small statistically significant imbalances — **signup tenure** ({float(signup_bal['diff']):+.2f} days, SMD = {float(signup_bal['smd']):+.4f}, {_fmt_p_eq(float(signup_bal['p_value']))}; free-arm users signed up about 3 days later on average) and **pre-launch active share** ({100.0*float(active_bal['diff']):+.2f} pp, SMD = {float(active_bal['smd']):+.4f}, {_fmt_p_eq(float(active_bal['p_value']))}; free-arm has slightly fewer zero-order pre-launch users even though total pre-launch orders and GMV are balanced).
- **Does it matter?** Practically, no: both |SMDs| (~0.026 and ~0.031) are well below the 0.05 threshold, and Section 2 directly tests sensitivity by comparing unadjusted effects against OLS regression-adjusted effects controlling for signup date, city, and pre-launch orders.

---

## 2. Main Intention-to-Treat Effects (All 42,000 Assigned Users, Weeks 9–16)

All 42,000 assigned users remain in their assigned arm regardless of whether they placed a night order.
- **Unadjusted:** Per-user means use two-sided Welch's t-tests; ratio metrics (Night AOV, contribution per night order) use a 2,000-replicate stratified user-level cluster bootstrap. All `% lift` 95% CIs include uncertainty in the control mean (delta method for per-user metrics; bootstrap distribution for ratio metrics).
- **Regression-adjusted:** OLS controlling for `city`, `signup_days_before_launch`, and `pre_orders` (HC3 robust SEs for per-user outcomes; user-clustered SEs for order-level outcomes) is shown directly beside each unadjusted estimate to test whether the baseline imbalance shifts any conclusion.
- **Descriptive label on per-night-order rows:** Night AOV and contribution per night order are labelled **descriptive** because restricting to night orders conditions on behaviour after treatment."""
        ),
        new_code_cell(
            """me = exp["main_effects"]["summary"].copy()

def _ci_str(lo: float, hi: float, dec: int = 4) -> str:
    return f"[{lo:+.{dec}f}, {hi:+.{dec}f}]"

def _lift_ci_str(row: pd.Series) -> str:
    if pd.isna(row["lift_pct"]):
        return "n/a (ctrl < 0)"
    return f"{row['lift_pct']:+.2f}% [{row['lift_ci_low_pct']:+.2f}%, {row['lift_ci_high_pct']:+.2f}%]"

me_display = pd.DataFrame({
    "Metric": me["metric"],
    "Free": me["free_mean"].round(4),
    "Control": me["control_mean"].round(4),
    "Unadj Diff": me["diff"].round(4),
    "Unadj 95% CI": [
        _ci_str(r["ci_low"], r["ci_high"], 4 if r["unit"] != "Rs" else 2)
        for _, r in me.iterrows()
    ],
    "Unadj p": me["p_value"].map(fmt_p),
    "% Lift (95% CI)": [_lift_ci_str(r) for _, r in me.iterrows()],
    "Reg-Adj Diff": me["adj_diff"].round(4),
    "Reg-Adj 95% CI": [
        _ci_str(r["adj_ci_low"], r["adj_ci_high"], 4 if r["unit"] != "Rs" else 2)
        for _, r in me.iterrows()
    ],
    "Reg-Adj p": me["adj_p_value"].map(fmt_p),
})
me_display"""
        ),
        new_code_cell(
            """fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.2))
me_idx = me.set_index("metric_key")

def _plot_unadj_vs_adj(ax, key, title, xlabel, scale=1.0, fmt_str=None):
    r = me_idx.loc[key]
    y_pos = [1, 0]
    vals = [r["diff"] * scale, r["adj_diff"] * scale]
    err_lo = [(r["diff"] - r["ci_low"]) * scale, (r["adj_diff"] - r["adj_ci_low"]) * scale]
    err_hi = [(r["ci_high"] - r["diff"]) * scale, (r["adj_ci_high"] - r["adj_diff"]) * scale]
    colors = ["#2563eb", "#059669"]
    labels = ["Unadjusted", "Regression-adjusted"]

    ax.axvline(0, color="#111827", lw=1.0, ls="--", alpha=0.7)
    for yi, v, lo, hi, c, lbl in zip(y_pos, vals, err_lo, err_hi, colors, labels):
        ax.errorbar(v, yi, xerr=[[lo], [hi]], fmt="o", color=c, capsize=5, lw=2.0, markersize=7, label=lbl)
        txt = fmt_str.format(v) if fmt_str else f"{v:+.3f}"
        ax.text(v, yi + 0.16, txt, ha="center", va="bottom", fontsize=9)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.set_ylim(-0.55, 1.65)
    ax.set_title(title, fontweight="bold", fontsize=10.5)
    ax.set_xlabel(xlabel)

_plot_unadj_vs_adj(
    axes[0, 0], "night_orders",
    "A. Night Orders per Assigned User (Primary)",
    "Treatment Effect (orders / user)",
    fmt_str="{:+.4f}",
)
_plot_unadj_vs_adj(
    axes[0, 1], "night_converted",
    "B. Night Conversion (1+ Night Order)",
    "Treatment Effect (percentage points)",
    scale=100.0,
    fmt_str="{:+.2f} pp",
)
_plot_unadj_vs_adj(
    axes[1, 0], "night_aov",
    "C. Night AOV (User-Clustered; Descriptive)",
    "Treatment Effect (Rs / night order)",
    fmt_str="Rs {:+.2f}",
)

# Panel D: Contribution per user (before & after store cost), unadjusted vs adjusted
ax_d = axes[1, 1]
ax_d.axvline(0, color="#111827", lw=1.0, ls="--", alpha=0.7)
d_specs = [
    ("night_contrib_pre_store", "Before store (Unadj)", "diff", "ci_low", "ci_high", 3, "#2563eb"),
    ("night_contrib_pre_store", "Before store (Reg-Adj)", "adj_diff", "adj_ci_low", "adj_ci_high", 2, "#059669"),
    ("night_contrib_post_store", "After store (Unadj)", "diff", "ci_low", "ci_high", 1, "#2563eb"),
    ("night_contrib_post_store", "After store (Reg-Adj)", "adj_diff", "adj_ci_low", "adj_ci_high", 0, "#059669"),
]
for key, lbl, col_v, col_lo, col_hi, yi, c in d_specs:
    r = me_idx.loc[key]
    v = r[col_v]
    ax_d.errorbar(
        v, yi,
        xerr=[[v - r[col_lo]], [r[col_hi] - v]],
        fmt="o", color=c, capsize=4, lw=2.0, markersize=6.5,
    )
    ax_d.text(v, yi + 0.18, f"Rs {v:+.2f}", ha="center", va="bottom", fontsize=8.5)
ax_d.set_yticks([3, 2, 1, 0])
ax_d.set_yticklabels([s[1] for s in d_specs], fontsize=9)
ax_d.set_ylim(-0.5, 3.7)
ax_d.set_title("D. Night Contribution per User (Before & After Store Cost)", fontweight="bold", fontsize=10.5)
ax_d.set_xlabel("Treatment Effect (Rs / assigned user)")

handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.01), ncol=2, frameon=True, fontsize=9.5)
fig.suptitle("Main ITT Effects: Unadjusted vs Regression-Adjusted (95% CIs)", fontsize=12, fontweight="bold")
plt.tight_layout(rect=[0, 0.04, 1, 0.96])
plt.show()"""
        ),
        new_markdown_cell(
            f"""**Key takeaways from Section 2:**
1. **Baseline imbalance does not change any conclusion:** Controlling for city, signup date, and pre-launch orders moves the primary night-orders effect by only `{float(m_ord['adj_shift']):+.4f}` (`{float(m_ord['diff']):+.4f}` unadjusted vs `{float(m_ord['adj_diff']):+.4f}` adjusted), conversion by `{100.0*float(m_conv['adj_shift']):+.3f} pp`, Night AOV by `{_fmt_rs(float(m_aov['adj_shift']), signed=True)}`, and before-store contribution per user by `{_fmt_rs(float(m_pre_u['adj_shift']), signed=True)}`.
2. **Conversion and basket size:** Night conversion (1+ night order) showed no clear change (**{100.0*float(m_conv['diff']):+.2f} pp**, 95% CI: {100.0*float(m_conv['ci_low']):+.2f} to {100.0*float(m_conv['ci_high']):+.2f} pp, {_fmt_p_eq(float(m_conv['p_value']))}). Night AOV — a **descriptive** comparison because it conditions on post-treatment ordering behaviour — also showed no clear difference (`{_fmt_rs(float(m_aov['diff']), signed=True)}`, 95% CI: {_fmt_rs(float(m_aov['ci_low']), signed=True)} to {_fmt_rs(float(m_aov['ci_high']), signed=True)}, {_fmt_p_eq(float(m_aov['p_value']))}).
3. **Margin impact — before-store contribution is the money actually lost:** Per assigned user, night contribution **before** store cost fell by **{_fmt_rs(float(m_pre_u['diff']), signed=True)}** (95% CI: {_fmt_rs(float(m_pre_u['ci_low']), signed=True)} to {_fmt_rs(float(m_pre_u['ci_high']), signed=True)}, {_fmt_p_eq(float(m_pre_u['p_value']))}); this is the real cash impact of the waiver. The larger after-store-cost gap between arms (**{_fmt_rs(float(m_post_u['diff']), signed=True)}/user**) is **partly re-allocation**: total night store cost is fixed across both arms combined, so the free-delivery arm absorbs a larger share of it simply because it places more orders. On a descriptive per-night-order basis (conditioning on post-treatment orders), contribution before store cost fell by **{_fmt_rs(float(m_pre_o['diff']), signed=True)}/order** (almost exactly the Rs 25 waived fee), and after allocated store cost by **{_fmt_rs(float(m_post_o['diff']), signed=True)}/order**.

---

## 3. Novelty & Decay Over Time (Weeks 9–16)

Individual weekly cuts are **exploratory**. To test formally whether the treatment effect decays over time without assuming a linear trend across weeks, we specify **one primary test**:
- **Primary decay test:** Each user's within-user change in weekly night ordering rate — `(Weeks 13–16 weekly rate) minus (Weeks 9–10 weekly rate)` — compared between `free_delivery` and `control` via a two-sided Welch's t-test."""
        ),
        new_code_cell(
            """wk = exp["novelty"]["weekly"].copy()
pooled = exp["novelty"]["pooled"].copy()
decay = exp["novelty"]["primary_decay_test"]

wk_display = pd.DataFrame({
    "Week": wk["week"],
    "Post-Launch Wk": wk["post_launch_week"],
    "Free Orders": wk["free_orders"],
    "Control Orders": wk["control_orders"],
    "Free / User": wk["free_rate"].round(4),
    "Control / User": wk["control_rate"].round(4),
    "% Lift": wk["lift_pct"].round(2),
    "Lift 95% CI (%)": [
        f"[{lo:+.2f}%, {hi:+.2f}%]"
        for lo, hi in zip(wk["lift_ci_low_pct"], wk["lift_ci_high_pct"])
    ],
    "p-value": wk["p_value"].map(fmt_p),
})
print("Exploratory Weekly Trajectory (Weeks 9-16):")
wk_display"""
        ),
        new_code_cell(
            """pooled_display = pd.DataFrame({
    "Period": pooled["period"],
    "Free Orders": pooled["free_orders"],
    "Control Orders": pooled["control_orders"],
    "Free Rate (/user/wk)": pooled["free_weekly_rate"].round(4),
    "Ctrl Rate (/user/wk)": pooled["control_weekly_rate"].round(4),
    "Diff (/user/wk)": pooled["diff"].round(4),
    "Diff 95% CI": [
        f"[{lo:+.4f}, {hi:+.4f}]"
        for lo, hi in zip(pooled["ci_low"], pooled["ci_high"])
    ],
    "% Lift (95% CI)": [
        f"{l:+.2f}% [{lo:+.2f}%, {hi:+.2f}%]"
        for l, lo, hi in zip(pooled["lift_pct"], pooled["lift_ci_low_pct"], pooled["lift_ci_high_pct"])
    ],
    "p-value": pooled["p_value"].map(fmt_p),
})
print(
    f"PRIMARY DECAY TEST — {decay['test_name']}:\\n"
    f"  Free arm change (Late - Early)   : {decay['free_change']:+.5f} orders/user/week\\n"
    f"  Control arm change (Late - Early): {decay['control_change']:+.5f} orders/user/week\\n"
    f"  Diff-in-change (Free - Control)  : {decay['diff_in_change']:+.5f} orders/user/week "
    f"(95% CI: [{decay['ci_low']:+.5f}, {decay['ci_high']:+.5f}], "
    f"t = {decay['t_stat']:.2f}, {fmt_p_eq(decay['p_value'])})"
)
pooled_display"""
        ),
        new_code_cell(
            """fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2))

# Left panel: weekly ordering rates by arm
ax0 = axes[0]
ax0.axvspan(8.7, 10.3, color="#fef3c7", alpha=0.55, label="Early window (Weeks 9-10)")
ax0.axvspan(12.7, 16.3, color="#e0e7ff", alpha=0.55, label="Late window (Weeks 13-16)")
ax0.plot(wk["week"], wk["free_rate"], marker="o", lw=2.2, color="#2563eb", label="Free delivery (Rs 0)")
ax0.plot(wk["week"], wk["control_rate"], marker="s", lw=2.2, color="#64748b", label="Control (Rs 25)")
ax0.set_xticks(wk["week"])
ax0.set_xlabel("Experiment Week (Launch = Week 9)")
ax0.set_ylabel("Night Orders per Assigned User")
ax0.set_title("Weekly Night Order Rate by Arm", fontweight="bold")
ax0.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, frameon=True, fontsize=8.5)

# Right panel: weekly % lift with 95% delta-method CIs + pooled windows
ax1 = axes[1]
ax1.axvspan(8.7, 10.3, color="#fef3c7", alpha=0.55)
ax1.axvspan(12.7, 16.3, color="#e0e7ff", alpha=0.55)
ax1.axhline(0, color="#111827", lw=1.1, ls="--")

yerr_lo = wk["lift_pct"] - wk["lift_ci_low_pct"]
yerr_hi = wk["lift_ci_high_pct"] - wk["lift_pct"]
ax1.errorbar(
    wk["week"], wk["lift_pct"],
    yerr=[yerr_lo, yerr_hi],
    fmt="o-", color="#2563eb", capsize=4, lw=2.0, markersize=6,
    label="Weekly % lift (95% delta-method CI)",
)

early_row = pooled.iloc[0]
late_row = pooled.iloc[1]
ax1.hlines(
    early_row["lift_pct"], 8.8, 10.2, color="#d97706", lw=3.0,
    label=f"Pooled Wks 9-10: {early_row['lift_pct']:+.1f}% [{early_row['lift_ci_low_pct']:+.1f}%, {early_row['lift_ci_high_pct']:+.1f}%]",
)
ax1.hlines(
    late_row["lift_pct"], 12.8, 16.2, color="#4f46e5", lw=3.0,
    label=f"Pooled Wks 13-16: {late_row['lift_pct']:+.1f}% [{late_row['lift_ci_low_pct']:+.1f}%, {late_row['lift_ci_high_pct']:+.1f}%]",
)

ax1.set_xticks(wk["week"])
ax1.set_xlabel("Experiment Week (Launch = Week 9)")
ax1.set_ylabel("Relative Lift vs Control (%)")
ax1.set_title("Weekly Night Order Lift & Pooled Early vs Late Windows", fontweight="bold")
ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=1, frameon=True, fontsize=8.5)

plt.tight_layout()
plt.show()"""
        ),
        new_markdown_cell(
            f"""**Interpretation (following the computed intervals):**
- **Sharp novelty decay is confirmed:** The primary within-user test shows the free-delivery arm slowed by `{float(decay['free_change']):+.4f}` orders/user/week from Weeks 9–10 to Weeks 13–16 while control edged up `{float(decay['control_change']):+.4f}`, a difference of **`{float(decay['diff_in_change']):+.4f}` orders/user/week** (95% CI: `{float(decay['ci_low']):+.4f}` to `{float(decay['ci_high']):+.4f}`, {_fmt_p_eq(float(decay['p_value']))}).
- **Do not overclaim from Week 16 alone:** Although Week 16 had a noisy point estimate of `{float(wk16['lift_pct']):+.2f}%` (95% CI: `{float(wk16['lift_ci_low_pct']):+.2f}%` to `{float(wk16['lift_ci_high_pct']):+.2f}%`), pooling Weeks 13–16 gives **+{float(late['lift_pct']):.2f}%** with a 95% CI of **+{float(late['lift_ci_low_pct']):.2f}% to +{float(late['lift_ci_high_pct']):.2f}%** ({_fmt_p_eq(float(late['p_value']))}). Because the late-period CI sits strictly above zero, the right conclusion is that the lift **decayed sharply (by roughly three-quarters) but had not vanished** over Weeks 13–16.

---

## 4. Day-Order Spillover (Guardrail) & Exploratory Heterogeneity

### 4.1 Day-Order Spillover (Guardrail)
We test whether waiving night delivery fees cannibalises daytime orders or creates a daytime halo. Pre-launch orders are included as a baseline anchor."""
        ),
        new_code_cell(
            """sp = exp["spillover"].copy()
sp_display = pd.DataFrame({
    "Metric": sp["metric"],
    "Free Mean": sp["free_mean"].round(4),
    "Control Mean": sp["control_mean"].round(4),
    "Unadj Diff": sp["diff"].round(4),
    "Unadj 95% CI": [
        f"[{lo:+.4f}, {hi:+.4f}]" if u == "orders" else f"[{lo:+.2f}, {hi:+.2f}]"
        for lo, hi, u in zip(sp["ci_low"], sp["ci_high"], sp["unit"])
    ],
    "% Lift (95% CI)": [
        f"{l:+.2f}% [{lo:+.2f}%, {hi:+.2f}%]"
        for l, lo, hi in zip(sp["lift_pct"], sp["lift_ci_low_pct"], sp["lift_ci_high_pct"])
    ],
    "Unadj p": sp["p_value"].map(fmt_p),
    "Reg-Adj Diff": sp["adj_diff"].map(lambda v: "-" if pd.isna(v) else f"{v:.4f}"),
    "Reg-Adj p": sp["adj_p_value"].map(fmt_p),
})
sp_display"""
        ),
        new_markdown_cell(
            f"""- **Day-order guardrail passes:** Post-launch day orders per user show no statistically significant difference ({float(sp_day['diff']):+.4f} orders/user, 95% CI: {float(sp_day['ci_low']):+.4f} to {float(sp_day['ci_high']):+.4f}, {_fmt_p_eq(float(sp_day['p_value']))}; regression-adjusted {float(sp_day['adj_diff']):+.4f}, {_fmt_p_eq(float(sp_day['adj_p_value']))}).
- **Secondary day-GMV check:** Unadjusted post-launch day GMV per user is not statistically significant ({_fmt_rs(float(sp_gmv['diff']), signed=True)}, 95% CI: {_fmt_rs(float(sp_gmv['ci_low']), signed=True)} to {_fmt_rs(float(sp_gmv['ci_high']), signed=True)}, {_fmt_p_eq(float(sp_gmv['p_value']))}); regression-adjusted day GMV is slightly positive ({_fmt_rs(float(sp_gmv['adj_diff']), signed=True)}, {_fmt_p_eq(float(sp_gmv['adj_p_value']))}, ~1.5% of baseline), a small secondary signal that is sensitive to adjustment and not backed by a significant day-order count lift.

### 4.2 Exploratory Heterogeneity by City & Pre-Launch Order Frequency

> **Exploratory label:** Subgroup cuts by city and prior order frequency (Weeks 1–8) are **exploratory** and unadjusted for multiple comparisons. Use them to check directional consistency, not to cherry-pick targeting rules."""
        ),
        new_code_cell(
            """by_city = exp["by_city"].copy()
city_display = pd.DataFrame({
    "City (Exploratory)": by_city["city"],
    "N Free": by_city["n_free"],
    "N Ctrl": by_city["n_control"],
    "Free / User": by_city["free_night_orders_per_user"].round(4),
    "Ctrl / User": by_city["control_night_orders_per_user"].round(4),
    "% Lift (95% CI)": [
        f"{l:+.2f}% [{lo:+.2f}%, {hi:+.2f}%]"
        for l, lo, hi in zip(by_city["lift_pct"], by_city["lift_ci_low_pct"], by_city["lift_ci_high_pct"])
    ],
    "Order p": by_city["p_value"].map(fmt_p),
    "Pre-Store Contrib Diff (Rs/user)": by_city["contrib_pre_store_diff"].round(2),
    "Post-Store Contrib Diff (Rs/user)": by_city["contrib_post_store_diff"].round(2),
})
city_display"""
        ),
        new_code_cell(
            """by_freq = exp["by_prior_frequency"].copy()
freq_display = pd.DataFrame({
    "Pre-Launch Orders (Exploratory)": by_freq["prior_freq_tier"],
    "N Free": by_freq["n_free"],
    "N Ctrl": by_freq["n_control"],
    "Free / User": by_freq["free_night_orders_per_user"].round(4),
    "Ctrl / User": by_freq["control_night_orders_per_user"].round(4),
    "% Lift (95% CI)": [
        f"{l:+.2f}% [{lo:+.2f}%, {hi:+.2f}%]"
        for l, lo, hi in zip(by_freq["lift_pct"], by_freq["lift_ci_low_pct"], by_freq["lift_ci_high_pct"])
    ],
    "Order p": by_freq["p_value"].map(fmt_p),
    "Pre-Store Contrib Diff (Rs/user)": by_freq["contrib_pre_store_diff"].round(2),
})
freq_display"""
        ),
        new_code_cell(
            """fig, axes = plt.subplots(1, 2, figsize=(14.5, 4.9), sharey=False)
overall_lift = exp["main_effects"]["summary"].set_index("metric_key").loc["night_orders", "lift_pct"]

# Left: By City
ax0 = axes[0]
y_c = np.arange(len(by_city))
ax0.axvline(0, color="#111827", lw=1.0)
ax0.axvline(overall_lift, color="#2563eb", lw=1.3, ls="--", label=f"Overall lift ({overall_lift:+.2f}%)")
ax0.errorbar(
    by_city["lift_pct"], y_c,
    xerr=[by_city["lift_pct"] - by_city["lift_ci_low_pct"], by_city["lift_ci_high_pct"] - by_city["lift_pct"]],
    fmt="o", color="#0f766e", capsize=4, lw=2.0, markersize=7, label="Subgroup % lift (95% delta-method CI)",
)
for yi, r in by_city.iterrows():
    ax0.text(r["lift_pct"], yi - 0.14, f"{r['lift_pct']:+.1f}%", ha="center", va="bottom", fontsize=9)
ax0.set_yticks(y_c)
ax0.set_yticklabels(by_city["city"])
ax0.invert_yaxis()
ax0.set_ylim(len(by_city) - 0.35, -0.65)
ax0.set_xlabel("Night Orders / User Relative Lift (%)")
ax0.set_title("Exploratory: Lift by City", fontweight="bold")

# Right: By Prior Frequency Tier
ax1 = axes[1]
y_f = np.arange(len(by_freq))
ax1.axvline(0, color="#111827", lw=1.0)
ax1.axvline(overall_lift, color="#2563eb", lw=1.3, ls="--")
ax1.errorbar(
    by_freq["lift_pct"], y_f,
    xerr=[by_freq["lift_pct"] - by_freq["lift_ci_low_pct"], by_freq["lift_ci_high_pct"] - by_freq["lift_pct"]],
    fmt="o", color="#7c3aed", capsize=4, lw=2.0, markersize=7,
)
for yi, r in by_freq.iterrows():
    ax1.text(r["lift_pct"], yi - 0.14, f"{r['lift_pct']:+.1f}%", ha="center", va="bottom", fontsize=9)
ax1.set_yticks(y_f)
ax1.set_yticklabels([f"{t} pre-launch orders" for t in by_freq["prior_freq_tier"]])
ax1.invert_yaxis()
ax1.set_ylim(len(by_freq) - 0.35, -0.65)
ax1.set_xlabel("Night Orders / User Relative Lift (%)")
ax1.set_title("Exploratory: Lift by Pre-Launch Order Frequency (Weeks 1-8)", fontweight="bold")

handles, labels = ax0.get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.02), ncol=2, frameon=True, fontsize=9)
fig.suptitle("Exploratory Subgroup Heterogeneity (Unadjusted for Multiple Comparisons)", fontsize=12, fontweight="bold")
plt.tight_layout(rect=[0, 0.06, 1, 0.94])
plt.show()"""
        ),
        new_markdown_cell(
            f"""**Exploratory pattern:** Every city and every pre-launch order frequency tier shows a positive night-order point estimate (Hyderabad's 95% CI slightly crosses zero at `{float(hyd_city['lift_ci_low_pct']):+.2f}%` to `{float(hyd_city['lift_ci_high_pct']):+.2f}%`, {_fmt_p_eq(float(hyd_city['p_value']))}), and **every single city and prior-frequency tier loses before-store contribution per user** (between {_fmt_rs(sub_max_pre)} and {_fmt_rs(sub_min_pre)} per user). There is no subgroup where the Rs 25 waiver pays for itself.

---

## 5. Robustness Checks: Rank Tests & Capped-Outlier Sensitivity

Because {zero_night_pct:.1f}% of users place zero night orders and heavy buyers place up to {max_night_orders} orders, we verify that the main result is neither an artefact of normality assumptions nor driven by extreme power users."""
        ),
        new_code_cell(
            """rank_df = exp["robustness"]["rank_tests"].copy()
rank_display = pd.DataFrame({
    "Metric": rank_df["metric"],
    "N Free": rank_df["n_free"],
    "N Ctrl": rank_df["n_control"],
    "Free Median": rank_df["free_median"].round(2),
    "Ctrl Median": rank_df["control_median"].round(2),
    "P(Free > Ctrl)": rank_df["prob_free_gt_ctrl"].round(4),
    "Mann-Whitney p": rank_df["p_value"].map(fmt_p),
})
rank_display"""
        ),
        new_code_cell(
            """cap_df = exp["robustness"]["capped_outliers"].copy()
cap_display = pd.DataFrame({
    "Specification": cap_df["specification"],
    "Users Capped": cap_df["users_capped"],
    "Free Mean": cap_df["free_mean"].round(4),
    "Ctrl Mean": cap_df["control_mean"].round(4),
    "Diff (95% CI)": [
        f"{d:+.4f} [{lo:+.4f}, {hi:+.4f}]"
        for d, lo, hi in zip(cap_df["diff"], cap_df["ci_low"], cap_df["ci_high"])
    ],
    "% Lift (95% CI)": [
        f"{l:+.2f}% [{lo:+.2f}%, {hi:+.2f}%]"
        for l, lo, hi in zip(cap_df["lift_pct"], cap_df["lift_ci_low_pct"], cap_df["lift_ci_high_pct"])
    ],
    "Welch p": cap_df["p_value"].map(fmt_p),
})
cap_display"""
        ),
        new_markdown_cell(
            f"""**Robustness verdict:**
- **Non-parametric rank tests agree:** Across all 42,000 ITT users, Mann-Whitney U confirms higher night order counts in `free_delivery` ({_fmt_p_eq(float(rb_rank.iloc[0]['p_value']))}) and lower before-store contribution per user ({_fmt_p_eq(float(rb_rank.iloc[2]['p_value']))}). A **descriptive** rank comparison restricted to active night buyers (1+ order, which conditions on post-treatment behaviour) shows higher order counts in the free arm (P(Free > Ctrl) = {float(rb_rank.iloc[1]['prob_free_gt_ctrl']):.4f}, {_fmt_p_eq(float(rb_rank.iloc[1]['p_value']))}).
- **Outliers do not drive the result:** Capping night orders at the 99th percentile ({int(cap_99['cap_value'])} orders, affecting {int(cap_99['users_capped'])} users) yields a **+{float(cap_99['lift_pct']):.2f}%** lift (95% CI: +{float(cap_99['lift_ci_low_pct']):.2f}% to +{float(cap_99['lift_ci_high_pct']):.2f}%, {_fmt_p_eq(float(cap_99['p_value']))}) — virtually identical to the uncapped +{float(m_ord['lift_pct']):.2f}% headline.

---

## 6. Waiver Economics (All Weeks 9–16 & Late Weeks 13–16)

To evaluate whether the Rs 25 night-fee waiver pays for itself on a marginal (before-store-cost) basis, we **lead with the net economic effect `(c)`** on the {int(we_all['n_free_users']):,} free-arm users and decompose it algebraically:

$$
\\underbrace{{(c)\\;\\text{{Net before-store contribution effect}}}}_{{(\\bar{{c}}_{{\\text{{free}}}} - \\bar{{c}}_{{\\text{{ctrl}}}}) \\times N_{{\\text{{free}}}}}}
\\;=\\;
\\underbrace{{(a)\\;\\text{{Fees given up on inframarginal orders}}}}_{{-r_{{\\text{{ctrl}}}} \\times N_{{\\text{{free}}}} \\times \\text{{Rs }}25}}
\\;+\\;
\\underbrace{{(b)\\;\\text{{Contribution from incremental orders}}}}_{{(r_{{\\text{{free}}}} - r_{{\\text{{ctrl}}}}) \\times N_{{\\text{{free}}}} \\times m_{{\\text{{free}}}}}}
\\;+\\;
\\underbrace{{\\text{{Non-fee per-order mix residual}}}}_{{r_{{\\text{{ctrl}}}} \\times N_{{\\text{{free}}}} \\times (m_{{\\text{{free}}}} - (m_{{\\text{{ctrl}}}} - 25))}}
$$

where $m_{{\\text{{free}}}}$ and $m_{{\\text{{ctrl}}}}$ are before-store contribution per night order in each arm. Note that **total nominal waived fees** (`free_night_orders × Rs 25`) is shown only as a labelled memo figure and is **not** the economic cost, because it counts Rs 25 on incremental orders that would never have occurred at Rs 25."""
        ),
        new_code_cell(
            """we = exp["waiver_economics"].copy()

rows = []
for _, r in we.iterrows():
    rows.append({
        "Period": r["period"],
        "(c) Net Before-Store Effect (Rs)": f"{r['net_contrib_effect_c_inr']:,.2f}",
        "(c) 95% CI (Rs)": f"[{r['net_contrib_ci_low_inr']:,.2f}, {r['net_contrib_ci_high_inr']:,.2f}]",
        "(a) Fees Given Up on Inframarginal Orders (Rs)": f"{r['inframarginal_fees_given_up_a_inr']:,.2f}",
        "(b) Contribution from Incremental Orders (Rs)": f"{r['incremental_orders_contrib_b_inr']:+,.2f}",
        "Non-Fee Mix Residual (Rs)": f"{r['non_fee_mix_residual_inr']:+,.2f}",
        "Reconciled (a)+(b)+Mix (Rs)": f"{r['reconciliation_check_inr']:,.2f}",
    })
pd.DataFrame(rows)"""
        ),
        new_code_cell(
            """memo_rows = []
for _, r in we.iterrows():
    memo_rows.append({
        "Period": r["period"],
        "Free Night Orders": f"{int(r['free_night_orders']):,}",
        "Est. Inframarginal Orders": f"{r['inframarginal_orders_est']:,.1f}",
        "Incremental Night Orders (95% CI)": (
            f"{r['incremental_night_orders']:,.1f} "
            f"[{r['inc_orders_ci_low']:,.1f}, {r['inc_orders_ci_high']:,.1f}]"
        ),
        "Pre-Store Contrib / Free Order (Rs)": f"{r['contrib_pre_store_per_free_order']:.2f}",
        "Inframarginal Fees / Inc. Order (Rs)": f"{r['inframarginal_fees_per_inc_order']:.2f}",
        "Mix Residual / Inc. Order (Rs)": f"{r['non_fee_mix_residual_per_inc_order']:+.2f}",
        "Net Effect / Inc. Order (Rs)": f"{r['net_effect_per_inc_order']:.2f}",
        "Memo: Total Nominal Waived Fees — NOT Cost (Rs)": f"{r['total_nominal_waived_fees_inr']:,.2f}",
        "Memo: Nominal Waived Fees / Inc. Order (Rs)": f"{r['nominal_waived_fees_per_inc_order']:.2f}",
    })
pd.DataFrame(memo_rows)"""
        ),
        new_code_cell(
            """fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.4), sharey=True)

for ax, (_, r) in zip(axes, we.iterrows()):
    labels = [
        "(a) Inframarginal\\nfees given up",
        "(b) Incremental\\norders contrib",
        "Non-fee mix\\nresidual",
        "(c) Net effect\\n(reconciled)",
    ]
    vals = [
        r["inframarginal_fees_given_up_a_inr"] / 1e5,
        r["incremental_orders_contrib_b_inr"] / 1e5,
        r["non_fee_mix_residual_inr"] / 1e5,
        r["net_contrib_effect_c_inr"] / 1e5,
    ]
    colors = ["#dc2626", "#059669", "#64748b", "#1e293b"]
    x = np.arange(len(labels))
    bars = ax.bar(x, vals, color=colors, width=0.58)
    ax.axhline(0, color="#111827", lw=1.1)

    # 95% CI on (c) Net effect
    net_v = vals[3]
    net_lo = (r["net_contrib_effect_c_inr"] - r["net_contrib_ci_low_inr"]) / 1e5
    net_hi = (r["net_contrib_ci_high_inr"] - r["net_contrib_effect_c_inr"]) / 1e5
    ax.errorbar(3, net_v, yerr=[[net_lo], [net_hi]], fmt="none", ecolor="#f59e0b", elinewidth=2.2, capsize=6, zorder=5, label="95% CI on (c) Net effect")

    for xi, v in zip(x, vals):
        offset = -0.22 if v < 0 else 0.14
        va = "top" if v < 0 else "bottom"
        # Shift label slightly further down on bar 3 to clear error bar cap
        if xi == 3:
            offset = -(net_lo + 0.18)
        ax.text(xi, v + offset, f"Rs {v:+.2f}L", ha="center", va=va, fontsize=9, fontweight="bold" if xi == 3 else "normal")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.8)
    ax.set_title(r["period"], fontweight="bold")
    ax.set_ylim(-4.35, 1.45)

axes[0].set_ylabel("Before-Store Contribution Impact (Rs Lakhs)")
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.02), ncol=1, frameon=True, fontsize=9)
fig.suptitle("Waiver Economics Decomposition: (a) + (b) + Mix Residual = (c) Net Effect (21,098 Free-Arm Users)", fontsize=11.5, fontweight="bold")
plt.tight_layout(rect=[0, 0.05, 1, 0.94])
plt.show()"""
        ),
        new_markdown_cell(
            f"""**Waiver economics takeaway:**
- **All post-launch weeks (9–16):** The waiver produced a net before-store loss of **{_fmt_rs(float(we_all['net_contrib_effect_c_inr']))}** (95% CI: {_fmt_rs(float(we_all['net_contrib_ci_low_inr']))} to {_fmt_rs(float(we_all['net_contrib_ci_high_inr']))}), reconciling exactly as **{_fmt_rs(float(we_all['inframarginal_fees_given_up_a_inr']))}** in fees given up on ~{float(we_all['inframarginal_orders_est']):,.0f} orders that would have happened anyway, plus **{_fmt_rs(float(we_all['incremental_orders_contrib_b_inr']), signed=True)}** earned on ~{float(we_all['incremental_night_orders']):,.0f} incremental orders (at {_fmt_rs(float(we_all['contrib_pre_store_per_free_order']))}/order), plus **{_fmt_rs(float(we_all['non_fee_mix_residual_inr']), signed=True)}** from the tiny per-order non-fee margin mix difference. Divided per incremental order, each extra order gave up **{_fmt_rs(float(we_all['inframarginal_fees_per_inc_order']))}** in inframarginal fees, earned **{_fmt_rs(float(we_all['contrib_pre_store_per_free_order']), signed=True)}** before store cost, and carried a **{_fmt_rs(float(we_all['non_fee_mix_residual_per_inc_order']), signed=True)}** non-fee mix residual — netting **{_fmt_rs(float(we_all['net_effect_per_inc_order']))}** per incremental order.
- **Late period (Weeks 13–16):** As lift faded to +{float(we_late['lift_pct']):.2f}%, the net before-store loss was **{_fmt_rs(float(we_late['net_contrib_effect_c_inr']))}** (95% CI: {_fmt_rs(float(we_late['net_contrib_ci_low_inr']))} to {_fmt_rs(float(we_late['net_contrib_ci_high_inr']))}). Per incremental order, that is **-{_fmt_rs(float(we_late['inframarginal_fees_per_inc_order']))}** in inframarginal fee giveaways, **{_fmt_rs(float(we_late['contrib_pre_store_per_free_order']), signed=True)}** earned before store cost, and **{_fmt_rs(float(we_late['non_fee_mix_residual_per_inc_order']), signed=True)}** non-fee mix residual — netting **{_fmt_rs(float(we_late['net_effect_per_inc_order']))}** per incremental order (inframarginal fee giveaways nearly **9×** the margin earned).

---

## 7. How This Result Could Be Wrong

Before acting on this experiment, we audit six concrete threats to validity and state plainly **what the data can say** and **what the data cannot say** about each."""
        ),
        new_code_cell(
            """ops = exp["threats"]["ops_by_arm"].copy()
canc = exp["threats"]["cancellations_by_arm"].copy()
diag = ops.merge(canc[["experiment_group", "cancelled", "cancellation_rate_pct"]], on="experiment_group")
print(
    f"Arm-level operational diagnostics (post-launch night):\\n"
    f"  On-time % diff (Free - Control) : {exp['threats']['on_time_diff_pp']:+.2f} pp ({fmt_p_eq(exp['threats']['on_time_p_value'])})\\n"
    f"  Cancellation rate chi2 p-value  : {fmt_p(exp['threats']['cancellation_p_value'])}\\n"
    f"  Refund Rs/user diff (Free-Ctrl) : Rs {exp['threats']['refund_per_user_diff']:+.2f} ({fmt_p_eq(exp['threats']['refund_per_user_p_value'])})"
)
diag.round(2)"""
        ),
        new_markdown_cell(
            f"""| Threat | Mechanism | What the Data Can Say | What the Data Cannot Say |
|---|---|---|---|
| **1. SUTVA / shared rider & store capacity** | Both arms share the same 16 night stores and rider fleet; extra free-delivery demand could congest delivery and suppress control orders, inflating apparent lift. | Night on-time % (`{float(ops.loc['free_delivery', 'on_time_pct']):.2f}%` free vs `{float(ops.loc['control', 'on_time_pct']):.2f}%` control, {_fmt_p_eq(float(th['on_time_p_value']))}) and mean delivery time (`{float(ops.loc['free_delivery', 'avg_delivered_minutes']):.2f}` vs `{float(ops.loc['control', 'avg_delivered_minutes']):.2f}` min) are indistinguishable between arms. | Market-wide congestion hits **both** arms simultaneously, so an individual-randomised test cannot observe whether control demand would be higher (or lower) if all users faced Rs 25 (requires cluster/switchback randomisation). |
| **2. Short 8-week horizon & habit formation** | Growth argues waiving delivery fees builds a sticky night-ordering habit that pays off after the fee returns. | Over Weeks 9–16, lift fell sharply from +{float(early['lift_pct']):.2f}% (Weeks 9–10) to +{float(late['lift_pct']):.2f}% (Weeks 13–16, {_fmt_p_eq(float(decay['p_value']))}), while night conversion showed no clear change ({100.0*float(m_conv['diff']):+.2f} pp, 95% CI: {100.0*float(m_conv['ci_low']):+.2f} to {100.0*float(m_conv['ci_high']):+.2f} pp, {_fmt_p_eq(float(m_conv['p_value']))}). | Only 8 post-launch weeks exist and the fee was never reinstated for the free arm, so we cannot observe post-waiver retention or multi-quarter LTV. |
| **3. Store-cost allocation across arms** | Total night store cost is fixed (Rs 2,300/store-night across both arms combined), so the after-store-cost gap between arms is partly re-allocation: the free arm absorbs more of the fixed store cost simply because it has more orders. | **Before-store contribution ({_fmt_rs(float(m_pre_u['diff']), signed=True)}/user) is the money actually lost by the waiver**; we show after-store contribution ({_fmt_rs(float(m_post_u['diff']), signed=True)}/user) alongside it with this re-allocation caveat. | Whether the incremental night volume (~{float(we_all['incremental_night_orders']):,.0f} orders) would change store-level staffing or fixed-cost commitments over a longer rollout. |
| **4. Excluded cancellation & refund costs** | Primary contribution ignores refunds and assigns Rs 0 cost to cancelled orders. | Night refund rate is similar across arms (`{float(ops.loc['free_delivery', 'refund_rate_gmv_pct']):.2f}%` vs `{float(ops.loc['control', 'refund_rate_gmv_pct']):.2f}%` of GMV) and night cancellation rates differ slightly (`{float(canc.loc['free_delivery', 'cancellation_rate_pct']):.2f}%` vs `{float(canc.loc['control', 'cancellation_rate_pct']):.2f}%`, {_fmt_p_eq(float(th['cancellation_p_value']))}), so including refunds or cancellation costs would make the waiver look **worse**, not better. | Unrecorded operational costs per cancelled order (wasted picking time, idle rider dispatch) are not in `cost_sheet.json`. |
| **5. Single price point & existing-user cohort** | Only Rs 0 vs Rs 25 was tested on existing users (all 42,000 signed up on or before Week 1). | We have causal estimates with the intervals shown for Rs 0 vs Rs 25 among existing users and zero evidence of a profitable subgroup across cities or prior-frequency tiers. | Demand elasticity at intermediate fees (Rs 10–15), minimum-order-value thresholds (e.g., free delivery above Rs 600), targeted first-order coupons, or new-customer acquisition effects. |
| **6. Multiplicity in exploratory cuts** | Weekly, city, and pre-launch frequency splits involve multiple hypothesis tests. | All subgroup cuts are explicitly labelled exploratory and show the same negative before-store contribution direction everywhere. | Individual subgroup p-values (such as Hyderabad's {_fmt_p_eq(float(hyd_city['p_value']))} or Week 16's {float(wk16['lift_pct']):+.2f}%) should not be over-interpreted as standalone findings without pre-registered follow-up tests. |"""
        ),
    ]

    nb = new_notebook(
        cells=cells,
        metadata={
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.13",
            },
        },
    )

    client = NotebookClient(
        nb,
        timeout=180,
        kernel_name="python3",
        resources={"metadata": {"path": str(output_path.parent)}},
    )
    client.execute()

    # Strip stderr stream outputs (e.g. Matplotlib first-run font-cache message on a fresh clone)
    for cell in nb.cells:
        if cell.cell_type == "code":
            cell.outputs = [
                out
                for out in cell.outputs
                if not (out.get("output_type") == "stream" and out.get("name") == "stderr")
            ]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        nbformat.write(nb, f)

    return output_path
