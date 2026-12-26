"""Build and execute notebooks/robustness.ipynb with static matplotlib outputs."""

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


def build_and_execute_robustness_notebook(
    ue: dict[str, Any],
    output_path: Path,
) -> Path:
    """Construct notebooks/robustness.ipynb, execute all cells, and save with static PNGs."""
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

    # Pull computed summary metrics from `ue` so intro & summary markdown have zero hardcoded numbers.
    nvd_night = ue["waterfalls"]["night_vs_day"].set_index("period").loc["Night"]
    cp = ue["cost_params"]
    fee_mix = ue["night_fee_mix"]
    be_all = ue["robustness"]["breakeven"].set_index("scope").loc["All Cities"]
    ref_all = ue["robustness"]["refund_sensitivity"].set_index("scope").loc["All Cities"]
    city_be = ue["city_breakeven"].set_index("city")
    uf = ue["universal_fee"].set_index("city")
    canc = ue["cancellations"]
    canc_night = float(
        canc.loc[
            (canc["scope"] == "All Cities") & (canc["period"] == "Night"),
            "cancellation_rate_pct",
        ].iloc[0]
    )
    canc_day = float(
        canc.loc[
            (canc["scope"] == "All Cities") & (canc["period"] == "Day"),
            "cancellation_rate_pct",
        ].iloc[0]
    )

    gur_act_opsn = float(city_be.loc["Gurugram", "orders_per_store_night"])
    gur_act_be = float(city_be.loc["Gurugram", "breakeven_orders_per_store_night"])
    hyd_act_opsn = float(city_be.loc["Hyderabad", "orders_per_store_night"])
    hyd_act_be = float(city_be.loc["Hyderabad", "breakeven_orders_per_store_night"])
    gur_25_opsn = float(uf.loc["Gurugram", "est_orders_per_store_night"])
    gur_25_be = float(uf.loc["Gurugram", "breakeven_orders_per_store_night_at_25"])
    hyd_25_opsn = float(uf.loc["Hyderabad", "est_orders_per_store_night"])
    hyd_25_be = float(uf.loc["Hyderabad", "breakeven_orders_per_store_night_at_25"])

    cells = [
        new_markdown_cell(
            f"""# Zippto Night Owl — Unit Economics Robustness & Break-Even Analysis

This notebook stress-tests the Phase 2 unit-economics conclusion (`reports/unit_economics.md`):
- **Baseline:** Night orders lose **Rs {abs(float(nvd_night['contribution_per_order'])):,.2f}/order** (**-Rs {abs(float(nvd_night['contribution_total'])):,.2f}** total) when the Rs {cp['night_store_cost_per_store_per_night_inr']:,.0f}/store-night cost is treated as avoidable.
- **What we test here:**
  1. Single-parameter sensitivity sweeps and exact break-even values for **night store cost**, **gross margin on goods**, and **rider cost**.
  2. All **three refund treatments** (0% primary, 22% of refunded GMV, 100% of refunded GMV).
  3. The **unavoidable / fixed store cost** case (contribution before store cost).
  4. An **illustrative equal-hour store-cost split** across IST hours 00:00–03:59 (not confirmed by `cost_sheet.json`).
  5. A **labelled counterfactual estimate** if the Rs 25 night delivery fee applied to all {int(uf.loc['All Cities', 'all_assigned_users']):,} assigned users, plus store-level break-even gaps.

All figures are computed directly from `orders_fact` and `store_nights` via `src/pipeline.py` and `src/metrics.py`."""
        ),
        new_code_cell(
            """import os
from pathlib import Path
import sys

# Ensure repo root is on sys.path whether run from repo root or notebooks/
REPO_ROOT = Path.cwd().resolve()
if not (REPO_ROOT / "src").exists():
    REPO_ROOT = REPO_ROOT.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Use a repo-local git-ignored cache dir before importing matplotlib to avoid font-cache warnings.
mpl_cache_dir = REPO_ROOT / ".cache" / "matplotlib"
mpl_cache_dir.mkdir(parents=True, exist_ok=True)
os.environ["MPLCONFIGDIR"] = str(mpl_cache_dir)

import duckdb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.pipeline import load_raw_tables, run_cleaning
from src.metrics import compute_all_unit_economics

plt.rcParams.update({
    "figure.dpi": 120,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "font.size": 10,
})

con = duckdb.connect(":memory:")
load_raw_tables(con, REPO_ROOT / "data")
run_cleaning(con)
ue = compute_all_unit_economics(con)
con.close()

cp = ue["cost_params"]
rb = ue["robustness"]
fee_mix = ue["night_fee_mix"]
print("Loaded cleaned orders_fact and store_nights.")
print(
    f"Cost params: gross_margin={cp['gross_margin_on_goods']:.0%}, "
    f"packaging=Rs {cp['packaging_cost_per_order']:.0f}, "
    f"night_store_cost=Rs {cp['night_store_cost_per_store_per_night_inr']:,.0f}/store-night"
)
print(
    f"Actual night order fee mix: {fee_mix['free_order_share_pct']:.2f}% free (Rs 0), "
    f"{fee_mix['paid_order_share_pct']:.2f}% paid (Rs 25), "
    f"avg fee = Rs {fee_mix['avg_delivery_fee']:.2f}"
)"""
        ),
        new_markdown_cell(
            """## 1. One-Way Sensitivity & Exact Break-Even Levers

Each lever below is varied independently while holding all other costs, volumes, and fees fixed (primary 0%-refund basis). The table reports the exact value of each parameter that sets night contribution to **Rs 0.00**."""
        ),
        new_code_cell(
            """be = rb["breakeven"].copy()
display_be = be[[
    "scope",
    "orders",
    "base_contribution_per_order",
    "breakeven_store_cost_per_night",
    "store_cost_pct_change",
    "breakeven_gross_margin_pct",
    "gross_margin_pp_change",
    "breakeven_rider_cost_per_order",
    "rider_cost_pct_change",
]].round(2)
display_be"""
        ),
        new_code_cell(
            """fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), sharey=True)
scopes = ["All Cities", "Bengaluru", "Mumbai", "Gurugram", "Hyderabad"]
styles = {
    "All Cities": {"color": "#111827", "lw": 2.6, "ls": "-"},
    "Bengaluru": {"color": "#2563eb", "lw": 1.8, "ls": "--"},
    "Mumbai": {"color": "#059669", "lw": 1.8, "ls": "--"},
    "Gurugram": {"color": "#d97706", "lw": 1.8, "ls": "-."},
    "Hyderabad": {"color": "#dc2626", "lw": 1.8, "ls": ":"},
}

# Panel A: Store cost per store-night
sc_df = rb["store_cost_sweep"]
for s in scopes:
    sub = sc_df[sc_df["scope"] == s]
    axes[0].plot(sub["store_cost_per_night"], sub["contribution_per_order"], label=s, **styles[s])
axes[0].axhline(0, color="black", lw=1.0, alpha=0.7)
axes[0].axvline(cp["night_store_cost_per_store_per_night_inr"], color="#6b7280", lw=1.2, ls=":")
axes[0].set_title("A. Night Store Cost / Store-Night")
axes[0].set_xlabel("Store Cost per Store-Night (Rs)")
axes[0].set_ylabel("Night Contribution per Order (Rs)")

# Panel B: Gross margin on goods
gm_df = rb["gross_margin_sweep"]
for s in scopes:
    sub = gm_df[gm_df["scope"] == s]
    axes[1].plot(sub["gross_margin_pct"], sub["contribution_per_order"], label=s, **styles[s])
axes[1].axhline(0, color="black", lw=1.0, alpha=0.7)
axes[1].axvline(100 * cp["gross_margin_on_goods"], color="#6b7280", lw=1.2, ls=":")
axes[1].set_title("B. Gross Margin on Goods (%)")
axes[1].set_xlabel("Gross Margin (%)")

# Panel C: Rider cost % change
rc_df = rb["rider_cost_sweep"]
for s in scopes:
    sub = rc_df[rc_df["scope"] == s]
    axes[2].plot(sub["rider_cost_change_pct"], sub["contribution_per_order"], label=s, **styles[s])
axes[2].axhline(0, color="black", lw=1.0, alpha=0.7)
axes[2].axvline(0, color="#6b7280", lw=1.2, ls=":")
axes[2].set_title("C. Night Rider Cost Change (%)")
axes[2].set_xlabel("Rider Cost Change vs Baseline (%)")

handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.02), ncol=5, frameon=True, fontsize=9)
fig.suptitle("Night Contribution per Order: One-Way Parameter Sensitivities (Primary 0%-Refund Basis)", fontsize=12, fontweight="bold")
plt.tight_layout(rect=[0, 0.06, 1, 0.95])
plt.show()"""
        ),
        new_markdown_cell(
            """## 2. Refund Treatments & Unavoidable (Fixed) Store Cost Case

- **Primary formula:** 0% refund deduction.
- **Sensitivity 1:** Deduct 22% of refunded GMV (lost gross margin on refunded goods).
- **Sensitivity 2:** Deduct 100% of refunded GMV (full write-off of refunded goods).
- **Fixed / unavoidable store cost:** If the Rs 2,300/store-night cost is a sunk commitment that cannot be saved by closing night operations, the decision-relevant figure is **contribution before store cost**."""
        ),
        new_code_cell(
            """ref = rb["refund_sensitivity"].copy()
display_ref = ref[[
    "scope",
    "orders",
    "refund_per_order",
    "after_store_0pct_per_order",
    "after_store_22pct_per_order",
    "after_store_100pct_per_order",
    "before_store_0pct_per_order",
    "before_store_22pct_per_order",
    "before_store_100pct_per_order",
]].round(2)
display_ref"""
        ),
        new_code_cell(
            """fig, ax = plt.subplots(figsize=(12, 5.6))
plot_scopes = ref["scope"].tolist()
x = np.arange(len(plot_scopes))
width = 0.13

series = [
    ("After Store (0% Ref)", "after_store_0pct_per_order", "#dc2626"),
    ("After Store (22% Ref)", "after_store_22pct_per_order", "#ef4444"),
    ("After Store (100% Ref)", "after_store_100pct_per_order", "#991b1b"),
    ("Fixed Store / Before (0% Ref)", "before_store_0pct_per_order", "#059669"),
    ("Fixed Store / Before (22% Ref)", "before_store_22pct_per_order", "#10b981"),
    ("Fixed Store / Before (100% Ref)", "before_store_100pct_per_order", "#047857"),
]

for i, (label, col, color) in enumerate(series):
    offset = (i - 2.5) * width
    ax.bar(x + offset, ref[col], width=width, label=label, color=color)

ax.axhline(0, color="black", lw=1.1)
ax.set_xticks(x)
ax.set_xticklabels(plot_scopes)
ax.set_ylabel("Night Contribution per Order (Rs)")
ax.set_title("Night Contribution per Order: Avoidable vs Unavoidable Store Cost Across Refund Treatments", fontweight="bold")
# Place legend below the plot so it never overlaps any bar.
ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.10), fontsize=9, frameon=True)
plt.tight_layout()
plt.show()"""
        ),
        new_markdown_cell(
            """## 3. Illustrative Only: Equal-Hour Store-Cost Split (IST Hours 0–3)

> **Caution:** `cost_sheet.json` charges a flat Rs 2,300 per store-night and **does not confirm** that night store cost scales linearly with open hours. The chart below is purely illustrative: if store cost *did* scale equally across the 4 night hours (Rs 575 per store-hour = Rs 515,200 per hour across 896 store-nights), only **00:00–01:00** would cover its 1/4 share."""
        ),
        new_code_cell(
            """nbh = ue["night_by_hour"].copy()
nbh[[
    "ist_hour",
    "orders",
    "orders_per_store_night",
    "contrib_before_store_total",
    "equal_hour_store_cost_total",
    "equal_hour_contrib_after_store_total",
    "covers_equal_hour_share",
]].round(2)"""
        ),
        new_code_cell(
            """fig, ax = plt.subplots(figsize=(9, 4.6))
hour_labels = [f"{int(h):02d}:00-{int(h)+1:02d}:00" for h in nbh["ist_hour"]]
colors = ["#059669" if ok else "#dc2626" for ok in nbh["covers_equal_hour_share"]]
bars = ax.bar(hour_labels, nbh["contrib_before_store_total"] / 1e5, color=colors, width=0.55)
threshold_lakh = nbh["equal_hour_store_cost_total"].iloc[0] / 1e5
ax.axhline(threshold_lakh, color="#111827", ls="--", lw=1.6, label=f"Illustrative 1/4 Store Cost (Rs {threshold_lakh:.2f}L)")

for bar, val in zip(bars, nbh["contrib_before_store_total"] / 1e5):
    ax.text(bar.get_x() + bar.get_width() / 2, val + 0.15, f"Rs {val:.2f}L", ha="center", va="bottom", fontsize=9)

ax.set_ylabel("Total Contribution Before Store Cost (Rs Lakhs)")
ax.set_title("Illustrative Only (Not Confirmed by Cost Sheet): Hourly Contribution vs Equal 1/4 Store-Cost Share", fontweight="bold")
ax.set_ylim(0, max(nbh["contrib_before_store_total"].max() / 1e5, threshold_lakh) * 1.20)
ax.legend(loc="upper right", frameon=True)
plt.tight_layout()
plt.show()"""
        ),
        new_markdown_cell(
            f"""## 4. Store-Level Break-Even & Counterfactual Rs 25 Universal Fee Estimate

Left: All 16 night-enabled stores comparing actual orders/store-night against break-even orders/store-night at the fees actually charged ({fee_mix['free_order_share_pct']:.2f}% free / {fee_mix['paid_order_share_pct']:.2f}% at Rs 25, avg Rs {fee_mix['avg_delivery_fee']:.2f}).
Right: **Labelled counterfactual estimate** if all {int(uf.loc['All Cities', 'all_assigned_users']):,} assigned users faced the Rs 25 control-group night fee (using control-group demand/user and control-group pre-store margin/order by city, against unchanged store-night costs)."""
        ),
        new_code_cell(
            """uf = ue["universal_fee"].copy()
uf[[
    "city",
    "all_assigned_users",
    "control_orders_per_user",
    "control_avg_delivery_fee",
    "est_night_orders",
    "est_orders_per_store_night",
    "breakeven_orders_per_store_night_at_25",
    "actual_contribution_per_order",
    "est_contribution_per_order",
    "est_contribution_total",
]].round(2)"""
        ),
        new_code_cell(
            """fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.8))

# Left: Store-level actual vs break-even orders per store-night
st = ue["store_night"].sort_values("orders_per_store_night", ascending=True)
y = np.arange(len(st))
axes[0].barh(y, st["orders_per_store_night"], color="#2563eb", alpha=0.85, label="Actual Orders / Store-Night")
axes[0].scatter(st["breakeven_orders_per_store_night"], y, color="#dc2626", zorder=5, s=48, label="Break-Even Orders / Store-Night")
axes[0].set_yticks(y)
axes[0].set_yticklabels([f"{r['store_id']} ({r['city'][:3]})" for _, r in st.iterrows()], fontsize=8.5)
axes[0].set_xlabel("Orders per Store-Night")
axes[0].set_title("Store-Level Actual vs Break-Even Volume (Actual Fees)")
# Place legend below the plot so it never obscures SHYD02 or any other marker.
axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=8.5, frameon=True)

# Right: Actual vs Universal Rs 25 Fee Estimate by City
actual_fee_label = (
    f"Actual ({fee_mix['free_order_share_pct']:.1f}% Free / "
    f"{fee_mix['paid_order_share_pct']:.1f}% at Rs 25)"
)
x_c = np.arange(len(uf))
w = 0.36
axes[1].bar(x_c - w/2, uf["actual_contribution_per_order"], width=w, color="#94a3b8", label=actual_fee_label)
axes[1].bar(x_c + w/2, uf["est_contribution_per_order"], width=w, color="#2563eb", label="Estimated (100% at Rs 25 Fee)")
axes[1].axhline(0, color="black", lw=1.1)
axes[1].set_xticks(x_c)
axes[1].set_xticklabels(uf["city"])
axes[1].set_ylabel("Night Contribution per Order (Rs)")
axes[1].set_title("Counterfactual Estimate: Universal Rs 25 Night Fee")
axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=8.5, frameon=True)

plt.tight_layout()
plt.show()"""
        ),
        new_markdown_cell(
            f"""## 5. Summary of Robustness Findings

1. **Avoidable vs fixed store cost is the single decisive assumption.** If Rs {cp['night_store_cost_per_store_per_night_inr']:,.0f}/store-night is avoidable, night orders lose Rs {abs(float(nvd_night['contribution_per_order'])):,.2f}/order (-Rs {abs(float(nvd_night['contribution_total'])):,.2f}) and require a {abs(float(be_all['store_cost_pct_change'])):.1f}% store-cost cut (to Rs {float(be_all['breakeven_store_cost_per_night']):,.2f}), a +{float(be_all['gross_margin_pp_change']):.2f} pp gross-margin jump (to {float(be_all['breakeven_gross_margin_pct']):.2f}%), or a {abs(float(be_all['rider_cost_pct_change'])):.1f}% rider-cost cut (to Rs {float(be_all['breakeven_rider_cost_per_order']):,.2f}/order) just to break even overall. If store cost is unavoidable/fixed, night orders earn +Rs {float(ref_all['before_store_0pct_per_order']):,.2f}/order (+Rs {float(ref_all['before_store_0pct_total']):,.2f}) and stay positive even under a 100% refund write-off (+Rs {float(ref_all['before_store_100pct_per_order']):,.2f}/order).
2. **Refunds deepen losses under avoidable store cost** (-Rs {abs(float(ref_all['after_store_0pct_per_order'])):,.2f} at 0% -> -Rs {abs(float(ref_all['after_store_22pct_per_order'])):,.2f} at 22% -> -Rs {abs(float(ref_all['after_store_100pct_per_order'])):,.2f} at 100%) without changing the direction of the conclusion.
3. **Geography splits cleanly into two tiers.** Bengaluru (-Rs {abs(float(uf.loc['Bengaluru', 'actual_contribution_per_order'])):,.2f}/order actual) is estimated to turn profitable (+Rs {float(uf.loc['Bengaluru', 'est_contribution_per_order']):,.2f}/order, +Rs {float(uf.loc['Bengaluru', 'est_contribution_total']):,.2f}) under a universal Rs 25 fee, and Mumbai (-Rs {abs(float(uf.loc['Mumbai', 'actual_contribution_per_order'])):,.2f} actual) approaches break-even (-Rs {abs(float(uf.loc['Mumbai', 'est_contribution_per_order'])):,.2f}/order). By contrast, Gurugram and Hyderabad are far below break-even under **both** fee regimes: at actual mixed fees ({fee_mix['free_order_share_pct']:.2f}% free / {fee_mix['paid_order_share_pct']:.2f}% paid), they run at less than half of break-even ({gur_act_opsn:.2f} vs {gur_act_be:.2f} orders/store-night in Gurugram, {100.0 * gur_act_opsn / gur_act_be:.1f}%; {hyd_act_opsn:.2f} vs {hyd_act_be:.2f} in Hyderabad, {100.0 * hyd_act_opsn / hyd_act_be:.1f}%); under a universal Rs 25 fee, estimated volumes ({gur_25_opsn:.2f} vs {gur_25_be:.2f} break-even in Gurugram, {100.0 * gur_25_opsn / gur_25_be:.1f}%; {hyd_25_opsn:.2f} vs {hyd_25_be:.2f} in Hyderabad, {100.0 * hyd_25_opsn / hyd_25_be:.1f}%) still sit roughly 41%–44% below break-even and lose Rs {abs(float(uf.loc['Gurugram', 'est_contribution_per_order'])):,.2f}/order and Rs {abs(float(uf.loc['Hyderabad', 'est_contribution_per_order'])):,.2f}/order respectively.
4. **Cancellations are a downward risk:** post-launch night cancellation rate ({canc_night:.2f}%) exceeds day ({canc_day:.2f}%) and is assumed to carry Rs 0 cost in the primary formula."""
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
