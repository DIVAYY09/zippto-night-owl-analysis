# Assumptions and Design Decisions

Every assumption below was verified against `AGENTS.md`, `data/questions.md`, and raw data inspection before implementation.

## Phase 1: Cleaning, `orders_fact`, and the 12 Questions

1. **Duplicate count (Q10) and step ordering (`is_test` overlap)**
   - Cleaning runs strictly in the `AGENTS.md` order: (1) Time -> (2) City -> (3) Duplicates -> (4) `is_test` -> (5) Refunds -> (6) Delivered vs Cancelled.
   - Q10 counts all duplicate rows removed at Step 3 across all statuses (**3,702** rows), including the 17 duplicate rows belonging to `is_test = True` orders. `reports/data_quality.md` reports the full breakdown by status and `is_test` flag.

2. **Duplicate agreement check on `source_system`**
   - Before deduplicating on `(order_id, status)`, we assert that copies agree on normalized `created_at_ist`, normalized `city`, and all business columns (`customer_id`, `store_id`, `rider_id`, `gmv`, `discount`, `delivery_fee`, `promo_code`, `promised_minutes`, `delivered_minutes`, `is_test`).
   - `source_system` (`app` vs `legacy_pos`) is treated as ingestion metadata rather than a business column (copies differ on `source_system` when the same order arrived from both systems in IST and UTC).
   - Ties are broken deterministically by preferring `source_system = 'app'` over `'legacy_pos'`.

3. **Q11 UTC timestamp count**
   - Counted on raw `orders.csv` before any deduplication or filtering (`created_at` ending in `Z`).

4. **Last date in the data for night store-night calendar**
   - Raw `REFUNDED` rows are timestamped +6 hours after their original order, causing late-evening `2026-11-22` refunds to carry raw timestamps on `2026-11-23`.
   - After Step 5 reassigns each refund to its original order's timestamp, all cleaned orders and refunds end on **`2026-11-22`** (16 full weeks; 8 post-launch weeks = 56 nights).
   - The store-night calendar spans `2026-09-28` through `max(order_date)` of cleaned `DELIVERED` orders (`2026-11-22`).

5. **Empty store-nights vs single `orders_fact` table**
   - Total night store cost in SQL (`sql/clean.sql` and `sql/questions.sql`) is computed from the full `store_nights` calendar scaffold (`night_enabled = true` stores cross-joined with every post-launch night), so empty store-nights always incur Rs 2,300 even if none exist in the current dataset.
   - In the supplied dataset, all 896 post-launch store-nights have 10–66 delivered orders (0 empty store-nights), so `SUM(night_store_cost)` allocated per order on `orders_fact` reconciles 100% with the scaffold total.

6. **Gross GMV basis for Q2, Q4, and Q9, and refund period attribution**
   - `Net GMV = SUM(gmv) - SUM(ABS(refund_gmv))` and `Refund Rate = 100 * SUM(ABS(refund_gmv)) / SUM(gmv)` use gross `gmv` (before discount), matching `AGENTS.md`.
   - Refunds inherit their original order's IST timestamp, city, night/day flag, and experiment group. Therefore, "since launch" filters refunds by the original order's timestamp (`>= 2026-09-28 00:00:00 IST`).

7. **Primary contribution margin (Q6, Q7) and cancelled orders**
   - Primary contribution follows the supplied formula (`0.22 * (gmv - discount) + delivery_fee - rider_cost - 7 - night_store_cost`), ignoring refunds (with 22% and 100% refund sensitivity columns pre-computed on `orders_fact` for Phase 2).
   - Night store cost applies only to night orders (`00:00 <= IST < 04:00` since launch).
   - Cancelled orders are excluded from metrics and carry Rs 0 cost in the primary formula; counts are reported separately in `reports/data_quality.md`.
   - For Q7 ("most negative contribution margin per night order"), there are 0 pre-launch night orders, so "all weeks" and "since launch" are identical.

8. **Hour bands**
   - Half-open IST hour intervals per `AGENTS.md`: `Night 00-04` (`[0,4)`), `Morning 04-12` (`[4,12)`), `Afternoon 12-17` (`[12,17)`), `Evening 17-21` (`[17,21)`), `Late 21-24` (`[21,24)`).
   - Hours `04:00–05:59` IST have 0 orders (stores are closed).

9. **Dependencies and `reports/answers.md` formatting**
   - Only the 7 approved top-level packages (`duckdb`, `pandas`, `scipy`, `statsmodels`, `streamlit`, `plotly`, `pytest`) are installed and pinned in `requirements.txt`. Parquet export/import uses DuckDB natively so no unapproved direct dependency is added.
   - `reports/answers.md` renders a 3-column Markdown table (`Question | Answer | Exact SQL used`) with counts as integers, currency and percentages to 2 decimal places, and Q12 per-user orders to 4 decimal places. Queries are read and executed directly from `sql/questions.sql`.
## Additional analyst decisions (fixed before Phases 2-3)

**Costs and margin**
- Night store cost is treated as avoidable: the cost sheet charges it per night-enabled store per night. If it is a fixed commitment, the relevant figure is contribution before store cost; the robustness notebook shows both.
- Rider cost is looked up by the IST hour of the order. Packaging (Rs 7) applies to every order.
- The primary margin excludes refunds, following the supplied formula. Two sensitivities are reported: refunded GMV x 22% (lost gross margin) and refunded GMV x 100% (full value).
- Cancelled orders carry no cost. This may flatter night margin, since the night cancellation rate is higher than the day rate.

**Experiment**
- Analysis is intention-to-treat: all 42,000 assigned users stay in their group, including users with no orders.
- The window is since launch (28 September 2026 onward).
- The fees compared are Rs 0 (free_delivery) against Rs 25 (control) on night orders. Day orders carry Rs 15 in both groups.
- Primary metric: night orders per assigned user. Secondary: conversion (1+ night order), night AOV, contribution per assigned user. Guardrail: day orders per assigned user.
- Intervals are 95% and tests are two-sided. Per-user means use Welch's t-test; AOV, a ratio, uses a user-level bootstrap.
- Results by week, city and prior order frequency are exploratory and labelled as such.
- Randomisation checks: sample ratio against 50/50, and balance on city, signup date, pre-launch orders and GMV.

**Definitions and scope**
- Week 1 starts Monday 3 August 2026; launch is week 9, as in questions.md.
- Night repeat rate (Q8) counts night orders only; the alternative reading (any orders) is not used.
- There are no orders at 04:00-05:59 IST in this data, so the Morning band effectively starts at 06:00.
- The forecast horizon is the four weeks after the last data date (22 November 2026).
- Only 8 post-launch weeks exist, so long-run habit formation cannot be assessed.

## Phase 5: Bonus Analyses (`src/bonus.py`, `src/forecast.py`, `src/ask.py`)

1. **Night users' daytime ordering (Bonus Item 1)**
   - **Headline observational estimate:** Night users are defined by `>= 1` delivered night order in **Weeks 9–10 only** (5,233 users) vs all other assigned users (36,767), comparing delivered day orders per user per week in **Weeks 11–16** (6 weeks) against **Weeks 1–8** (8 weeks) using Welch's two-sample difference-in-differences (95% CI). Separating the classification window (Weeks 9–10) from the outcome window (Weeks 11–16) avoids mechanical overlap, though the comparison remains observational due to self-selection.
   - **Sensitivity check:** Classifying night users by `>= 1` night order anywhere in Weeks 9–16 (8,968 vs 33,032) and comparing Weeks 9–16 vs Weeks 1–8 selects directly on post-launch activity and is reported only as a sensitivity.
   - **Causal evidence:** Reuses the Phase 3 ITT day-order guardrail (free delivery vs control across all 42,000 assigned users). No IV-style ratio is computed.

2. **28-day night demand forecast (Bonus Item 2)**
   - Daily delivered night orders per city across all 56 post-launch days (`2026-09-28` through `2026-11-22`).
   - 14-day holdout (`2026-11-09` to `2026-11-22`) trained on 42 days (`2026-09-28` to `2026-11-08`), comparing a 7-day seasonal-naive baseline against `statsmodels` `ETSModel(error="add", trend="add", damped_trend=True, seasonal="add", seasonal_periods=7)`.
   - One model is selected across all four cities by lower pooled holdout MAE (ties go to the simpler seasonal-naive baseline) and refitted on all 56 days to forecast **23 November – 20 December 2026** (28 days).
   - 95% prediction intervals are computed per city per day only (`lo95` to `hi95`). Weekly and 28-day totals are reported as point sums because summing daily interval bounds does not produce valid aggregate intervals.
   - Forecasts and backtest metrics are precomputed by `scripts/run_pipeline.py` into `app/data/forecast.parquet` and `app/data/forecast_backtest.parquet`.

3. **"Ask the data" natural-language SQL (Bonus Item 3)**
   - Uses the official `groq` Python SDK (`groq==1.7.0` pinned in `requirements.txt`), reading `GROQ_API_KEY` and `GROQ_MODEL` (`openai/gpt-oss-120b`, verified current on Groq docs) from `st.secrets`. `.streamlit/secrets.toml` is git-ignored and never read, printed, or logged by code or tests.
   - Sends only table schemas (`orders`, `assigned_users`), `AGENTS.md` definitions, SQL rules, and the user's question (max 300 characters) to Groq — never data rows, query results, or secrets.
   - Copies `orders_fact.parquet` and `experiment_assigned_counts.parquet` into memory in DuckDB, disables extension auto-install/auto-load, sets `memory_limit='512MB'` and `threads=2` before setting `enable_external_access=false` and `lock_configuration=true`.
   - Enforces a single `SELECT` statement via `duckdb.extract_statements`, a 200-row output cap, a 10-second interrupt timer, and a 20-call per-session API limit. Six offline presets run fixed SQL through the same locked gate without requiring an API key.

## Pre-Phase 6: Decision Checks (`src/decision_checks.py`, `reports/decision_checks.md`)

1. **Universal Rs 25 night fee counterfactual**
   - Within each city and window (Weeks 9–16 = 56 nights; Weeks 13–16 = 28 nights; and weekly Weeks 9–16 = 7 nights each), control-arm night orders per assigned user and control-arm pre-store margin per night order are scaled to all assigned users in that city, then unchanged city store-night cost (`store_nights`, Rs 2,300/store-night) is subtracted.
   - Store cost is treated as avoidable (columns for **Before Store Cost** show the unavoidable-cost counterpart). Assumes no interference (SUTVA), control basket/cost mix carries over under a universal Rs 25 fee, and cancelled orders carry Rs 0 cost.
   - Uncertainty: 95% percentile CIs from a user-level bootstrap (2,000 resamples of assigned control users with replacement within each city, fixed seed `20260928`). Joint totals (Bengaluru + Mumbai, All Cities) sum the same city-level draw arrays.

2. **2-store reduction (2 of 4 night stores per city)**
   - Halving night stores halves store cost while holding per-order margin constant. This is explicitly labelled **optimistic**: longer rider distances, higher rider payouts, and slower delivery times are not modelled, so the reported demand retention needed is a **minimum**.

3. **Exploratory waiver net effect by city**
   - Computed on night contribution before store cost (store cost is unchanged by the experiment) and scaled to the free-arm assigned users in each city (`(mean_free - mean_control) × N_free_city`), with 95% CIs from a stratified user-level bootstrap (2,000 reps, seed `20260928`). The four-city sum (`-Rs 263,484.51`) differs slightly from the unstratified overall Welch figure (`-Rs 263,247.90`) because each city's arm difference is weighted by its own free-arm share.

4. **Phase 6 updates to `reports/decision_checks.md` and `reports/report.pdf`**
   - Section 6 compares each city-week's estimated orders per store-night against **that week's own break-even** (`Rs 2,300 / weekly control pre-store margin per order`) so the volume gap and weekly contribution per order always agree in sign.
   - Section 4 reports both **4a (avoidable store cost)** and **4b (unavoidable/fixed Rs 2,060,800.00 store cost across all 16 stores)** using the same city-level control bootstrap draws.
   - `scripts/build_report_pdf.py` uses `reportlab==5.2.0` (pinned in `requirements.txt`) with bundled `DejaVuSans` / `DejaVuSansMono` Unicode TTF fonts from `matplotlib` and programmatically checks glyph coverage before building `reports/report.pdf`.
