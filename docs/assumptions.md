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