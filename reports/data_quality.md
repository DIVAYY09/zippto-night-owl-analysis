# Data Quality Report (M1)

Generated automatically by `scripts/run_pipeline.py` from raw CSVs in `data/`. Cleaning follows the exact 6-step order specified in `AGENTS.md`.

## Cleaning Summary & Impact if Ignored

| Step | Issue | Fix | Rows Affected | Before | After | Impact if Ignored (Computed) |
|---|---|---|---|---:|---:|---|
| 1 | Mixed UTC (`Z`) and IST timestamps | Parse strict formats; add `+5h30m` to `Z` rows; fail on unknown format | 102,224 UTC rows (238,025 already IST) | 340,249 | 340,249 | 15,484 delivered orders misclassified between Night and Day; 171 cross the 2026-09-28 launch boundary; 32,773 get the wrong hourly rider cost |
| 2 | Inconsistent city spellings, casing, and trailing spaces | Trim, lowercase, map aliases to 4 canonical cities; fail on unknown value | 102,359 rows modified (13 raw variants -> 4 cities) | 340,249 | 340,249 | City-level rollups fragment into 13 buckets instead of 4; 102,359 rows drop out of canonical city filters |
| 3 | Duplicate `(order_id, status)` rows (copies differ in raw city/time/`source_system`) | Assert agreement on normalized time, city, and all business columns; keep 1 row per `(order_id, status)` (prefer `app`) | 3,702 duplicate rows removed (DELIVERED: 3,477, REFUNDED: 123, CANCELLED: 102 (3,685 non-test + 17 `is_test=True`)) | 340,249 | 336,547 | A naive full-row `DISTINCT *` on raw data misses 2,569 duplicate rows; keeping duplicates inflates non-test DELIVERED count by 3,461 orders and gross GMV by Rs 1,967,844.26 |
| 4 | QA test orders (`is_test = True`, customer `C_TEST_QA`) | Remove all `is_test = True` rows | 900 rows removed (870 DELIVERED, 30 CANCELLED) | 336,547 | 335,647 | Pollutes metrics with 870 fake DELIVERED orders and Rs 870.00 GMV from non-existent customer `C_TEST_QA` |
| 5 | Refunds stored as separate negative-GMV `-R` rows logged +6h after original order | Assert 1-to-1 match to original order; attribute each refund to original order's IST time, city, and group | 10,005 refund rows linked (Rs 3,374,553.45 total refunded GMV) | 335,647 | 325,642 non-refund orders | 4,303 refunds fall in the wrong Night/Day bucket; 33 cross the launch boundary; 36 spill onto 2026-11-23 (inventing 16 fake empty store-nights = Rs 36,800 phantom store cost); leaving negative rows in orders inflates order count by 10,005 |
| 6 | Cancelled orders mixed with delivered orders | Keep `DELIVERED` in `orders_fact`; isolate `CANCELLED` in `cancelled_orders` | 8,661 cancelled orders separated | 325,642 | 316,981 (`orders_fact`) | Inflates delivered order count by 8,661 and gross GMV by Rs 4,844,611.57; adds 8,661 null `delivered_minutes` rows to SLA metrics |

## Row-Count Reconciliation

| Stage | Row Count |
|---|---:|
| Raw `orders.csv` | 340,249 |
| Less: duplicate rows removed (Step 3, Q10) | -3,702 |
| After deduplication | 336,547 |
| Less: `is_test = True` rows removed (Step 4) | -900 |
| After removing test orders | 335,647 |
| Less: `REFUNDED` rows linked onto original orders (Step 5) | -10,005 |
| Less: `CANCELLED` rows reported separately (Step 6) | -8,661 |
| **Final `orders_fact` (`DELIVERED` orders, Q1)** | **316,981** |

## Duplicate Breakdown (Step 3 / Q10)

| Status | `is_test` | Duplicate Rows Removed | GMV of Removed Duplicates (Rs) |
|---|---|---:|---:|
| CANCELLED | False | 101 | 59,259.37 |
| CANCELLED | True | 1 | 1.00 |
| DELIVERED | False | 3,461 | 1,967,844.26 |
| DELIVERED | True | 16 | 16.00 |
| REFUNDED | False | 123 | -40,235.69 |
| **Total (Q10)** | **All** | **3,702** | — |

## Cancelled Orders Summary (Reported Separately)

| Period | Daypart | Cancelled Orders | Cancelled Gross GMV (Rs) |
|---|---|---:|---:|
| Pre-launch | Day | 3,724 | 2,157,564.10 |
| Post-launch | Day | 3,684 | 2,091,132.33 |
| Post-launch | Night | 1,253 | 595,915.14 |
| **Total** | **All** | **8,661** | **4,844,611.57** |

## Additional Integrity Checks

- **Night store-night calendar:** 896 post-launch store-nights (`2026-09-28` to `2026-11-22`, 16 night-enabled stores × 56 nights). Empty store-nights: **0**. Total night store cost from calendar (`Rs 2,060,800.00`) reconciles with `SUM(orders_fact.night_store_cost)` (`Rs 2,060,800.00`).
- **Cross-table city consistency:** 0 mismatches across `orders_fact`, `stores`, `customers`, and `riders`.
- **Closed operating window (`04:00–05:59` IST):** 0 delivered orders.
