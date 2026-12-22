# AI Assistance Log

Tracks tasks where AI assisted, how outputs were checked, and any real errors found and fixed.

## Phase 1: Setup, Cleaning, `orders_fact`, M1, M3, Tests

- **Task:** Inspect raw CSV/JSON data, build the 6-step DuckDB cleaning pipeline (`sql/clean.sql`, `sql/questions.sql`, `src/pipeline.py`, `scripts/run_pipeline.py`), write `scripts/get_data.py` and `docs/assumptions.md`, generate `reports/data_quality.md`, `reports/answers.md`, and `app/data/orders_fact.parquet`, and write automated tests (`tests/test_cleaning.py`, `tests/test_crosscheck.py`).
- **How checked:**
  - Read-only profiling of all raw CSVs before writing any code (verified timestamp formats, city spellings, duplicate agreement, `is_test` isolation, refund +6h shift and 1-to-1 matching, foreign keys, and store-night calendar).
  - Ran `scripts/run_pipeline.py` to generate `app/data/orders_fact.parquet`, `reports/data_quality.md`, and `reports/answers.md`.
  - Ran `pytest -v` (reconciliation tests, synthetic edge-case tests including `2026-09-27T18:30:00Z` boundary and empty store-nights, and independent pure-pandas recomputation of all 12 answers against `reports/answers.md`).
- **Real errors found and fixed:**
  1. `_format_answer("Q12", df)` in `src/pipeline.py` crashed with `TypeError: float() argument must be a string or a real number, not 'NAType'` during `test_empty_store_night_counted_in_total_store_cost` because the minimal synthetic dataset had only `control` users (leaving `free_delivery` values as `pd.NA` in pandas 3.1). Also fixed lift formatting to use `{lift:+.2f}%` instead of a hardcoded `+` prefix. Fixed in `src/pipeline.py` and re-verified with `pytest -v`.
## Log: scoping, data audit and Phase 1

### Tools used
- Claude (Anthropic, chat): project planning, independent data audit and reference answers (separate pandas script), review of the agent's plan and outputs, stress-testing conclusions.
- Antigravity agent: built the cleaning pipeline, SQL, tests and reports from AGENTS.md.

### Where AI helped
| Task | Tool | How it was checked | Result |
|---|---|---|---|
| Audit of raw data before building | Claude | Counts compared with the pipeline output | Rows, duplicates (3,702), test orders (900), refunds (10,005) and cancelled orders (8,661) all matched |
| Reference answers to the 12 questions | Claude (pandas) | Compared with reports/answers.md from the SQL pipeline | All 12 matched |
| Cleaning pipeline, orders_fact, 12 queries, 9 tests | Antigravity agent | Plan approved before building; pytest (9 passed); Claude re-derived the "Impact if ignored" figures | All matched; two figures matched exactly once the app copy of each duplicate pair was kept |
| Project brief (AGENTS.md) | Claude | Re-read against every requirement in the problem statement | See error 3 |

### Where AI was wrong
1. **Estimate if the night fee returned.** Claude's first city-level estimate applied control-group margin per order to today's order volumes. It ignored the orders lost when the Rs 25 fee returns, so store cost per order came out too low. First result, per night order: Bengaluru +Rs 10.7, Mumbai +Rs 4.5, Gurugram -Rs 37.3, Hyderabad -Rs 38.5. Claude caught this in its own stress test, before reporting it, by re-estimating with control-group demand per user. Corrected: Bengaluru about +Rs 8, Mumbai about break-even, Gurugram about -Rs 48, Hyderabad about -Rs 44. Phase 2 recomputes this from orders_fact.
2. **Novelty effect overstated.** Claude said the weekly free-delivery lift fell to "about 0%" by week 8, leaning on one noisy week. Pooling weeks 5-8 gave +7.5% (95% CI 2.4% to 12.5%), against +31.9% in weeks 1-2. Claude caught it in a robustness check, and the claim became "decayed sharply but did not vanish".
3. **Incomplete first prompt.** Claude's first draft prompt for the agent covered only cleaning and the 12 questions. Re-reading the brief line by line showed it missed unit economics by hour band and city, the experiment method, dashboard features, the memo, the AI note, the bonus and the SQL beside each answer. It was replaced by AGENTS.md.

### Antigravity agent, Phase 1
No errors found in its outputs. Its plan flagged two issues unprompted: refunds are logged 6 hours after the order, and 17 test rows sit among the duplicates.

### How to log from now on
One row per phase: task, tool, how it was checked, any error found. Record only real incidents.

| Phase | Task | Tool | How it was checked | Real errors found |
|---|---|---|---|---|
| Phase 2 | Built `src/metrics.py`, wired `reports/unit_economics.md` into `scripts/run_pipeline.py`, built and executed `notebooks/robustness.ipynb` with static matplotlib charts, pinned `matplotlib`/`nbformat`/`nbclient`/`ipykernel` in `requirements.txt`, updated Tech stack in `README.md`, and added `tests/test_unit_economics.py`. | Antigravity agent | Re-ran `scripts/run_pipeline.py`; executed `notebooks/robustness.ipynb` via `nbclient` and verified embedded PNG outputs; ran `pytest -v` (16 passed: waterfall/Q3/Q4/Q6/Q7 reconciliation, exact break-even zero-residual checks, refund ordering, synthetic empty store-night & negative pre-store margin edge cases, notebook artifact check). | None |
