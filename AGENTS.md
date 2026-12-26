# Zippto Night Owl: project brief and rules

## Goal
Zippto (10-minute grocery) launched 00:00-04:00 delivery in 4 cities on 28 Sep 2026 and waived the delivery fee for a random half of users. The CFO says nights burn cash. Growth says they build a habit. Settle both with data.
The owner must be able to explain every decision.

## Working rules
- One phase at a time: plan, wait for approval, build, show results, stop.
- Never guess a definition. If this file and data/questions.md don't settle it, ask, or record the assumption in docs/assumptions.md.
- Every reported number comes from code. Never hardcode or invent a result.
- Never edit raw files in data/.
- Write simple code the owner can explain, with concise comments only where needed.
- After each phase, run the tests and list what you did NOT verify.
- Keep AI_LOG.md: task, how it was checked, real errors found and fixed. Never invent an error.
- No API keys or secrets in the repo.

## Stack and layout
DuckDB SQL (cleaning, metrics), Python 3.12+ (pandas, SciPy, statsmodels), Streamlit + Plotly (dashboard), pytest.
Do not add other libraries without asking. Pin versions in requirements.txt.
Folders: data/ (git-ignored), scripts/, sql/, src/, notebooks/, app/, reports/, docs/, tests/.
Extend .gitignore to cover .venv/, __pycache__/ and .streamlit/secrets.toml.
Commit only the compact Parquet the dashboard needs, in app/data/.

## Fixed names (README.md depends on these; do not rename)
- python scripts/get_data.py: downloads and unzips https://d2ufls9ug2ki79.cloudfront.net/uploaded/1797833337810-zippto_night_owl_v1.1.zip into data/
- python scripts/run_pipeline.py: cleaning, orders_fact, reports/data_quality.md, reports/answers.md, app/data/ Parquet
- pytest: all tests
- streamlit run app/app.py: dashboard
- reports/: data_quality.md, unit_economics.md, answers.md, cfo_memo.md, ai_judgment.md, bonus.md, report.pdf
- notebooks/: experiment.ipynb, robustness.ipynb
- docs/assumptions.md, AI_LOG.md, requirements.txt
Do not restructure README.md. Only the edits named under Phases 4 and 6 are allowed, and each fact in it must be true of the repo.

## Data
orders, customers, stores, riders, experiment_assignment, cost_rider_by_hour (CSV), cost_sheet.json, questions.md.
Inspect columns and values before writing any logic.

## Cleaning, in this order
1. Time: created_at ending in Z is UTC, add 5h30m. All others are already IST.
2. City: trim, lowercase, map mumbai/bombay, bengaluru/bangalore/blr, gurugram/gurgaon, hyderabad/hyd. Fail on any unknown value.
3. Duplicates: one row per (order_id, status). First assert that copies agree on normalised time, city and all business columns.
4. Remove is_test rows.
5. Refunds: REFUNDED rows with negative gmv; their order_id is the original plus "-R". Assert every refund matches an order. Give each refund the ORIGINAL order's time, city and group.
6. Metrics use DELIVERED orders. Report cancelled orders separately.
For every issue record rows affected, the fix, and counts before and after. Report any other issue you find before fixing it.

## Definitions
- Night: 00:00 <= IST time < 04:00. Day: everything else.
- Since launch: 2026-09-28 00:00 IST onward.
- Week 1 starts Monday 2026-08-03. Launch is week 9.
- Hour bands: Night 00-04, Morning 04-12, Afternoon 12-17, Evening 17-21, Late 21-24.
- AOV = sum of gross GMV / orders. Net GMV = GMV - refunds.
- On-time: delivered_minutes <= promised_minutes.
- Net revenue = 22% x (gmv - discount) + delivery_fee.
- Contribution = net revenue - rider cost for the IST hour - Rs 7 packaging - night store cost (night orders only).
- Night store cost: Rs 2300 per night-enabled store per night, every night from launch to the last date in the data, spread over that store-night's orders. Empty store-nights still count in totals.
- Primary margin ignores refunds, as the given formula does. Show two sensitivities: deduct 22% of refunded GMV; deduct all of it.

## The 12 questions (interpretations)
Use the wording in data/questions.md, with these readings:
- Q8: of customers with 1+ night order since launch, share with 2+ NIGHT orders.
- Q9: refunded GMV / GMV, split by the original order's night or day.
- Q10: all duplicate rows removed, across all statuses.
- Q11: counted on the raw file.
- Q12: night orders / ALL assigned users in the group, including those with none. Lift = free / control - 1.

## Deliverables
**M1** reports/data_quality.md.

**M2** reports/unit_economics.md: GMV -> net revenue -> rider -> packaging -> store -> contribution, by hour band and city. State whether night orders are margin-positive. Add store-level results and break-even orders per store-night.

**M3** sql/questions.sql and a generated reports/answers.md with columns: question, answer, exact SQL used.

**M4** notebooks/experiment.ipynb:
- Randomisation: sample ratio test; balance on city, signup date, pre-launch orders and GMV.
- Intention-to-treat on all assigned users.
- Conversion (1+ night order), night orders per user, night AOV (user-clustered or bootstrap), contribution per user and per night order (before and after store cost).
- Effect, 95% CI and p-value for each.
- Novelty: lift by week with CI, and early weeks against late weeks pooled.
- Day-order spillover; results by city and pre-launch frequency (label exploratory); rank test and capped-outlier checks.
- Which delivery fees are actually being compared (check the data), and fees forgone per incremental order.
- Limitations.

**M5** app/: Streamlit dashboard.
- Metrics: orders, GMV, AOV, contribution per order, repeat rate, on-time %.
- Filters: city, hour band, week, experiment group. Drill-down: city -> store -> orders.
- Repeat rate = customers with 2+ orders / customers with 1+, within the selection.
- Everything reads one orders_fact table. Store cost is allocated per store-night BEFORE filtering.
- Empty selection shows a message. Warn below 30 orders. Label experiment groups in pre-launch weeks as retrospective.

**M6** reports/cfo_memo.md, one page: decision first, three pieces of evidence, risks and assumptions, what would change the decision, next test.

**M7** reports/ai_judgment.md from AI_LOG.md: where AI helped, how it was checked, one place it was wrong.

**Robustness** notebooks/robustness.ipynb: sensitivity and break-even for store cost, gross margin, rider cost and refunds; what if the store cost cannot be avoided.

**Bonus** (write reports/bonus.md covering each item; say plainly which were not attempted)
- Do night users order more in the day too? Compare before and after against other users; note selection bias and check with the experiment.
- 4-week night demand forecast by city: seasonal-naive baseline against one better model, backtest, interval.
- "Ask the data" chat: read-only DuckDB, single SELECT only, show the SQL, refuse out-of-scope questions, survive API failure, key in Streamlit secrets.

**Submission**: public repo, README with links and reproduction steps, report PDF from the reports, live dashboard URL.

## Tests
Row counts reconcile; all refunds match; unknown city or time format fails; dashboard totals equal answers.md; empty filters don't crash. tests/test_crosscheck.py recomputes the 12 answers in pandas, independently of the SQL, and asserts they match answers.md.

## Phases
1. Setup, cleaning, orders_fact, M1, M3, tests
2. M2 and robustness
3. M4
4. M5 and deployment. When the owner gives you the live URL, replace DASHBOARD_URL in README.md.
5. Bonus
6. M6, M7, report.pdf, final check from a fresh clone. Add a "Headline findings" section to README.md under "The question": the decision in one sentence plus three numbers copied from reports/cfo_memo.md. Check every README statement against the repo.
