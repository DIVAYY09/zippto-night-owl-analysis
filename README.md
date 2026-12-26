# Zippto Night Owl: are late-night orders making or losing money?

Analysis of Zippto's late-night (00:00-04:00) grocery delivery launch in four Indian cities, built to answer one question: do night orders make or lose money? It cleans 340,000 raw order rows, calculates contribution margin per order, and tests a free-delivery experiment. Includes SQL, a Streamlit dashboard and a one-page CFO memo.

Submission for the India AI Open (Accio) Round 2, Data Analyst (Gen AI) track, Build.

## Links

| Deliverable | Link |
|---|---|
| Live dashboard | [Open the dashboard](https://zippto-night-owl-dy.streamlit.app/) |
| Full report (PDF) | [reports/report.pdf](https://drive.google.com/file/d/1_vH64cq3juCLAbuMbZetF_X2Kd7Nz1SF/view?usp=drive_link) |
| CFO memo (1 page) | [reports/cfo_memo.md](https://drive.google.com/file/d/1iPBxlTHWDe5m2YlFl7z2H0zeXgMKnenp/view?usp=sharing) |
| Answers to the 12 questions, with SQL | [reports/answers.md](reports/answers.md) |

> If the dashboard shows a "sleeping" screen, click the wake-up button and wait a moment. Free Streamlit hosting pauses idle apps.

## The question

Zippto launched midnight-to-4 AM delivery on 28 September 2026 and waived the delivery fee for a random half of users. Finance argues that nights burn cash. Growth argues that nights build a habit. This project tests both claims against 16 weeks of order data: 8 weeks before launch and 8 after.

## Headline findings

Assuming the Rs 2,300 nightly store cost disappears when a city stops (if it does not, keep all four cities open at Rs 25):

- End free night delivery; charge everyone Rs 25.
- Stop nights in Gurugram and Hyderabad.
- Keep Bengaluru and review it after 4 weeks.
- Run Mumbai as an 8-week trial (stop rule: close a city below about 37 orders per store per night, or about 39 if 22% of refunds are deducted).

Key figures (8 post-launch weeks):

- **Nights lost Rs 6.32 lakh** (-Rs 21.52 per night order after store cost, vs Rs 97.17 on a day order).
- **Free delivery lost Rs 2.63 lakh** before store cost (+14.85% night orders, with lift falling from 32% in the first two weeks to 7.5% in the last four).
- **Estimate: gain of Rs 0.69 lakh per 8 weeks** (95% range Rs 0.25 to 1.16 lakh) — worth about Rs 7.0 lakh per 8 weeks vs status quo (Bengaluru +Rs 75,430, turning -Rs 55,433 if refunds are deducted in full; Mumbai trial expected cost Rs 6,086).

## Where to find the results

- **Decision and evidence:** [reports/cfo_memo.md](reports/cfo_memo.md)
- **The 12 business questions:** [reports/answers.md](reports/answers.md)
- **Margin by hour band and city:** [reports/unit_economics.md](reports/unit_economics.md)
- **Experiment readout:** [notebooks/experiment.ipynb](notebooks/experiment.ipynb)
- **How sensitive the conclusion is:** [notebooks/robustness.ipynb](notebooks/robustness.ipynb)
- **Bonus analyses:** [reports/bonus.md](reports/bonus.md)

## Approach

1. **Clean the data.** Fix duplicates, city spellings, mixed UTC and IST timestamps, refunds stored as negative rows, and test orders. Counts before and after are in [reports/data_quality.md](reports/data_quality.md).
2. **Build unit economics.** Contribution margin per order, from GMV to net revenue to margin, by hour band and city.
3. **Answer the 12 business questions.** Each answer sits beside the exact query that produced it.
4. **Analyse the experiment.** Randomisation checks, effects on conversion, frequency, order value and margin, with confidence intervals and a novelty check by week.
5. **Ship a dashboard.** Filters for city, hour band, week and experiment group, with drill-down from city to store to order.
6. **Stress-test the conclusion.** Sensitivity of the result to store cost, gross margin, rider cost and refunds.

## Data quality

| Issue | Fix |
|---|---|
| Duplicate order rows, whose copies differ in city spelling or time format | Normalise first, then keep one row per order and status |
| Inconsistent city spellings, casing and aliases | Map to four canonical cities; fail on any unknown value |
| Mixed UTC and IST timestamps | Convert UTC rows to IST (+5:30) so the 00:00 window and launch date are exact |
| Refunds stored as separate negative rows | Link each to its original order and attribute it to that order's time |
| Test orders | Remove |

Rows affected and counts before and after each step are in [reports/data_quality.md](reports/data_quality.md).

## Key definitions

| Term | Definition |
|---|---|
| Night | Orders placed from 00:00 up to (not including) 04:00 IST. Everything else is day. |
| Since launch | Orders on or after 28 September 2026, 00:00 IST (week 9). |
| Net revenue | 22% x (GMV - discount) + delivery fee |
| Contribution margin | Net revenue - rider cost (by hour) - packaging - night store cost |
| Night store cost | Rs 2,300 per night-enabled store per night, spread across that store-night's orders. Store-nights with no orders still count. |
| Net GMV | GMV minus refunds |

The primary margin follows the supplied formula and excludes refunds. The report shows refund sensitivities.

## Reproduce

Requires Python 3.12 or later.

```bash
git clone https://github.com/DIVAYY09/zippto-night-owl-analysis.git
cd zippto-night-owl-analysis
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python scripts/get_data.py        # downloads the dataset into data/
python scripts/run_pipeline.py    # cleaning, answers table, dashboard data
python scripts/build_report_pdf.py # full PDF report
pytest                            # reconciliation and edge-case tests
streamlit run app/app.py          # dashboard
```

The raw data is not stored in this repository. The dashboard reads a compact Parquet file in `app/data/`.

## Repository layout

```
AGENTS.md          Project brief and working rules
data/              Raw data (git-ignored; created by scripts/get_data.py)
scripts/           Data download and pipeline entry points
sql/               Cleaning and question queries
src/               Python modules (metrics, statistics, forecast)
notebooks/         Experiment analysis and robustness checks
app/               Streamlit dashboard and its Parquet data
reports/           Data quality, unit economics, answers, memo, AI note
docs/              Assumptions
tests/             Automated checks
AI_LOG.md          Log of AI assistance and checks
```

## How the numbers were checked

- Row counts reconcile at every cleaning step, and tests enforce it.
- Every refund is matched to exactly one order, and unknown city spellings or timestamp formats fail loudly.
- The 12 answers are recomputed in pandas by an independent test and must match the SQL results.
- Dashboard totals are tested against the answers table.

## Limitations

- Only 8 weeks of post-launch data, so long-run habit formation cannot be observed.
- Night store cost is treated as avoidable. If it is a fixed commitment, the conclusion changes; the robustness notebook quantifies this.
- Cancelled orders carry no cost in the supplied margin formula, which may flatter night margin.
- The experiment cannot detect interference between users who share stores and riders.
- Effects of fees other than those tested cannot be estimated from this data.

## Use of AI

AI tools helped with planning, code generation and review. What was checked, how, and where AI was wrong is documented in [reports/ai_judgment.md](reports/ai_judgment.md) and [AI_LOG.md](AI_LOG.md).

## Tech stack

DuckDB (SQL), Python (pandas, SciPy, statsmodels, matplotlib), Streamlit, Plotly, Groq (`groq`), ReportLab (`reportlab`), Jupyter (`nbformat`, `nbclient`, `ipykernel`) and pytest.

## Author

Divay · [LinkedIn](https://www.linkedin.com/in/divay09/)
