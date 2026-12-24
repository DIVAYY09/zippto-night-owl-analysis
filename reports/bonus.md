# Bonus Analyses (Phase 5)

Generated automatically by `scripts/run_pipeline.py` from cleaned data in `orders_fact`, `raw_customers`, and `raw_experiment_assignment`. Every number below is computed in code.

## Completion Status

| Bonus item | Status | Where to inspect |
|---|---|---|
| 1. Do night users order more in the day too? | Completed | Section 1 below (`src/bonus.py`) |
| 2. 4-week night demand forecast by city | Completed | Section 2 below (`src/forecast.py`) and dashboard **Forecast** view |
| 3. "Ask the data" natural-language SQL chat | Completed | Section 3 below (`src/ask.py`) and dashboard **Ask** view |

All three bonus items were attempted and completed.

---

## 1. Do Night Users Order More in the Day Too?

**Short answer:** Neither the non-overlapping observational comparison nor the randomised experiment shows a statistically significant increase in daytime ordering.

All **42,000** assigned customers signed up on or before `2026-08-03` (the first day of Week 1), so every customer is observed across all 8 pre-launch weeks and all 8 post-launch weeks. Zero-order customers are included in every denominator.

### Headline observational estimate (non-overlapping windows)

To avoid defining the user group during the same weeks used to measure daytime ordering, night users are defined by placing **1+ delivered night order in Weeks 9–10 only** (**5,233** users), compared against all other assigned users (**36,767** users). The outcome is **delivered day orders per user per week** in **Weeks 11–16** (6 weeks) minus **Weeks 1–8** (8 weeks).

| Group | Users | Pre: Weeks 1–8 (day orders/wk) | Post: Weeks 11–16 (day orders/wk) | Change (post − pre) | 95% CI on change |
|---|---:|---:|---:|---:|---|
| Night users (1+ night order in W9–10) | 5,233 | 0.4313 | 0.4321 | +0.0008 | [-0.0086, +0.0102] |
| All other users | 36,767 | 0.4257 | 0.4291 | +0.0035 | [-0.0002, +0.0071] |
| **Difference-in-differences (Welch)** | **42,000** | Pre gap: +0.0056 (p = 0.3149) | Post gap: +0.0029 (p = 0.6208) | **-0.0027** | **[-0.0127, +0.0074]** (p = 0.6007) |

### Why the observational DiD is still subject to selection bias

Even after separating the classification window (Weeks 9–10) from the outcome window (Weeks 11–16), this difference-in-differences estimate is **descriptive, not causal**:

- **Self-selection rather than random assignment:** Users who chose to order at night in Weeks 9–10 were not randomly assigned (pre-launch daytime rate 0.4313 vs 0.4257 orders/week, difference +0.0056, 95% CI [-0.0053, +0.0166], p = 0.3149). Even when the pre-launch daytime gap is statistically unclear, unobserved differences between adopters and non-adopters can still bias post-launch trends.
- **Regression to the mean:** Users selected for higher recent ordering tend to drift back toward the population mean in later weeks regardless of night delivery.
- **Unobserved routine or demand shocks:** Lifestyle changes (shift work, guests, travel, exam or project periods) that drive night ordering can simultaneously shift daytime ordering.
- **Day-to-night substitution:** If some late-evening or next-morning orders simply moved into the 00:00–04:00 slot, substitution pulls the daytime change downward.

### Sensitivity check (full post-launch classification)

Classifying night users across all post-launch weeks (**1+ night order in Weeks 9–16**: **8,968** users vs **33,032** others) and comparing Weeks 9–16 against Weeks 1–8 selects directly on post-launch activity during the same outcome window, so it is reported only as a sensitivity check:

| Scale | Night users change | Other users change | DiD (Night − Others) | 95% CI | p-value |
|---|---:|---:|---:|---|---:|
| Day orders per user per week | -0.0019 | +0.0048 | -0.0066 | [-0.0143, +0.0010] | 0.0889 |
| 8-week total day orders per user | -0.0148 | +0.0382 | -0.0530 | [-0.1141, +0.0081] | 0.0889 |

### Causal evidence: experiment ITT day-order guardrail

The free-delivery experiment randomly increased night ordering without changing daytime fees (Rs 15 in both arms). Reusing the Phase 3 intention-to-treat guardrail across all **42,000** assigned users tests whether higher night ordering caused more daytime orders:

| Metric (Weeks 9–16, ITT) | Free delivery (Rs 0 night) | Control (Rs 25 night) | Diff (Free − Control) | 95% CI | p-value |
|---|---:|---:|---:|---|---:|
| Post-launch day orders per user (8 weeks) | 3.4539 | 3.4213 | +0.0326 (+0.95%) | [-0.0260, +0.0912] | 0.2752 |
| Equivalent per week (÷ 8 weeks) | 0.4317 | 0.4277 | +0.0041 | [-0.0032, +0.0114] | 0.2752 |
| Regression-adjusted (city + pre-launch orders/GMV) | — | — | +0.0364 | — | 0.1163 |

This estimates the causal effect of the night fee waiver on daytime orders. The 95% confidence interval spans zero, so the experiment detects no daytime habit spillover (and no large daytime cannibalisation) from incremental night orders.

---

## 2. 28-Day Night Demand Forecast by City

- **History:** Daily delivered night orders per city from `2026-09-28` to `2026-11-22` (56 days, 8 full weeks; cancelled orders excluded).
- **Backtest split:** Train `2026-09-28` to `2026-11-08` (42 days, 6 weekly cycles); holdout `2026-11-09` to `2026-11-22` (14 days).
- **Forecast horizon:** `2026-11-23` to `2026-12-20` (28 days, Weeks 17–20), precomputed by `scripts/run_pipeline.py` into `app/data/forecast.parquet` and `app/data/forecast_backtest.parquet`.

### 14-day holdout comparison (one model selected on pooled MAE)

| City | Model | Holdout MAE (orders/day) | Holdout MAPE (%) | 95% PI coverage (%) | Selected |
|---|---|---:|---:|---:|---|
| Bengaluru | Seasonal naive (7-day) | 10.50 | 6.29% | 100.0% | Yes |
| Bengaluru | ETS (damped trend, 7-day seasonal) | 10.12 | 6.10% | 100.0% | No |
| Mumbai | Seasonal naive (7-day) | 13.50 | 9.08% | 100.0% | Yes |
| Mumbai | ETS (damped trend, 7-day seasonal) | 16.15 | 10.52% | 71.4% | No |
| Gurugram | Seasonal naive (7-day) | 6.79 | 7.56% | 100.0% | Yes |
| Gurugram | ETS (damped trend, 7-day seasonal) | 6.89 | 7.82% | 78.6% | No |
| Hyderabad | Seasonal naive (7-day) | 7.86 | 9.47% | 100.0% | Yes |
| Hyderabad | ETS (damped trend, 7-day seasonal) | 6.15 | 7.20% | 100.0% | No |
| **All cities** | Seasonal naive (7-day) | 9.66 | 8.10% | 100.0% | Yes |
| **All cities** | ETS (damped trend, 7-day seasonal) | 9.83 | 7.91% | 87.5% | No |

**Seasonal naive (7-day)** achieved the lower pooled MAE across all 56 city-day holdout points (9.66 vs 9.83 orders/day for ETS), so it is selected as the single model for all four cities and refitted on all 56 post-launch days. With only 42 training days and early post-launch novelty decay, the damped-trend ETS model can over-extrapolate local level shifts relative to the 7-day seasonal-naive baseline.

### 28-day forecast summary (`2026-11-23` to `2026-12-20`)

| City | Last 14d actual mean/day | Forecast mean/day | 28-day point total | Week 17 point total | Week 20 point total | Daily 95% interval range |
|---|---:|---:|---:|---:|---:|---|
| Bengaluru | 171.2 | 174.7 | 4,892 | 1,223 | 1,223 | 61 to 269 orders/day |
| Mumbai | 158.5 | 158.7 | 4,444 | 1,111 | 1,111 | 61 to 255 orders/day |
| Gurugram | 91.5 | 88.4 | 2,476 | 619 | 619 | 40 to 137 orders/day |
| Hyderabad | 86.3 | 83.6 | 2,340 | 585 | 585 | 16 to 153 orders/day |
| **All cities (sum of point forecasts)** | **507.5** | **505.4** | **14,152** | **3,538** | **3,538** | Daily intervals are per city only |

**Interval note and assumptions:**
- Prediction intervals (95%) are computed **per city per day** only (`lo95` to `hi95` in `app/data/forecast.parquet`). Summing daily interval bounds across days or cities does not produce a valid aggregate interval, so weekly and 28-day figures are point totals only.
- Forecast assumes the current 50/50 free-delivery split, current Rs 25 control fee, and the existing 16 night-enabled stores remain unchanged.
- Only 8 post-launch weeks exist and holiday effects (such as Diwali on 8 Nov 2026 inside the training window) are not modelled explicitly, so uncertainty widens steadily over the 4-week horizon.

---

## 3. "Ask the Data" Natural-Language SQL Chat

Implemented in `src/ask.py` and exposed in the dashboard **Ask** view.

### Design and safety controls

- **Model & SDK:** Official `groq` Python package (pinned in `requirements.txt`), reading `GROQ_API_KEY` and `GROQ_MODEL` (default expected: `openai/gpt-oss-120b`) from `st.secrets`. `.streamlit/secrets.toml` is git-ignored and never opened, logged, or printed by code or tests.
- **Minimal context sent to model:** Only table/column schemas, `AGENTS.md` business definitions, SQL rules, and the user's question (capped at 300 characters) are sent to Groq. No data rows, query results, or secrets are sent to the model.
- **Locked in-memory DuckDB:** Both dashboard tables (`orders` and `assigned_users`) are copied into memory before setting `autoinstall_known_extensions = false`, `autoload_known_extensions = false`, `memory_limit = '512MB'`, `threads = 2`, `enable_external_access = false`, and finally `lock_configuration = true`.
- **Parser-based single-SELECT gate:** Before execution, `duckdb.extract_statements(sql)` must return exactly one statement of type `StatementType.SELECT`. Destructive DDL/DML, multi-statement SQL, `COPY`, `ATTACH`, `SET`, `PRAGMA`, and file-reading functions are blocked by both the gate and DuckDB's locked configuration.
- **Execution bounds:** Results are capped at **200 rows** (fetching 201 to flag truncation), with a **10.0s** interrupt timer and a **20-call** per-session API cap.
- **Refusal & failure handling:** The model returns structured JSON (`answerable: false` with a reason when the data cannot answer a question, such as future dates, weather, or competitors). Missing key, authentication, rate-limit, model-unavailable, network, and malformed-JSON failures display plain-language messages without exposing raw exceptions or secrets.

### Six offline preset questions (fixed SQL, no API required)

1. **Delivered orders & net GMV by city** — Delivered orders and net GMV (GMV minus refunds) by city since launch (matches Q2).
2. **Night share by week** — Night orders as a percentage of all delivered orders by week since launch (Weeks 9-16).
3. **Night contribution by city** — Contribution margin per delivered night order by city since launch, lowest first (matches Q7).
4. **Free vs control night orders/user** — Intention-to-treat night orders per assigned user across all 42,000 users and % lift (matches Q12).
5. **On-time % night vs day** — Percentage of delivered orders arriving within promised minutes, night vs day since launch (matches Q5).
6. **Lowest 10 night stores** — The 10 night-enabled stores with the fewest night orders per store-night since launch.
