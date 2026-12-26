# Pre-Phase 6 Decision Checks: Universal Rs 25 Night Fee Estimates

Generated automatically by `scripts/run_pipeline.py` from `src/decision_checks.py` using `orders_fact`, `store_nights`, `raw_experiment_assignment`, `raw_customers`, and `cost_params`. All figures below are descriptive estimates and observed summaries only.

## Store-Cost Assumption & Estimation Method

- **Store-cost assumption:** Night store operating cost is **Rs 2,300.00 per night-enabled store per night**, treated as **avoidable** (saved if a store or city stops night operations) and charged for every night in the window, including empty store-nights (4 stores × 56 nights = 224 store-nights per city in Weeks 9–16, Rs 515,200.00/city; 4 stores × 28 nights = 112 store-nights per city in Weeks 13–16, Rs 257,600.00/city). Columns labelled **Before Store Cost** show the result if night store cost cannot be avoided.
- **Counterfactual estimate (labelled "Estimate"):** Within each city and window, control-arm night orders per assigned user and control-arm pre-store margin per night order (at the Rs 25 delivery fee) are scaled to all assigned users in that city, then unchanged city store-night cost is subtracted. Key assumptions: no interference between arms (SUTVA), control basket/discount/rider cost mix carries over to all users under a universal Rs 25 fee, and cancelled orders carry Rs 0 cost.
- **Uncertainty:** 95% confidence intervals come from a user-level bootstrap (2,000 resamples of assigned control users with replacement within each city, fixed seed `20260928`). Assigned-user counts and store-night costs stay fixed across draws.
- **2-store reduction assumption (optimistic):** Section 2 evaluates halving night stores from 4 to 2 per city while holding per-order margin constant. This is **optimistic**: longer rider distances, higher rider payouts, and slower delivery times are not modelled, so the reported demand retention needed is a **minimum**.

---

## 1. Estimate: Night Contribution per Order at Rs 25 Fee for Everyone

Estimated night contribution per order by city across both windows (Weeks 9–16 and Weeks 13–16) and all three refund treatments (0% primary, 22% of refunded GMV, 100% of refunded GMV). The **Before Store Cost** column applies if Rs 2,300/store-night is unavoidable.

### 1a. Weeks 9-16 (8 wks, 56 nights) (Estimate)

| City | Refund Treatment | Est. Night Orders | Before Store Cost / Order [95% CI] | After Store Cost / Order | 95% CI (After Store / Order) | Est. Total After Store [95% CI] |
|---|---|---:|---:|---:|---|---:|
| Bengaluru | 0% (Primary) | 9,552.4 | +Rs 61.83 [+Rs 60.44, +Rs 63.26] | **+Rs 7.90** | [+Rs 4.87, +Rs 10.92] | +Rs 75,430.20 [+Rs 44,185.98, +Rs 108,785.67] |
| Bengaluru | 22% of refunded GMV | 9,552.4 | +Rs 58.82 [+Rs 57.43, +Rs 60.30] | **+Rs 4.88** | [+Rs 1.81, +Rs 7.96] | +Rs 46,640.40 [+Rs 16,436.25, +Rs 79,767.12] |
| Bengaluru | 100% of refunded GMV | 9,552.4 | +Rs 48.13 [+Rs 45.64, +Rs 50.66] | **-Rs 5.80** | [-Rs 9.64, -Rs 2.12] | -Rs 55,432.54 [-Rs 88,493.36, -Rs 21,492.87] |
| Mumbai | 0% (Primary) | 8,220.5 | +Rs 61.93 [+Rs 60.50, +Rs 63.45] | **-Rs 0.74** | [-Rs 4.59, +Rs 2.97] | -Rs 6,085.75 [-Rs 35,950.17, +Rs 25,770.57] |
| Mumbai | 22% of refunded GMV | 8,220.5 | +Rs 58.96 [+Rs 57.47, +Rs 60.45] | **-Rs 3.71** | [-Rs 7.65, -Rs 0.01] | -Rs 30,530.25 [-Rs 59,880.19, -Rs 64.17] |
| Mumbai | 100% of refunded GMV | 8,220.5 | +Rs 48.42 [+Rs 45.89, +Rs 50.80] | **-Rs 14.26** | [-Rs 18.88, -Rs 10.18] | -Rs 117,197.14 [-Rs 148,421.37, -Rs 88,107.19] |
| Gurugram | 0% (Primary) | 4,726.7 | +Rs 61.08 [+Rs 58.97, +Rs 63.22] | **-Rs 47.92** | [-Rs 56.43, -Rs 40.45] | -Rs 226,502.28 [-Rs 248,838.32, -Rs 203,375.94] |
| Gurugram | 22% of refunded GMV | 4,726.7 | +Rs 58.06 [+Rs 56.00, +Rs 60.11] | **-Rs 50.94** | [-Rs 59.41, -Rs 43.54] | -Rs 240,784.30 [-Rs 262,125.65, -Rs 218,606.54] |
| Gurugram | 100% of refunded GMV | 4,726.7 | +Rs 47.34 [+Rs 43.21, +Rs 51.05] | **-Rs 61.65** | [-Rs 71.18, -Rs 53.39] | -Rs 291,420.55 [-Rs 316,551.56, -Rs 267,658.22] |
| Hyderabad | 0% (Primary) | 4,809.4 | +Rs 63.28 [+Rs 61.32, +Rs 65.30] | **-Rs 43.85** | [-Rs 52.43, -Rs 36.50] | -Rs 210,871.10 [-Rs 235,094.80, -Rs 187,146.49] |
| Hyderabad | 22% of refunded GMV | 4,809.4 | +Rs 61.10 [+Rs 59.06, +Rs 63.14] | **-Rs 46.02** | [-Rs 54.67, -Rs 38.61] | -Rs 221,347.21 [-Rs 245,399.62, -Rs 197,878.22] |
| Hyderabad | 100% of refunded GMV | 4,809.4 | +Rs 53.38 [+Rs 50.22, +Rs 56.48] | **-Rs 53.75** | [-Rs 62.66, -Rs 45.83] | -Rs 258,489.78 [-Rs 282,409.67, -Rs 234,044.69] |

### 1b. Weeks 13-16 (4 wks, 28 nights) (Estimate)

| City | Refund Treatment | Est. Night Orders | Before Store Cost / Order [95% CI] | After Store Cost / Order | 95% CI (After Store / Order) | Est. Total After Store [95% CI] |
|---|---|---:|---:|---:|---|---:|
| Bengaluru | 0% (Primary) | 4,793.4 | +Rs 60.56 [+Rs 58.58, +Rs 62.47] | **+Rs 6.82** | [+Rs 3.16, +Rs 10.26] | +Rs 32,694.26 [+Rs 14,378.97, +Rs 51,362.06] |
| Bengaluru | 22% of refunded GMV | 4,793.4 | +Rs 57.67 [+Rs 55.73, +Rs 59.57] | **+Rs 3.93** | [+Rs 0.23, +Rs 7.39] | +Rs 18,841.47 [+Rs 1,035.74, +Rs 36,827.05] |
| Bengaluru | 100% of refunded GMV | 4,793.4 | +Rs 47.43 [+Rs 44.13, +Rs 50.78] | **-Rs 6.32** | [-Rs 11.02, -Rs 1.84] | -Rs 30,272.93 [-Rs 50,938.75, -Rs 9,160.28] |
| Mumbai | 0% (Primary) | 4,178.0 | +Rs 63.80 [+Rs 61.75, +Rs 65.90] | **+Rs 2.14** | [-Rs 2.39, +Rs 6.49] | +Rs 8,933.76 [-Rs 9,602.09, +Rs 28,819.41] |
| Mumbai | 22% of refunded GMV | 4,178.0 | +Rs 60.73 [+Rs 58.60, +Rs 62.90] | **-Rs 0.93** | [-Rs 5.47, +Rs 3.53] | -Rs 3,876.37 [-Rs 21,660.04, +Rs 15,484.03] |
| Mumbai | 100% of refunded GMV | 4,178.0 | +Rs 49.86 [+Rs 46.25, +Rs 53.36] | **-Rs 11.80** | [-Rs 17.13, -Rs 6.70] | -Rs 49,294.11 [-Rs 68,505.24, -Rs 29,059.43] |
| Gurugram | 0% (Primary) | 2,366.3 | +Rs 61.37 [+Rs 58.48, +Rs 64.36] | **-Rs 47.49** | [-Rs 57.04, -Rs 38.75] | -Rs 112,379.86 [-Rs 125,191.95, -Rs 98,351.94] |
| Gurugram | 22% of refunded GMV | 2,366.3 | +Rs 58.17 [+Rs 55.24, +Rs 61.00] | **-Rs 50.69** | [-Rs 60.30, -Rs 41.94] | -Rs 119,953.75 [-Rs 132,200.88, -Rs 107,009.26] |
| Gurugram | 100% of refunded GMV | 2,366.3 | +Rs 46.82 [+Rs 40.46, +Rs 52.46] | **-Rs 62.04** | [-Rs 73.03, -Rs 52.33] | -Rs 146,806.63 [-Rs 163,816.26, -Rs 130,823.13] |
| Hyderabad | 0% (Primary) | 2,428.7 | +Rs 64.10 [+Rs 61.04, +Rs 67.17] | **-Rs 41.97** | [-Rs 52.23, -Rs 33.08] | -Rs 101,924.79 [-Rs 117,145.59, -Rs 86,899.18] |
| Hyderabad | 22% of refunded GMV | 2,428.7 | +Rs 61.50 [+Rs 58.34, +Rs 64.59] | **-Rs 44.57** | [-Rs 54.90, -Rs 35.75] | -Rs 108,245.51 [-Rs 123,234.72, -Rs 93,266.88] |
| Hyderabad | 100% of refunded GMV | 2,428.7 | +Rs 52.27 [+Rs 47.78, +Rs 56.88] | **-Rs 53.80** | [-Rs 64.45, -Rs 44.53] | -Rs 130,655.32 [-Rs 145,986.65, -Rs 114,961.60] |

---

## 2. Estimate: Break-Even Margin, Break-Even Volume, Demand Fall Cushion & 2-Store Retention

Computed on the primary (0% refund) basis under a universal Rs 25 night fee. **Demand fall cushion** = `1 - (break-even orders/SN / estimated orders/SN)`: positive values indicate how far demand can fall before reaching Rs 0 contribution; negative values indicate estimated demand is already below break-even. **Min. retention for 2 of 4 stores** = `(0.5 × store cost) / (estimated orders × pre-store margin/order)`: values above 100% mean 2 stores do not break even even if 100% of 4-store demand stays. Because longer rides and delivery-time effects are not modelled, 2-store retention figures are optimistic minimums.

### 2a. Weeks 9-16 (8 wks, 56 nights) (Estimate, Primary 0% Refund)

| City | Break-Even Gross Margin [95% CI] | Est. Orders / SN [95% CI] | Break-Even Orders / SN [95% CI] | Demand Fall Cushion [95% CI] | Min. Retention for 2 Stores [95% CI] |
|---|---:|---:|---:|---:|---:|
| Bengaluru | 20.29% [19.66%, 20.95%] | 42.64 [40.45, 44.84] | 37.20 [36.36, 38.06] | +12.8% [+7.9%, +17.4%] | 43.6% [41.3%, 46.1%] |
| Mumbai | 22.16% [21.36%, 22.99%] | 36.70 [34.64, 38.86] | 37.14 [36.25, 38.02] | -1.2% [-7.5%, +4.8%] | 50.6% [47.6%, 53.8%] |
| Gurugram | 32.43% [30.74%, 34.37%] | 21.10 [19.62, 22.50] | 37.66 [36.38, 39.00] | -78.5% [-93.4%, -65.2%] | 89.2% [82.6%, 96.7%] |
| Hyderabad | 31.34% [29.73%, 33.28%] | 21.47 [19.90, 23.01] | 36.35 [35.22, 37.51] | -69.3% [-83.9%, -57.0%] | 84.6% [78.5%, 92.0%] |

### 2b. Weeks 13-16 (4 wks, 28 nights) (Estimate, Primary 0% Refund)

| City | Break-Even Gross Margin [95% CI] | Est. Orders / SN [95% CI] | Break-Even Orders / SN [95% CI] | Demand Fall Cushion [95% CI] | Min. Retention for 2 Stores [95% CI] |
|---|---:|---:|---:|---:|---:|
| Bengaluru | 20.51% [19.79%, 21.30%] | 42.80 [40.35, 45.34] | 37.98 [36.82, 39.26] | +11.3% [+5.3%, +16.6%] | 44.4% [41.7%, 47.4%] |
| Mumbai | 21.55% [20.63%, 22.51%] | 37.30 [35.05, 39.67] | 36.05 [34.90, 37.25] | +3.4% [-3.9%, +10.1%] | 48.3% [45.0%, 51.9%] |
| Gurugram | 32.31% [30.32%, 34.48%] | 21.13 [19.52, 22.91] | 37.48 [35.74, 39.33] | -77.4% [-94.6%, -61.8%] | 88.7% [80.9%, 97.3%] |
| Hyderabad | 30.87% [28.93%, 33.22%] | 21.68 [19.88, 23.54] | 35.88 [34.24, 37.68] | -65.5% [-83.4%, -50.9%] | 82.7% [75.5%, 91.7%] |

---

## 3. Estimate: Bengaluru + Mumbai Combined 8-Week Total (Rs 25 Fee)

Joint 8-week (Weeks 9–16) estimate for Bengaluru and Mumbai combined, using the same city-level control bootstrap draws (store cost = Rs 1,030,400.00 across 448 store-nights).

| Refund Treatment | Est. Night Orders | Store Cost (Rs) | Est. Total Before Store [95% CI] | Est. Total After Store | 95% CI (After Store) |
|---|---:|---:|---:|---:|---|
| 0% (Primary) | 17,772.9 | Rs 1,030,400.00 | +Rs 1,099,744.46 [+Rs 1,055,051.96, +Rs 1,145,949.26] | **+Rs 69,344.46** | [+Rs 24,651.96, +Rs 115,549.26] |
| 22% of refunded GMV | 17,772.9 | Rs 1,030,400.00 | +Rs 1,046,510.15 [+Rs 1,002,764.09, +Rs 1,089,970.26] | **+Rs 16,110.15** | [-Rs 27,635.91, +Rs 59,570.26] |
| 100% of refunded GMV | 17,772.9 | Rs 1,030,400.00 | +Rs 857,770.32 [+Rs 811,825.93, +Rs 903,673.58] | **-Rs 172,629.68** | [-Rs 218,574.07, -Rs 126,726.42] |

---

## 4. 8-Week Policy Comparison: Total Night Contribution (Avoidable vs Unavoidable Store Cost)

### 4a. If Night Store Cost Is Avoidable (Rs 2,300/store-night saved when cities stop nights)

Comparison across five 8-week (Weeks 9–16) operating configurations when night store cost is avoidable. Status quo is observed; Rs 25 fee rows are counterfactual estimates with 95% user-level bootstrap CIs; stopping all nights yields Rs 0.00.

| Configuration | Type | Night Orders | Store Cost (Rs) | 0% Refund (Primary) [95% CI] | 22% Refund [95% CI] | 100% Refund [95% CI] |
|---|---|---:|---:|---:|---:|---:|
| Status quo (observed: 50/50 waiver, all 4 cities) | Observed | 29,343 | Rs 2,060,800.00 | -Rs 631,513.43 | -Rs 714,893.05 | -Rs 1,010,511.71 |
| Estimate: Rs 25 fee for everyone, all 4 cities open | Estimate | 27,309.0 | Rs 2,060,800.00 | -Rs 368,028.92 [-Rs 423,594.67, -Rs 310,846.36] | -Rs 446,021.36 [-Rs 499,753.93, -Rs 390,682.92] | -Rs 722,540.01 [-Rs 776,424.14, -Rs 665,475.06] |
| Estimate: Rs 25 fee, only Bengaluru + Mumbai open | Estimate | 17,772.9 | Rs 1,030,400.00 | +Rs 69,344.46 [+Rs 24,651.96, +Rs 115,549.26] | +Rs 16,110.15 [-Rs 27,635.91, +Rs 59,570.26] | -Rs 172,629.68 [-Rs 218,574.07, -Rs 126,726.42] |
| Estimate: Rs 25 fee, only Bengaluru open | Estimate | 9,552.4 | Rs 515,200.00 | +Rs 75,430.20 [+Rs 44,185.98, +Rs 108,785.67] | +Rs 46,640.40 [+Rs 16,436.25, +Rs 79,767.12] | -Rs 55,432.54 [-Rs 88,493.36, -Rs 21,492.87] |
| All nights stopped (0 cities open) | Deterministic | 0 | Rs 0.00 | +Rs 0.00 | +Rs 0.00 | +Rs 0.00 |

### 4b. If Night Store Cost Cannot Be Avoided (Fixed / Sunk Rs 2,060,800.00 Across All 16 Stores)

Same five 8-week (Weeks 9–16) configurations if the Rs 2,060,800.00 night store cost across all 16 night-enabled stores is a fixed commitment that continues even when cities stop nights. **Before Store (0% Ref)** shows marginal cash generated above the sunk cost; the three refund columns show net total contribution after subtracting the unavoidable Rs 2,060,800.00.

| Configuration | Type | Night Orders | Before Store (0% Ref) [95% CI] | Net After Sunk Store: 0% Ref [95% CI] | 22% Ref [95% CI] | 100% Ref [95% CI] |
|---|---|---:|---:|---:|---:|---:|
| Status quo (observed: 50/50 waiver, all 4 cities) | Observed | 29,343 | +Rs 1,429,286.57 | -Rs 631,513.43 | -Rs 714,893.05 | -Rs 1,010,511.71 |
| Estimate: Rs 25 fee for everyone, all 4 cities open | Estimate | 27,309.0 | +Rs 1,692,771.08 [+Rs 1,637,205.33, +Rs 1,749,953.64] | -Rs 368,028.92 [-Rs 423,594.67, -Rs 310,846.36] | -Rs 446,021.36 [-Rs 499,753.93, -Rs 390,682.92] | -Rs 722,540.01 [-Rs 776,424.14, -Rs 665,475.06] |
| Estimate: Rs 25 fee, only Bengaluru + Mumbai open | Estimate | 17,772.9 | +Rs 1,099,744.46 [+Rs 1,055,051.96, +Rs 1,145,949.26] | -Rs 961,055.54 [-Rs 1,005,748.04, -Rs 914,850.74] | -Rs 1,014,289.85 [-Rs 1,058,035.91, -Rs 970,829.74] | -Rs 1,203,029.68 [-Rs 1,248,974.07, -Rs 1,157,126.42] |
| Estimate: Rs 25 fee, only Bengaluru open | Estimate | 9,552.4 | +Rs 590,630.20 [+Rs 559,385.98, +Rs 623,985.67] | -Rs 1,470,169.80 [-Rs 1,501,414.02, -Rs 1,436,814.33] | -Rs 1,498,959.60 [-Rs 1,529,163.75, -Rs 1,465,832.88] | -Rs 1,601,032.54 [-Rs 1,634,093.36, -Rs 1,567,092.87] |
| All nights stopped (0 cities open) | Deterministic | 0 | +Rs 0.00 | -Rs 2,060,800.00 | -Rs 2,060,800.00 | -Rs 2,060,800.00 |

---

## 5. Waiver Net Effect by City (Exploratory, Weeks 9–16)

Exploratory city-level estimate of the free-delivery waiver's net effect on night contribution **before store cost** (store cost is unchanged by the experiment), scaled to the free-arm assigned users in each city: `(mean_free - mean_control) × N_free_city`. 95% CIs come from a stratified user-level bootstrap (2,000 reps, seed `20260928`).

| City | Free-Arm Users | Control Users | Mean Diff / User (Rs) | Est. Incremental Orders | Net Effect (Before Store, Rs) | 95% CI (Rs) |
|---|---:|---:|---:|---:|---:|---|
| Bengaluru | 7,255 | 7,119 | -Rs 12.85 | +517.6 | **-Rs 93,245.93** | [-Rs 113,654.33, -Rs 72,877.44] |
| Mumbai | 6,387 | 6,254 | -Rs 12.26 | +752.5 | **-Rs 78,335.83** | [-Rs 96,661.55, -Rs 57,810.08] |
| Gurugram | 3,729 | 3,798 | -Rs 10.43 | +512.3 | **-Rs 38,877.68** | [-Rs 54,034.90, -Rs 23,873.53] |
| Hyderabad | 3,727 | 3,731 | -Rs 14.23 | +251.6 | **-Rs 53,025.08** | [-Rs 69,151.44, -Rs 38,330.35] |
| **Four-city sum (stratified)** | 21,098 | 20,902 | — | +2,034.0 | **-Rs 263,484.51** | [-Rs 299,043.28, -Rs 228,070.15] |

For reference, the unstratified overall waiver net effect from `src/experiment.py` (Welch's t-test across all 42,000 users) is **-Rs 263,247.90** (95% CI [-Rs 298,651.65, -Rs 227,844.16]). The small difference from the four-city sum (-Rs 263,484.51) arises because the city sum weights each city's arm difference by its own free-arm share rather than pooling all cities.

---

## 6. Weekly Estimate by City: Orders per Store-Night & Contribution per Order (Weeks 9–16)

Weekly counterfactual estimates under the Rs 25 universal fee (primary 0% refund basis; 28 store-nights and Rs 64,400.00 store cost per city per week), shown beside **each week's own break-even orders per store-night** (`Rs 2,300 / weekly control pre-store margin per order`).

| City | Week | Est. Night Orders | Est. Orders / SN | Week Break-Even Orders / SN | Gap (Est. − BE) | Est. Contrib / Order (After Store) |
|---|---:|---:|---:|---:|---:|---:|
| Bengaluru | Week 9 | 1,227.6 | 43.84 | 36.22 | +7.62 | +Rs 11.04 |
| Bengaluru | Week 10 | 1,169.1 | 41.75 | 36.02 | +5.73 | +Rs 8.77 |
| Bengaluru | Week 11 | 1,245.8 | 44.49 | 37.20 | +7.29 | +Rs 10.13 |
| Bengaluru | Week 12 | 1,116.6 | 39.88 | 36.32 | +3.56 | +Rs 5.65 |
| Bengaluru | Week 13 | 1,213.5 | 43.34 | 38.76 | +4.57 | +Rs 6.26 |
| Bengaluru | Week 14 | 1,152.9 | 41.18 | 37.88 | +3.30 | +Rs 4.86 |
| Bengaluru | Week 15 | 1,146.9 | 40.96 | 38.91 | +2.05 | +Rs 2.95 |
| Bengaluru | Week 16 | 1,280.1 | 45.72 | 36.57 | +9.15 | +Rs 12.58 |
| Mumbai | Week 9 | 1,000.5 | 35.73 | 39.81 | -4.08 | -Rs 6.60 |
| Mumbai | Week 10 | 972.2 | 34.72 | 37.89 | -3.17 | -Rs 5.54 |
| Mumbai | Week 11 | 1,061.2 | 37.90 | 37.41 | +0.49 | +Rs 0.80 |
| Mumbai | Week 12 | 1,008.6 | 36.02 | 38.33 | -2.31 | -Rs 3.84 |
| Mumbai | Week 13 | 992.4 | 35.44 | 36.29 | -0.85 | -Rs 1.52 |
| Mumbai | Week 14 | 1,032.9 | 36.89 | 34.17 | +2.72 | +Rs 4.95 |
| Mumbai | Week 15 | 1,067.2 | 38.12 | 36.94 | +1.17 | +Rs 1.92 |
| Mumbai | Week 16 | 1,085.4 | 38.77 | 36.89 | +1.88 | +Rs 3.02 |
| Gurugram | Week 9 | 497.4 | 17.77 | 40.12 | -22.36 | -Rs 72.14 |
| Gurugram | Week 10 | 596.5 | 21.30 | 36.20 | -14.90 | -Rs 44.43 |
| Gurugram | Week 11 | 642.1 | 22.93 | 36.75 | -13.81 | -Rs 37.70 |
| Gurugram | Week 12 | 624.3 | 22.30 | 38.94 | -16.65 | -Rs 44.10 |
| Gurugram | Week 13 | 541.0 | 19.32 | 37.54 | -18.21 | -Rs 57.76 |
| Gurugram | Week 14 | 622.3 | 22.22 | 40.25 | -18.03 | -Rs 46.35 |
| Gurugram | Week 15 | 602.5 | 21.52 | 35.61 | -14.09 | -Rs 42.31 |
| Gurugram | Week 16 | 600.5 | 21.45 | 36.74 | -15.29 | -Rs 44.64 |
| Hyderabad | Week 9 | 609.7 | 21.77 | 40.23 | -18.46 | -Rs 48.46 |
| Hyderabad | Week 10 | 575.7 | 20.56 | 34.01 | -13.45 | -Rs 44.24 |
| Hyderabad | Week 11 | 625.7 | 22.35 | 37.32 | -14.97 | -Rs 41.30 |
| Hyderabad | Week 12 | 569.7 | 20.35 | 36.09 | -15.74 | -Rs 49.31 |
| Hyderabad | Week 13 | 619.7 | 22.13 | 35.20 | -13.07 | -Rs 38.58 |
| Hyderabad | Week 14 | 613.7 | 21.92 | 36.15 | -14.23 | -Rs 41.31 |
| Hyderabad | Week 15 | 621.7 | 22.20 | 36.77 | -14.57 | -Rs 41.04 |
| Hyderabad | Week 16 | 573.7 | 20.49 | 35.42 | -14.94 | -Rs 47.33 |
