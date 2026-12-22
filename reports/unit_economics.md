# Unit Economics Report (M2)

Generated automatically by `scripts/run_pipeline.py` from `orders_fact`, `store_nights`, `cancelled_orders`, and `raw_experiment_assignment` (post-launch window: weeks 9–16, `2026-09-28` to `2026-11-22`).

## Executive Answer

**No — night orders are currently margin-negative at -Rs 21.52 per order (-Rs 631,513.43 total across 29,343 post-launch night orders), compared with +Rs 97.17 per order on day orders.** Before night store fixed costs, each night order actually earns +Rs 48.71 (Rs 113.71 net revenue from an AOV of Rs 475.08 and average delivery fee of Rs 11.58, minus Rs 58.00 rider cost and Rs 7.00 packaging), which is overwhelmed by Rs 70.23 per order in night store operating cost (Rs 2,060,800.00 across 896 store-nights at Rs 2,300.00/store-night, averaging 32.75 orders/store-night against a break-even of 47.22). This conclusion rests on the assumption that the Rs 2,300.00/store-night cost is **avoidable** (saved if night operations close); if that cost is a **fixed, unavoidable commitment**, night orders are **margin-positive** at +Rs 48.71/order (+Rs 1,429,286.57 total) — and remain positive even after deducting 22% (+Rs 45.87/order) or 100% (+Rs 35.79/order) of refunded GMV.

---

## 1. Per-Order & Total-Rs Waterfall (Post-Launch, Weeks 9–16)

Night store cost is sourced from `store_nights` (Rs 2,300 × 896 store-nights = Rs 2,060,800) so any empty store-nights always count in totals. Primary contribution excludes refunds.

### 1a. Night vs Day

| Period | Orders | GMV / Order | Discount / Order | Delivery Fee / Order | Net Rev / Order | Rider / Order | Pkg / Order | Store Cost / Order | Contrib / Order | Total GMV (Rs) | Total Net Rev (Rs) | Total Store Cost (Rs) | Total Contribution (Rs) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Night | 29,343 | 475.08 | 10.84 | 11.58 | 113.71 | 58.00 | 7.00 | 70.23 | **-21.52** | 13,940,154.26 | 3,336,581.57 | 2,060,800.00 | **-631,513.43** |
| Day | 144,383 | 575.30 | 11.73 | 15.00 | 138.99 | 34.81 | 7.00 | 0.00 | **+97.17** | 83,063,651.18 | 20,067,264.76 | 0.00 | **+14,030,313.76** |

### 1b. By Hour Band (Post-Launch)

| Hour Band | Orders | GMV / Order | Discount / Order | Delivery Fee / Order | Net Rev / Order | Rider / Order | Pkg / Order | Store Cost / Order | Contrib / Order | Total Net Rev (Rs) | Total Contribution (Rs) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Night 00-04 | 29,343 | 475.08 | 10.84 | 11.58 | 113.71 | 58.00 | 7.00 | 70.23 | **-21.52** | 3,336,581.57 | **-631,513.43** |
| Morning 04-12 | 30,545 | 573.51 | 11.63 | 15.00 | 138.61 | 34.00 | 7.00 | 0.00 | **+97.61** | 4,233,958.32 | **+2,981,613.32** |
| Afternoon 12-17 | 39,435 | 579.37 | 11.73 | 15.00 | 139.88 | 34.00 | 7.00 | 0.00 | **+98.88** | 5,516,219.56 | **+3,899,384.56** |
| Evening 17-21 | 48,034 | 572.54 | 11.78 | 15.00 | 138.37 | 34.00 | 7.00 | 0.00 | **+97.37** | 6,646,337.53 | **+4,676,943.53** |
| Late 21-24 | 26,369 | 576.32 | 11.74 | 15.00 | 139.21 | 38.45 | 7.00 | 0.00 | **+93.76** | 3,670,749.35 | **+2,472,372.35** |

### 1c. By City (Night vs Day, Post-Launch)

| City | Period | Orders | GMV / Order | Discount / Order | Net Rev / Order | Rider / Order | Pkg / Order | Store Cost / Order | Contrib / Order | Total Store Cost (Rs) | Total Contribution (Rs) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Bengaluru | Night | 10,070 | 477.32 | 10.74 | 114.39 | 58.00 | 7.00 | 51.16 | **-1.77** | 515,200.00 | **-17,815.72** |
| Gurugram | Night | 5,239 | 471.39 | 10.92 | 112.68 | 58.00 | 7.00 | 98.34 | **-50.65** | 515,200.00 | **-265,379.95** |
| Hyderabad | Night | 5,061 | 478.21 | 11.08 | 114.65 | 58.00 | 7.00 | 101.80 | **-52.14** | 515,200.00 | **-263,896.17** |
| Mumbai | Night | 8,973 | 472.94 | 10.77 | 113.01 | 58.00 | 7.00 | 57.42 | **-9.41** | 515,200.00 | **-84,421.58** |
| Bengaluru | Day | 48,679 | 574.42 | 11.70 | 138.80 | 34.81 | 7.00 | 0.00 | **+96.98** | 0.00 | **+4,721,095.36** |
| Gurugram | Day | 25,770 | 577.50 | 11.88 | 139.44 | 34.81 | 7.00 | 0.00 | **+97.63** | 0.00 | **+2,515,802.12** |
| Hyderabad | Day | 25,581 | 575.15 | 11.80 | 138.94 | 34.80 | 7.00 | 0.00 | **+97.14** | 0.00 | **+2,484,849.01** |
| Mumbai | Day | 44,353 | 575.08 | 11.62 | 138.96 | 34.82 | 7.00 | 0.00 | **+97.14** | 0.00 | **+4,308,567.26** |

### 1d. City × Hour Band Summary (Post-Launch)

| City | Hour Band | Orders | GMV / Order | Net Rev / Order | Rider / Order | Store Cost / Order | Contrib / Order | Total Contribution (Rs) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Bengaluru | Night 00-04 | 10,070 | 477.32 | 114.39 | 58.00 | 51.16 | -1.77 | -17,815.72 |
| Bengaluru | Morning 04-12 | 10,267 | 573.55 | 138.70 | 34.00 | 0.00 | +97.70 | +1,003,099.57 |
| Bengaluru | Afternoon 12-17 | 13,182 | 582.58 | 140.50 | 34.00 | 0.00 | +99.50 | +1,311,624.60 |
| Bengaluru | Evening 17-21 | 16,328 | 568.92 | 137.64 | 34.00 | 0.00 | +96.64 | +1,577,917.29 |
| Bengaluru | Late 21-24 | 8,902 | 573.43 | 138.52 | 38.45 | 0.00 | +93.06 | +828,453.90 |
| Gurugram | Night 00-04 | 5,239 | 471.39 | 112.68 | 58.00 | 98.34 | -50.65 | -265,379.95 |
| Gurugram | Morning 04-12 | 5,413 | 575.99 | 139.12 | 34.00 | 0.00 | +98.12 | +531,149.24 |
| Gurugram | Afternoon 12-17 | 7,121 | 581.65 | 140.33 | 34.00 | 0.00 | +99.33 | +707,354.55 |
| Gurugram | Evening 17-21 | 8,554 | 575.00 | 138.84 | 34.00 | 0.00 | +97.84 | +836,943.65 |
| Gurugram | Late 21-24 | 4,682 | 577.48 | 139.51 | 38.46 | 0.00 | +94.05 | +440,354.69 |
| Hyderabad | Night 00-04 | 5,061 | 478.21 | 114.65 | 58.00 | 101.80 | -52.14 | -263,896.17 |
| Hyderabad | Morning 04-12 | 5,523 | 570.68 | 137.94 | 34.00 | 0.00 | +96.94 | +535,413.98 |
| Hyderabad | Afternoon 12-17 | 7,035 | 575.41 | 139.11 | 34.00 | 0.00 | +98.11 | +690,183.56 |
| Hyderabad | Evening 17-21 | 8,388 | 575.03 | 138.80 | 34.00 | 0.00 | +97.80 | +820,377.49 |
| Hyderabad | Late 21-24 | 4,635 | 580.28 | 140.10 | 38.41 | 0.00 | +94.69 | +438,873.98 |
| Mumbai | Night 00-04 | 8,973 | 472.94 | 113.01 | 58.00 | 57.42 | -9.41 | -84,421.58 |
| Mumbai | Morning 04-12 | 9,342 | 573.71 | 138.62 | 34.00 | 0.00 | +97.62 | +911,950.52 |
| Mumbai | Afternoon 12-17 | 12,097 | 576.83 | 139.39 | 34.00 | 0.00 | +98.39 | +1,190,221.86 |
| Mumbai | Evening 17-21 | 14,764 | 573.70 | 138.65 | 34.00 | 0.00 | +97.65 | +1,441,705.10 |
| Mumbai | Late 21-24 | 8,150 | 576.55 | 139.28 | 38.45 | 0.00 | +93.83 | +764,689.78 |

---

## 2. Night Economics by IST Hour (00:00–03:59)

In `orders_fact`, each night order carries its store-night's equal per-order share of Rs 2,300 (`2300 / store_night_orders`). Because the store-night fee is incurred once for the entire 00:00–04:00 window, summing allocated store cost across hours 0–3 reconciles 100% to Rs 2,060,800.00. Because per-order allocation spreads the store-night cost evenly across orders, every hour looks similar at roughly -Rs 21.84 to -Rs 21.24 per order (overall -Rs 21.52); the equal-hour-share illustration below gives the clearer view of how thinly the later hours perform.

| IST Hour | Orders | Orders / Store-Night | GMV / Order | Rider / Order | Contrib Before Store / Order | Allocated Store Cost / Order | Contrib After Store / Order | Total Contrib Before Store (Rs) | Total Contrib After Store (Rs) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 00:00–01:00 | 12,281 | 13.71 | 475.64 | 58.00 | +48.85 | 70.09 | **-21.24** | +599,957.61 | **-260,846.40** |
| 01:00–02:00 | 8,796 | 9.82 | 473.46 | 58.00 | +48.20 | 70.04 | **-21.84** | +423,932.93 | **-192,128.45** |
| 02:00–03:00 | 5,303 | 5.92 | 475.11 | 58.00 | +48.93 | 70.49 | **-21.55** | +259,490.41 | **-114,295.30** |
| 03:00–04:00 | 2,963 | 3.31 | 477.45 | 58.00 | +49.24 | 70.92 | **-21.68** | +145,905.62 | **-64,243.27** |

### Labelled Illustration: If Store Cost Scaled Linearly With Open Hours (Not Confirmed by Cost Sheet)

> **Illustrative only:** `cost_sheet.json` specifies a flat Rs 2,300.00 per night-enabled store per night and **does not confirm** that night store cost scales proportionally with open hours (e.g., closing at 02:00 may not save 50% of shift/security/lease costs). If it *did* scale equally across the 4 hours (Rs 575.00 per store-hour per night, or Rs 515,200.00 per hour across 896 store-nights), hours **00:00–01:00** would cover their share, while hours **01:00–02:00, 02:00–03:00, 03:00–04:00** would not.

| IST Hour | Orders | Contrib Before Store (Rs) | Equal 1/4 Store Cost Share (Rs) | Net Surplus / Deficit (Rs) | Surplus / Order (Rs) | Covers 1/4 Share? |
|---|---:|---:|---:|---:|---:|---|
| 00:00–01:00 | 12,281 | +599,957.61 | 515,200.00 | **+84,757.61** | +6.90 | **Yes** |
| 01:00–02:00 | 8,796 | +423,932.93 | 515,200.00 | **-91,267.07** | -10.38 | **No** |
| 02:00–03:00 | 5,303 | +259,490.41 | 515,200.00 | **-255,709.59** | -48.22 | **No** |
| 03:00–04:00 | 2,963 | +145,905.62 | 515,200.00 | **-369,294.38** | -124.64 | **No** |

---

## 3. Store-Level Night Results & Break-Even Orders per Store-Night

Although assigned users are split 50/50 between treatment and control, post-launch night orders are **53.69%** free (Rs 0) and **46.31%** paid (Rs 25), giving an average delivery fee of **Rs 11.58** per night order. At those fees actually charged, **1 of 16** night-enabled stores are margin-positive. Break-even orders per store-night equals `Rs 2,300 / contribution_before_store_per_order`, which is **47.22** here versus **37.11** in Section 6 because mixed fees yield +Rs 48.71/order before store cost compared with +Rs 61.99/order when everyone pays the Rs 25 fee.

### 3a. City & Overall Break-Even Summary

| City | Night Stores | Store-Nights | Night Orders | Orders / Store-Night | Break-Even Orders / Store-Night | Gap (Actual − BE) | Contrib Before Store / Order | Store Cost / Order | Contrib After Store / Order | Total Night Contribution (Rs) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Bengaluru | 4 | 224 | 10,070 | 44.96 | 46.57 | -1.61 | +49.39 | 51.16 | -1.77 | -17,815.72 |
| Mumbai | 4 | 224 | 8,973 | 40.06 | 47.91 | -7.85 | +48.01 | 57.42 | -9.41 | -84,421.58 |
| Gurugram | 4 | 224 | 5,239 | 23.39 | 48.23 | -24.85 | +47.68 | 98.34 | -50.65 | -265,379.95 |
| Hyderabad | 4 | 224 | 5,061 | 22.59 | 46.32 | -23.73 | +49.65 | 101.80 | -52.14 | -263,896.17 |
| **All Cities** | 16 | 896 | 29,343 | 32.75 | 47.22 | -14.47 | +48.71 | 70.23 | **-21.52** | **-631,513.43** |

### 3b. All 16 Night-Enabled Stores (Ranked by Contribution per Night Order)

| Store ID | City | Store-Nights | Night Orders | Orders / Store-Night | Break-Even Orders / Store-Night | Gap (Actual − BE) | Contrib Before Store / Order | Store Cost / Order | Contrib After Store / Order | Total Night Contribution (Rs) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `SBEN01` | Bengaluru | 56 | 2,588 | 46.21 | 45.99 | +0.23 | +50.01 | 49.77 | **+0.25** | +636.62 |
| `SBEN03` | Bengaluru | 56 | 2,471 | 44.12 | 46.15 | -2.02 | +49.84 | 52.12 | **-2.28** | -5,644.12 |
| `SBEN00` | Bengaluru | 56 | 2,517 | 44.95 | 47.12 | -2.18 | +48.81 | 51.17 | **-2.36** | -5,952.62 |
| `SBEN02` | Bengaluru | 56 | 2,494 | 44.54 | 47.04 | -2.50 | +48.90 | 51.64 | **-2.75** | -6,855.60 |
| `SMUM02` | Mumbai | 56 | 2,311 | 41.27 | 46.52 | -5.25 | +49.44 | 55.73 | **-6.29** | -14,538.25 |
| `SMUM01` | Mumbai | 56 | 2,248 | 40.14 | 48.41 | -8.26 | +47.51 | 57.30 | **-9.78** | -21,989.74 |
| `SMUM00` | Mumbai | 56 | 2,169 | 38.73 | 46.64 | -7.91 | +49.32 | 59.38 | **-10.07** | -21,832.70 |
| `SMUM03` | Mumbai | 56 | 2,245 | 40.09 | 50.26 | -10.17 | +45.76 | 57.37 | **-11.61** | -26,060.90 |
| `SHYD03` | Hyderabad | 56 | 1,298 | 23.18 | 45.37 | -22.19 | +50.70 | 99.23 | **-48.53** | -62,991.95 |
| `SGUR02` | Gurugram | 56 | 1,308 | 23.36 | 46.59 | -23.24 | +49.36 | 98.47 | **-49.11** | -64,234.84 |
| `SGUR03` | Gurugram | 56 | 1,322 | 23.61 | 48.64 | -25.04 | +47.28 | 97.43 | **-50.14** | -66,291.66 |
| `SGUR01` | Gurugram | 56 | 1,340 | 23.93 | 50.23 | -26.30 | +45.79 | 96.12 | **-50.33** | -67,436.82 |
| `SHYD01` | Hyderabad | 56 | 1,263 | 22.55 | 46.31 | -23.75 | +49.67 | 101.98 | **-52.31** | -66,070.15 |
| `SGUR00` | Gurugram | 56 | 1,269 | 22.66 | 47.55 | -24.89 | +48.37 | 101.50 | **-53.13** | -67,416.63 |
| `SHYD00` | Hyderabad | 56 | 1,260 | 22.50 | 47.52 | -25.02 | +48.40 | 102.22 | **-53.82** | -67,813.49 |
| `SHYD02` | Hyderabad | 56 | 1,240 | 22.14 | 46.16 | -24.02 | +49.82 | 103.87 | **-54.05** | -67,020.58 |

---

## 4. Weekly Night Orders & Contribution per Order (Weeks 9–16)

| Week | Dates (IST) | Store-Nights | Night Orders | Orders / Store-Night | AOV (Rs) | Contrib Before Store / Order | Store Cost / Order | Contrib After Store / Order | Total Night Contribution (Rs) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Week 9 | 2026-09-28 to 2026-10-04 | 112 | 3,946 | 35.23 | 468.94 | +46.32 | 65.28 | **-18.96** | -74,807.40 |
| Week 10 | 2026-10-05 to 2026-10-11 | 112 | 3,766 | 33.62 | 480.76 | +49.31 | 68.40 | **-19.09** | -71,907.15 |
| Week 11 | 2026-10-12 to 2026-10-18 | 112 | 3,791 | 33.85 | 473.86 | +48.53 | 67.95 | **-19.42** | -73,619.05 |
| Week 12 | 2026-10-19 to 2026-10-25 | 112 | 3,560 | 31.79 | 473.79 | +48.54 | 72.36 | **-23.82** | -84,807.77 |
| Week 13 | 2026-10-26 to 2026-11-01 | 112 | 3,538 | 31.59 | 475.65 | +49.09 | 72.81 | **-23.72** | -83,929.26 |
| Week 14 | 2026-11-02 to 2026-11-08 | 112 | 3,637 | 32.47 | 477.81 | +49.42 | 70.83 | **-21.40** | -77,843.32 |
| Week 15 | 2026-11-09 to 2026-11-15 | 112 | 3,567 | 31.85 | 472.87 | +48.62 | 72.22 | **-23.60** | -84,179.62 |
| Week 16 | 2026-11-16 to 2026-11-22 | 112 | 3,538 | 31.59 | 477.31 | +50.08 | 72.81 | **-22.73** | -80,419.86 |

---

## 5. Robustness: Break-Even Levers, Refunds & Unavoidable Store Cost

Full sensitivity curves and static charts are saved in `notebooks/robustness.ipynb`.

### 5a. Single-Parameter Values That Make Night Contribution = Rs 0 (Primary 0%-Refund Basis)

Overall baseline: store cost = Rs 2,300.00/store-night, gross margin = 22.0%, actual average night rider cost = Rs 58.00/order.

| Scope | Base Contrib / Order | Break-Even Store Cost / Night (% Chg) | Break-Even Gross Margin (% / pp Chg) | Break-Even Rider Cost / Order (% Chg) |
|---|---:|---:|---:|---:|
| **All Cities** | **-21.52** | Rs 1,595.19 (-30.6%) | 26.64% (+4.64 pp) | Rs 36.48 (-37.1%) |
| Bengaluru | -1.77 | Rs 2,220.47 (-3.5%) | 22.38% (+0.38 pp) | Rs 56.23 (-3.1%) |
| Gurugram | -50.65 | Rs 1,115.27 (-51.5%) | 33.00% (+11.00 pp) | Rs 7.35 (-87.3%) |
| Hyderabad | -52.14 | Rs 1,121.89 (-51.2%) | 33.16% (+11.16 pp) | Rs 5.86 (-89.9%) |
| Mumbai | -9.41 | Rs 1,923.12 (-16.4%) | 24.04% (+2.04 pp) | Rs 48.59 (-16.2%) |

### 5b. Refund Treatments & Avoidable vs Unavoidable (Fixed) Store Cost

| Scope | Refund / Order | After Store (0% Ref) | After Store (22% Ref) | After Store (100% Ref) | Before Store / Fixed (0% Ref) | Before Store / Fixed (22% Ref) | Before Store / Fixed (100% Ref) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **All Cities** | Rs 12.92 | **-21.52** | -24.36 | -34.44 | **+48.71** | +45.87 | +35.79 |
| Bengaluru | Rs 13.29 | -1.77 | -4.69 | -15.06 | +49.39 | +46.47 | +36.11 |
| Gurugram | Rs 12.88 | -50.65 | -53.49 | -63.53 | +47.68 | +44.85 | +34.81 |
| Hyderabad | Rs 11.50 | -52.14 | -54.67 | -63.64 | +49.65 | +47.12 | +38.16 |
| Mumbai | Rs 13.32 | -9.41 | -12.34 | -22.73 | +48.01 | +45.08 | +34.69 |

**Total Rs across all 29,343 night orders (All Cities):**
- Avoidable store cost (after store): 0% refunds = **-Rs 631,513.43**, 22% refunds = **-Rs 714,893.05**, 100% refunds = **-Rs 1,010,511.71**.
- Unavoidable / fixed store cost (before store): 0% refunds = **+Rs 1,429,286.57**, 22% refunds = **+Rs 1,345,906.95**, 100% refunds = **+Rs 1,050,288.29**.

---

## 6. Counterfactual Estimate: If the Rs 25 Night Fee Applied to Everyone

> **Labelled Estimate (Not Observed):** During the 8-week experiment, half of assigned users paid Rs 0 and half (control) paid Rs 25. Below we estimate night economics if **all 42,000 assigned users** faced the Rs 25 fee, by applying each city's control-group night orders per user and control-group pre-store margin per order to all assigned users in that city, against the unchanged store-night cost (Rs 2,060,800.00). Overall estimated contribution improves from **-Rs 21.52/order** (-Rs 631,513.43) to **-Rs 13.48/order** (-Rs 368,028.92).

| City | Assigned Users | Control Orders / User | Control Avg Fee | Control Pre-Store Margin / Order | Est. Night Orders | Est. Orders / Store-Night | Break-Even Orders / SN (at Rs 25) | Est. Contrib / Order | Est. Total Contrib (Rs) | Actual Contrib / Order |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Bengaluru | 14,374 | 0.6646 | Rs 25.00 | +61.83 | 9,552.4 | 42.64 | 37.20 | +7.90 | +75,430.20 | -1.77 |
| Mumbai | 12,641 | 0.6503 | Rs 25.00 | +61.93 | 8,220.5 | 36.70 | 37.14 | -0.74 | -6,085.75 | -9.41 |
| Hyderabad | 7,458 | 0.6449 | Rs 25.00 | +63.28 | 4,809.4 | 21.47 | 36.35 | -43.85 | -210,871.10 | -52.14 |
| Gurugram | 7,527 | 0.6280 | Rs 25.00 | +61.08 | 4,726.7 | 21.10 | 37.66 | -47.92 | -226,502.28 | -50.65 |
| **All Cities** | 42,000 | 0.6501 | Rs 25.00 | +61.99 | 27,309.0 | 30.48 | 37.11 | **-13.48** | **-368,028.92** | -21.52 |

**Assumptions behind the Rs 25 universal-fee estimate:**
1. **No interference / SUTVA:** Removing free delivery from the treatment half does not change control-group demand (no shared-rider congestion relief or word-of-mouth spillover).
2. **Stable basket & cost mix:** Under a universal Rs 25 fee, average order value, discounts, hourly rider cost mix, and packaging cost match the observed control group in each city.
3. **Unchanged store footprint:** All 16 night-enabled stores remain open for all 56 nights (896 store-nights × Rs 2,300 = Rs 2,060,800).
4. **Same 8-week demand horizon:** Post-launch demand per user reflects the observed 8-week period and ignores any longer-run habit decay or churn after fee reintroduction.
5. **Primary margin basis:** Refunds and cancellations are excluded (Rs 0 cost), matching the primary waterfall.

---

## 7. Limitation: Night vs Day Cancellation Rates (Assumed Rs 0 Cost)

Post-launch cancellation rate (`cancelled / (delivered + cancelled)`) is higher at night (**4.10%**) than during the day (**2.49%**). Because the supplied unit-economics formula assigns **Rs 0 cost** to cancelled orders, any unmeasured dispatch, rider-wait, or customer-support cost on cancellations would disproportionately penalize night orders — meaning the primary figures above may slightly **flatter** night margin.

| Scope | Period | Delivered Orders | Cancelled Orders | Total Placed | Cancellation Rate (%) |
|---|---|---:|---:|---:|---:|
| **All Cities** | Night | 29,343 | 1,253 | 30,596 | **4.10%** |
| **All Cities** | Day | 144,383 | 3,684 | 148,067 | **2.49%** |
| Bengaluru | Night | 10,070 | 448 | 10,518 | 4.26% |
| Bengaluru | Day | 48,679 | 1,203 | 49,882 | 2.41% |
| Gurugram | Night | 5,239 | 230 | 5,469 | 4.21% |
| Gurugram | Day | 25,770 | 646 | 26,416 | 2.45% |
| Hyderabad | Night | 5,061 | 196 | 5,257 | 3.73% |
| Hyderabad | Day | 25,581 | 734 | 26,315 | 2.79% |
| Mumbai | Night | 8,973 | 379 | 9,352 | 4.05% |
| Mumbai | Day | 44,353 | 1,101 | 45,454 | 2.42% |
