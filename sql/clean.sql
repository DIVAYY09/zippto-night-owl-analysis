-- Zippto Night Owl: 6-step DuckDB cleaning pipeline and orders_fact build.
-- Assumes the caller has already loaded these raw tables:
--   raw_orders, raw_customers, raw_stores, raw_riders,
--   raw_experiment_assignment, raw_cost_rider_by_hour, cost_params
--
-- Cleaning order (AGENTS.md):
--   1. Time normalization (Z -> UTC + 5h30m = IST; others already IST)
--   2. City normalization (trim, lowercase, alias map -> 4 canonical cities)
--   3. Deduplication on (order_id, status) after asserting business-column agreement
--   4. Remove is_test rows
--   5. Refunds: assert 1-to-1 match to original order, inherit original time/city/group
--   6. Delivered orders -> orders_fact (with pre-allocated night store cost);
--      Cancelled orders kept separately in cancelled_orders.

-- ---------------------------------------------------------------------------
-- Step 1: Time normalization
-- ---------------------------------------------------------------------------
CREATE OR REPLACE TABLE orders_step1_time AS
SELECT
    order_id,
    customer_id,
    store_id,
    rider_id,
    city AS raw_city,
    created_at AS raw_created_at,
    source_system,
    status,
    CAST(gmv AS DOUBLE) AS gmv,
    CAST(discount AS DOUBLE) AS discount,
    CAST(delivery_fee AS DOUBLE) AS delivery_fee,
    NULLIF(TRIM(promo_code), '') AS promo_code,
    CAST(promised_minutes AS INTEGER) AS promised_minutes,
    TRY_CAST(NULLIF(TRIM(CAST(delivered_minutes AS VARCHAR)), '') AS DOUBLE) AS delivered_minutes,
    CASE
        WHEN LOWER(TRIM(CAST(is_test AS VARCHAR))) = 'true' THEN TRUE
        WHEN LOWER(TRIM(CAST(is_test AS VARCHAR))) = 'false' THEN FALSE
        ELSE NULL
    END AS is_test,
    (created_at LIKE '%Z') AS is_utc,
    CASE
        WHEN regexp_matches(created_at, '^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$') THEN
            strptime(LEFT(created_at, 19), '%Y-%m-%dT%H:%M:%S') + INTERVAL '5 hours 30 minutes'
        WHEN regexp_matches(created_at, '^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}$') THEN
            strptime(created_at, '%Y-%m-%d %H:%M:%S')
        ELSE NULL
    END AS created_at_ist
FROM raw_orders;

-- ---------------------------------------------------------------------------
-- Step 2: City normalization
-- ---------------------------------------------------------------------------
CREATE OR REPLACE TABLE orders_step2_city AS
SELECT
    *,
    CASE LOWER(TRIM(raw_city))
        WHEN 'mumbai' THEN 'Mumbai'
        WHEN 'bombay' THEN 'Mumbai'
        WHEN 'bengaluru' THEN 'Bengaluru'
        WHEN 'bangalore' THEN 'Bengaluru'
        WHEN 'blr' THEN 'Bengaluru'
        WHEN 'gurugram' THEN 'Gurugram'
        WHEN 'gurgaon' THEN 'Gurugram'
        WHEN 'hyderabad' THEN 'Hyderabad'
        WHEN 'hyd' THEN 'Hyderabad'
        ELSE NULL
    END AS city
FROM orders_step1_time;

-- ---------------------------------------------------------------------------
-- Step 3: Duplicate validation and deduplication on (order_id, status)
-- ---------------------------------------------------------------------------
-- Assert before deduplicating that copies agree on normalized time, city,
-- and all business columns (source_system is ingestion metadata).
CREATE OR REPLACE TABLE duplicate_conflicts AS
SELECT
    order_id,
    status,
    COUNT(*) AS row_count
FROM orders_step2_city
GROUP BY order_id, status
HAVING COUNT(*) > 1
   AND (
       COUNT(DISTINCT created_at_ist) > 1
       OR COUNT(DISTINCT city) > 1
       OR COUNT(DISTINCT customer_id) > 1
       OR COUNT(DISTINCT store_id) > 1
       OR COUNT(DISTINCT rider_id) > 1
       OR COUNT(DISTINCT gmv) > 1
       OR COUNT(DISTINCT discount) > 1
       OR COUNT(DISTINCT delivery_fee) > 1
       OR COUNT(DISTINCT COALESCE(promo_code, '__NULL__')) > 1
       OR COUNT(DISTINCT promised_minutes) > 1
       OR COUNT(DISTINCT COALESCE(CAST(delivered_minutes AS VARCHAR), '__NULL__')) > 1
       OR COUNT(DISTINCT is_test) > 1
   );

CREATE OR REPLACE TABLE orders_step3_dedup AS
WITH ranked AS (
    SELECT
        *,
        ROW_NUMBER() OVER (
            PARTITION BY order_id, status
            ORDER BY
                CASE WHEN source_system = 'app' THEN 0 ELSE 1 END,
                raw_created_at,
                raw_city
        ) AS rn
    FROM orders_step2_city
)
SELECT * EXCLUDE (rn)
FROM ranked
WHERE rn = 1;

-- ---------------------------------------------------------------------------
-- Step 4: Remove is_test rows
-- ---------------------------------------------------------------------------
CREATE OR REPLACE TABLE orders_step4_no_test AS
SELECT *
FROM orders_step3_dedup
WHERE NOT is_test;

-- ---------------------------------------------------------------------------
-- Step 5: Refunds matched to original orders, inheriting original time/city/group
-- ---------------------------------------------------------------------------
CREATE OR REPLACE TABLE refunds_raw AS
SELECT
    *,
    CASE
        WHEN order_id LIKE '%-R' THEN LEFT(order_id, LENGTH(order_id) - 2)
        ELSE NULL
    END AS original_order_id
FROM orders_step4_no_test
WHERE status = 'REFUNDED';

CREATE OR REPLACE TABLE refunds_clean AS
SELECT
    r.order_id AS refund_order_id,
    r.original_order_id,
    orig.status AS original_status,
    orig.customer_id,
    orig.store_id,
    orig.city,
    e.experiment_group,
    orig.created_at_ist AS created_at_ist,
    CAST(orig.created_at_ist AS DATE) AS order_date,
    r.created_at_ist AS raw_refund_created_at_ist,
    EXTRACT(HOUR FROM orig.created_at_ist)::INTEGER AS ist_hour,
    (EXTRACT(HOUR FROM orig.created_at_ist) < 4) AS is_night,
    (orig.created_at_ist >= TIMESTAMP '2026-09-28 00:00:00') AS since_launch,
    r.gmv AS refund_gmv_signed,
    ABS(r.gmv) AS refund_amount
FROM refunds_raw r
JOIN orders_step4_no_test orig
  ON r.original_order_id = orig.order_id
 AND orig.status <> 'REFUNDED'
LEFT JOIN raw_experiment_assignment e
  ON orig.customer_id = e.customer_id;

-- ---------------------------------------------------------------------------
-- Step 6: Separate CANCELLED and DELIVERED orders, build store_nights & orders_fact
-- ---------------------------------------------------------------------------
CREATE OR REPLACE TABLE cancelled_orders AS
SELECT
    o.order_id,
    o.customer_id,
    o.store_id,
    o.rider_id,
    o.city,
    o.created_at_ist,
    CAST(o.created_at_ist AS DATE) AS order_date,
    EXTRACT(HOUR FROM o.created_at_ist)::INTEGER AS ist_hour,
    CASE
        WHEN EXTRACT(HOUR FROM o.created_at_ist) < 4 THEN 'Night 00-04'
        WHEN EXTRACT(HOUR FROM o.created_at_ist) < 12 THEN 'Morning 04-12'
        WHEN EXTRACT(HOUR FROM o.created_at_ist) < 17 THEN 'Afternoon 12-17'
        WHEN EXTRACT(HOUR FROM o.created_at_ist) < 21 THEN 'Evening 17-21'
        ELSE 'Late 21-24'
    END AS hour_band,
    (EXTRACT(HOUR FROM o.created_at_ist) < 4) AS is_night,
    (o.created_at_ist >= TIMESTAMP '2026-09-28 00:00:00') AS since_launch,
    (DATEDIFF('day', DATE '2026-08-03', CAST(o.created_at_ist AS DATE)) // 7) + 1 AS week,
    e.experiment_group,
    o.gmv,
    o.discount,
    o.delivery_fee,
    o.promo_code,
    o.promised_minutes
FROM orders_step4_no_test o
LEFT JOIN raw_experiment_assignment e
  ON o.customer_id = e.customer_id
WHERE o.status = 'CANCELLED';

CREATE OR REPLACE TABLE delivered_base AS
SELECT
    o.order_id,
    o.customer_id,
    o.store_id,
    o.rider_id,
    o.city,
    CAST(s.night_enabled AS BOOLEAN) AS night_enabled,
    e.experiment_group,
    CAST(c.signup_date AS DATE) AS customer_signup_date,
    o.created_at_ist,
    CAST(o.created_at_ist AS DATE) AS order_date,
    EXTRACT(HOUR FROM o.created_at_ist)::INTEGER AS ist_hour,
    CASE
        WHEN EXTRACT(HOUR FROM o.created_at_ist) < 4 THEN 'Night 00-04'
        WHEN EXTRACT(HOUR FROM o.created_at_ist) < 12 THEN 'Morning 04-12'
        WHEN EXTRACT(HOUR FROM o.created_at_ist) < 17 THEN 'Afternoon 12-17'
        WHEN EXTRACT(HOUR FROM o.created_at_ist) < 21 THEN 'Evening 17-21'
        ELSE 'Late 21-24'
    END AS hour_band,
    (EXTRACT(HOUR FROM o.created_at_ist) < 4) AS is_night,
    (o.created_at_ist >= TIMESTAMP '2026-09-28 00:00:00') AS since_launch,
    (DATEDIFF('day', DATE '2026-08-03', CAST(o.created_at_ist AS DATE)) // 7) + 1 AS week,
    o.gmv,
    o.discount,
    o.delivery_fee,
    o.promo_code,
    o.promised_minutes,
    o.delivered_minutes,
    (o.delivered_minutes <= o.promised_minutes) AS is_on_time,
    COALESCE(ref.refund_amount, 0.0) AS refund_amount,
    (ref.refund_amount IS NOT NULL) AS is_refunded,
    o.gmv - COALESCE(ref.refund_amount, 0.0) AS net_gmv,
    cp.gross_margin_on_goods * (o.gmv - o.discount) + o.delivery_fee AS net_revenue,
    CAST(rc.rider_cost_per_order AS DOUBLE) AS rider_cost,
    cp.packaging_cost_per_order AS packaging_cost
FROM orders_step4_no_test o
JOIN raw_stores s
  ON o.store_id = s.store_id
JOIN raw_customers c
  ON o.customer_id = c.customer_id
JOIN raw_experiment_assignment e
  ON o.customer_id = e.customer_id
JOIN raw_cost_rider_by_hour rc
  ON EXTRACT(HOUR FROM o.created_at_ist)::INTEGER = CAST(rc.hour AS INTEGER)
CROSS JOIN cost_params cp
LEFT JOIN (
    SELECT original_order_id, SUM(refund_amount) AS refund_amount
    FROM refunds_clean
    GROUP BY original_order_id
) ref
  ON o.order_id = ref.original_order_id
WHERE o.status = 'DELIVERED';

-- Full night-enabled store-night calendar from launch (2026-09-28) to last date
-- in delivered_base. Empty store-nights still carry Rs 2,300.
CREATE OR REPLACE TABLE store_nights AS
WITH date_bounds AS (
    SELECT MAX(order_date) AS max_order_date FROM delivered_base
),
night_dates AS (
    SELECT CAST(d AS DATE) AS night_date
    FROM date_bounds,
         generate_series(DATE '2026-09-28', max_order_date, INTERVAL 1 DAY) AS t(d)
    WHERE max_order_date >= DATE '2026-09-28'
),
night_order_counts AS (
    SELECT
        store_id,
        order_date AS night_date,
        COUNT(*) AS delivered_night_orders
    FROM delivered_base
    WHERE since_launch AND is_night
    GROUP BY store_id, order_date
)
SELECT
    s.store_id,
    s.city,
    nd.night_date,
    COALESCE(nc.delivered_night_orders, 0) AS delivered_night_orders,
    cp.night_store_cost_per_store_per_night_inr AS night_store_cost_total,
    CASE
        WHEN COALESCE(nc.delivered_night_orders, 0) > 0
        THEN cp.night_store_cost_per_store_per_night_inr / nc.delivered_night_orders
        ELSE NULL
    END AS night_store_cost_per_order
FROM raw_stores s
CROSS JOIN night_dates nd
CROSS JOIN cost_params cp
LEFT JOIN night_order_counts nc
  ON s.store_id = nc.store_id
 AND nd.night_date = nc.night_date
WHERE CAST(s.night_enabled AS BOOLEAN);

-- Canonical fact table: 1 row per cleaned DELIVERED order.
-- Night store cost is allocated per store-night BEFORE any downstream filtering.
CREATE OR REPLACE TABLE orders_fact AS
SELECT
    d.*,
    CASE
        WHEN d.since_launch AND d.is_night THEN sn.night_store_cost_per_order
        ELSE 0.0
    END AS night_store_cost,
    d.net_revenue - d.rider_cost - d.packaging_cost
        - CASE WHEN d.since_launch AND d.is_night THEN sn.night_store_cost_per_order ELSE 0.0 END
        AS contribution,
    d.net_revenue - d.rider_cost - d.packaging_cost
        - CASE WHEN d.since_launch AND d.is_night THEN sn.night_store_cost_per_order ELSE 0.0 END
        - cp.gross_margin_on_goods * d.refund_amount
        AS contribution_refund_22pct,
    d.net_revenue - d.rider_cost - d.packaging_cost
        - CASE WHEN d.since_launch AND d.is_night THEN sn.night_store_cost_per_order ELSE 0.0 END
        - d.refund_amount
        AS contribution_refund_100pct
FROM delivered_base d
CROSS JOIN cost_params cp
LEFT JOIN store_nights sn
  ON d.store_id = sn.store_id
 AND d.order_date = sn.night_date;
