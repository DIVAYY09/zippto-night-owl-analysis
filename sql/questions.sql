-- Zippto Night Owl: SQL queries for the 12 business questions.
-- Each query is preceded by a `-- Q<n>: <label>` marker parsed by scripts/run_pipeline.py.

-- Q1: Delivered orders after cleaning (all 16 weeks)
SELECT COUNT(*) AS delivered_orders
FROM orders_fact;

-- Q2: Net GMV (GMV minus refunds) by city since launch, ranked
SELECT
    city,
    ROUND(SUM(gmv), 2) AS gross_gmv,
    ROUND(SUM(refund_amount), 2) AS refunded_gmv,
    ROUND(SUM(net_gmv), 2) AS net_gmv,
    RANK() OVER (ORDER BY SUM(net_gmv) DESC) AS city_rank
FROM orders_fact
WHERE since_launch
GROUP BY city
ORDER BY city_rank;

-- Q3: Share of orders since launch that are night orders (%)
SELECT
    SUM(CASE WHEN is_night THEN 1 ELSE 0 END) AS night_orders,
    COUNT(*) AS total_orders,
    ROUND(100.0 * SUM(CASE WHEN is_night THEN 1 ELSE 0 END) / COUNT(*), 2) AS night_share_pct
FROM orders_fact
WHERE since_launch;

-- Q4: Average order value (GMV) of night orders and day orders since launch
SELECT
    CASE WHEN is_night THEN 'Night' ELSE 'Day' END AS period,
    COUNT(*) AS orders,
    ROUND(SUM(gmv) / COUNT(*), 2) AS aov
FROM orders_fact
WHERE since_launch
GROUP BY period
ORDER BY period DESC;

-- Q5: On-time % (delivered <= promised minutes) for night and day orders since launch
SELECT
    CASE WHEN is_night THEN 'Night' ELSE 'Day' END AS period,
    ROUND(100.0 * AVG(CASE WHEN is_on_time THEN 1.0 ELSE 0.0 END), 2) AS on_time_pct
FROM orders_fact
WHERE since_launch
GROUP BY period
ORDER BY period DESC;

-- Q6: Contribution margin per order for night and day orders since launch (including empty store-nights)
WITH base AS (
    SELECT
        CASE WHEN is_night THEN 'Night' ELSE 'Day' END AS period,
        COUNT(*) AS orders,
        SUM(net_revenue - rider_cost - packaging_cost) AS contribution_before_store
    FROM orders_fact
    WHERE since_launch
    GROUP BY period
),
store_cost AS (
    SELECT COALESCE(SUM(night_store_cost_total), 0.0) AS total_night_store_cost
    FROM store_nights
)
SELECT
    b.period,
    b.orders,
    ROUND(
        (b.contribution_before_store - CASE WHEN b.period = 'Night' THEN s.total_night_store_cost ELSE 0.0 END)
        / b.orders,
        2
    ) AS contribution_per_order
FROM base b
CROSS JOIN store_cost s
ORDER BY b.period DESC;

-- Q7: City with the most negative contribution margin per night order
WITH city_orders AS (
    SELECT
        city,
        COUNT(*) AS night_orders,
        SUM(net_revenue - rider_cost - packaging_cost) AS contribution_before_store
    FROM orders_fact
    WHERE since_launch AND is_night
    GROUP BY city
),
city_store_cost AS (
    SELECT
        city,
        SUM(night_store_cost_total) AS total_night_store_cost
    FROM store_nights
    GROUP BY city
)
SELECT
    o.city,
    o.night_orders,
    ROUND((o.contribution_before_store - s.total_night_store_cost) / o.night_orders, 2) AS contribution_per_night_order
FROM city_orders o
JOIN city_store_cost s
  ON o.city = s.city
ORDER BY contribution_per_night_order ASC;

-- Q8: Night repeat rate (% of customers with 1+ night order since launch who placed 2+ night orders)
WITH per_customer AS (
    SELECT
        customer_id,
        COUNT(*) AS night_orders
    FROM orders_fact
    WHERE since_launch AND is_night
    GROUP BY customer_id
)
SELECT
    COUNT(*) AS night_customers,
    SUM(CASE WHEN night_orders >= 2 THEN 1 ELSE 0 END) AS repeat_customers,
    ROUND(100.0 * SUM(CASE WHEN night_orders >= 2 THEN 1 ELSE 0 END) / COUNT(*), 2) AS night_repeat_rate_pct
FROM per_customer;

-- Q9: Refund rate (refunded GMV as % of GMV) for night and day orders since launch
SELECT
    CASE WHEN is_night THEN 'Night' ELSE 'Day' END AS period,
    ROUND(SUM(refund_amount), 2) AS refunded_gmv,
    ROUND(SUM(gmv), 2) AS gross_gmv,
    ROUND(100.0 * SUM(refund_amount) / SUM(gmv), 2) AS refund_rate_pct
FROM orders_fact
WHERE since_launch
GROUP BY period
ORDER BY period DESC;

-- Q10: Duplicate order rows removed (across all statuses)
SELECT
    (SELECT COUNT(*) FROM orders_step2_city) - (SELECT COUNT(*) FROM orders_step3_dedup) AS duplicate_rows_removed;

-- Q11: Raw rows with timestamps stamped in UTC
SELECT COUNT(*) AS utc_raw_rows
FROM raw_orders
WHERE created_at LIKE '%Z';

-- Q12: Experiment night orders per assigned user (free_delivery vs control) and % lift
WITH user_night_orders AS (
    SELECT
        e.experiment_group,
        COUNT(DISTINCT e.customer_id) AS assigned_users,
        COUNT(o.order_id) AS night_orders,
        1.0 * COUNT(o.order_id) / COUNT(DISTINCT e.customer_id) AS night_orders_per_user
    FROM raw_experiment_assignment e
    LEFT JOIN orders_fact o
      ON e.customer_id = o.customer_id
     AND o.since_launch
     AND o.is_night
    GROUP BY e.experiment_group
)
SELECT
    MAX(CASE WHEN experiment_group = 'free_delivery' THEN assigned_users END) AS free_users,
    MAX(CASE WHEN experiment_group = 'control' THEN assigned_users END) AS control_users,
    ROUND(MAX(CASE WHEN experiment_group = 'free_delivery' THEN night_orders_per_user END), 4) AS free_night_orders_per_user,
    ROUND(MAX(CASE WHEN experiment_group = 'control' THEN night_orders_per_user END), 4) AS control_night_orders_per_user,
    ROUND(
        100.0 * (
            MAX(CASE WHEN experiment_group = 'free_delivery' THEN night_orders_per_user END)
            / MAX(CASE WHEN experiment_group = 'control' THEN night_orders_per_user END)
            - 1.0
        ),
        2
    ) AS lift_pct
FROM user_night_orders;
