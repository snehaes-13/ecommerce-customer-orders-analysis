-- ============================================================
-- E-commerce Customer and Orders Analysis -- SQL queries
-- ============================================================
-- Dialect: PostgreSQL (also runs in DuckDB with no changes;
-- SQLite needs DATE_TRUNC replaced, see note in Query 1).
--
-- Assumed tables (loaded from data/customers.csv and
-- data/orders.csv after the cleaning steps in
-- src/eda_analysis.py):
--
--   customers(customer_id, signup_date, city, region,
--             segment, acquisition_channel)
--   orders(order_id, customer_id, order_date, product,
--          category, quantity, unit_price, discount,
--          order_value, payment_method, order_status)
--
-- Revenue convention used throughout: Completed orders only.
-- Cancelled / Returned orders are excluded from revenue and
-- analysed separately in Query 8.
-- ============================================================


-- ------------------------------------------------------------
-- Query 1: Monthly revenue trend
-- Business question: How are revenue, order volume and average
-- order value trending month by month? (Seasonality check.)
-- SQLite note: replace DATE_TRUNC('month', order_date) with
-- DATE(order_date, 'start of month').
-- ------------------------------------------------------------
SELECT
    DATE_TRUNC('month', order_date)::DATE AS order_month,
    COUNT(*)                              AS completed_orders,
    COUNT(DISTINCT customer_id)           AS active_customers,
    ROUND(SUM(order_value), 2)            AS revenue,
    ROUND(AVG(order_value), 2)            AS avg_order_value
FROM orders
WHERE order_status = 'Completed'
GROUP BY DATE_TRUNC('month', order_date)
ORDER BY order_month;


-- ------------------------------------------------------------
-- Query 2: Repeat purchase behaviour
-- Business question: What share of buyers purchase more than
-- once, and how much revenue do repeat buyers drive?
-- ------------------------------------------------------------
WITH customer_orders AS (
    SELECT
        customer_id,
        COUNT(*)         AS completed_orders,
        SUM(order_value) AS total_spend
    FROM orders
    WHERE order_status = 'Completed'
    GROUP BY customer_id
)
SELECT
    CASE WHEN completed_orders >= 2 THEN 'Repeat buyer'
         ELSE 'One-time buyer' END          AS buyer_type,
    COUNT(*)                                AS customers,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2)
                                            AS pct_of_buyers,
    ROUND(SUM(total_spend), 2)              AS revenue,
    ROUND(100.0 * SUM(total_spend)
          / SUM(SUM(total_spend)) OVER (), 2)
                                            AS pct_of_revenue,
    ROUND(AVG(completed_orders), 2)         AS avg_orders_per_customer
FROM customer_orders
GROUP BY buyer_type
ORDER BY revenue DESC;


-- ------------------------------------------------------------
-- Query 3: Top 10 customers by total spend
-- Business question: Who are our most valuable customers, and
-- how recently / frequently do they buy?
-- ------------------------------------------------------------
SELECT
    c.customer_id,
    c.segment,
    c.city,
    c.acquisition_channel,
    COUNT(o.order_id)              AS completed_orders,
    ROUND(SUM(o.order_value), 2)   AS total_spend,
    ROUND(AVG(o.order_value), 2)   AS avg_order_value,
    MIN(o.order_date)              AS first_order_date,
    MAX(o.order_date)              AS last_order_date
FROM customers c
JOIN orders o
  ON o.customer_id = c.customer_id
WHERE o.order_status = 'Completed'
GROUP BY c.customer_id, c.segment, c.city, c.acquisition_channel
ORDER BY total_spend DESC
LIMIT 10;


-- ------------------------------------------------------------
-- Query 4: Top products and categories by revenue
-- Business question: Which products and categories generate
-- the most revenue and units sold?
-- ------------------------------------------------------------
SELECT
    category,
    product,
    COUNT(*)                       AS completed_orders,
    SUM(quantity)                  AS units_sold,
    ROUND(SUM(order_value), 2)     AS revenue,
    ROUND(AVG(order_value), 2)     AS avg_order_value,
    ROUND(AVG(discount) * 100, 2)  AS avg_discount_pct
FROM orders
WHERE order_status = 'Completed'
GROUP BY category, product
ORDER BY revenue DESC
LIMIT 10;

-- Category roll-up of the same question:
SELECT
    category,
    COUNT(*)                      AS completed_orders,
    SUM(quantity)                 AS units_sold,
    ROUND(SUM(order_value), 2)    AS revenue,
    ROUND(100.0 * SUM(order_value)
          / SUM(SUM(order_value)) OVER (), 2) AS pct_of_revenue
FROM orders
WHERE order_status = 'Completed'
GROUP BY category
ORDER BY revenue DESC;


-- ------------------------------------------------------------
-- Query 5: Customer lifetime value (CLV) by segment
-- Business question: What is a customer worth over the
-- observed period, and how does it differ by segment and
-- acquisition channel? CLV here = total completed spend per
-- customer (historical CLV, not a predictive model).
-- ------------------------------------------------------------
WITH customer_value AS (
    SELECT
        o.customer_id,
        COUNT(*)         AS completed_orders,
        SUM(o.order_value) AS lifetime_value
    FROM orders o
    WHERE o.order_status = 'Completed'
    GROUP BY o.customer_id
)
SELECT
    c.segment,
    c.acquisition_channel,
    COUNT(*)                                AS buyers,
    ROUND(AVG(cv.completed_orders), 2)      AS avg_orders_per_buyer,
    ROUND(AVG(cv.lifetime_value), 2)        AS avg_clv,
    ROUND(SUM(cv.lifetime_value), 2)        AS total_revenue
FROM customers c
JOIN customer_value cv
  ON cv.customer_id = c.customer_id
GROUP BY c.segment, c.acquisition_channel
ORDER BY avg_clv DESC;


-- ------------------------------------------------------------
-- Query 6 (window function): Top product per category
-- Business question: What is the #1 revenue product inside
-- each category? ROW_NUMBER() ranks products within category.
-- ------------------------------------------------------------
WITH product_revenue AS (
    SELECT
        category,
        product,
        COUNT(*)           AS completed_orders,
        SUM(order_value)   AS revenue
    FROM orders
    WHERE order_status = 'Completed'
    GROUP BY category, product
),
ranked AS (
    SELECT
        category,
        product,
        completed_orders,
        ROUND(revenue, 2) AS revenue,
        ROW_NUMBER() OVER (
            PARTITION BY category
            ORDER BY revenue DESC
        ) AS rank_in_category
    FROM product_revenue
)
SELECT category, product, completed_orders, revenue
FROM ranked
WHERE rank_in_category = 1
ORDER BY revenue DESC;


-- ------------------------------------------------------------
-- Query 7 (window functions): Running total and
-- month-over-month growth
-- Business question: How fast is revenue growing, and what is
-- the cumulative revenue to date? LAG() compares each month
-- with the previous month; SUM() OVER (...) is a running total.
-- ------------------------------------------------------------
WITH monthly AS (
    SELECT
        DATE_TRUNC('month', order_date)::DATE AS order_month,
        COUNT(*)                              AS completed_orders,
        SUM(order_value)                      AS revenue
    FROM orders
    WHERE order_status = 'Completed'
    GROUP BY DATE_TRUNC('month', order_date)
)
SELECT
    order_month,
    completed_orders,
    ROUND(revenue, 2) AS revenue,
    ROUND(
        SUM(revenue) OVER (ORDER BY order_month), 2
    ) AS cumulative_revenue,
    ROUND(
        100.0 * (revenue - LAG(revenue) OVER (ORDER BY order_month))
        / LAG(revenue) OVER (ORDER BY order_month), 2
    ) AS mom_revenue_growth_pct
FROM monthly
ORDER BY order_month;


-- ------------------------------------------------------------
-- Query 8: Cancellation and return rates by payment method
-- Business question: Where do we lose orders? In particular,
-- does Cash on Delivery cancel more than prepaid methods?
-- ------------------------------------------------------------
SELECT
    payment_method,
    COUNT(*) AS total_orders,
    SUM(CASE WHEN order_status = 'Cancelled' THEN 1 ELSE 0 END)
        AS cancelled_orders,
    ROUND(100.0 * AVG(CASE WHEN order_status = 'Cancelled'
                           THEN 1 ELSE 0 END), 2)
        AS cancellation_rate_pct,
    SUM(CASE WHEN order_status = 'Returned' THEN 1 ELSE 0 END)
        AS returned_orders,
    ROUND(100.0 * AVG(CASE WHEN order_status = 'Returned'
                           THEN 1 ELSE 0 END), 2)
        AS return_rate_pct
FROM orders
GROUP BY payment_method
ORDER BY cancellation_rate_pct DESC;


-- ------------------------------------------------------------
-- Query 9 (window function): Customer spend ranking within
-- segment (DENSE_RANK) -- top 3 customers per segment.
-- Business question: Who are the standout customers inside
-- each segment, not just overall?
-- ------------------------------------------------------------
WITH customer_spend AS (
    SELECT
        c.segment,
        c.customer_id,
        COUNT(*)           AS completed_orders,
        SUM(o.order_value) AS total_spend
    FROM customers c
    JOIN orders o
      ON o.customer_id = c.customer_id
    WHERE o.order_status = 'Completed'
    GROUP BY c.segment, c.customer_id
),
ranked AS (
    SELECT
        segment,
        customer_id,
        completed_orders,
        ROUND(total_spend, 2) AS total_spend,
        DENSE_RANK() OVER (
            PARTITION BY segment
            ORDER BY total_spend DESC
        ) AS spend_rank_in_segment
    FROM customer_spend
)
SELECT segment, spend_rank_in_segment, customer_id,
       completed_orders, total_spend
FROM ranked
WHERE spend_rank_in_segment <= 3
ORDER BY segment, spend_rank_in_segment;
