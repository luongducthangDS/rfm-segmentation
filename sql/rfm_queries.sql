-- =============================================================
-- PROJECT 02 · E-commerce RFM Segmentation
-- Dataset: UCI Online Retail (541,909 rows, Dec 2010 – Dec 2011)
-- Load CSV/XLSX vào bảng `retail` trước khi chạy.
-- =============================================================

-- ─── TABLE SCHEMA ─────────────────────────────────────────────
-- CREATE TABLE retail (
--   invoice_no   TEXT,
--   stock_code   TEXT,
--   description  TEXT,
--   quantity     INTEGER,
--   invoice_date TIMESTAMP,
--   unit_price   REAL,
--   customer_id  TEXT,
--   country      TEXT
-- );


-- ─── 1. DATA QUALITY CHECK ────────────────────────────────────
SELECT
  COUNT(*)                                          AS total_rows,
  COUNT(DISTINCT customer_id)                       AS total_customers,
  COUNT(CASE WHEN customer_id IS NULL THEN 1 END)  AS missing_customer_id,
  COUNT(CASE WHEN quantity     < 0    THEN 1 END)  AS returns,
  COUNT(CASE WHEN unit_price  <= 0    THEN 1 END)  AS zero_price,
  COUNT(CASE WHEN invoice_no LIKE 'C%' THEN 1 END) AS cancellations
FROM retail;


-- ─── 2. CLEAN VIEW (loại bỏ returns, cancellations, nulls) ────
CREATE OR REPLACE VIEW retail_clean AS
SELECT
  invoice_no,
  stock_code,
  description,
  quantity,
  invoice_date,
  unit_price,
  customer_id,
  country,
  quantity * unit_price AS revenue
FROM retail
WHERE customer_id IS NOT NULL
  AND quantity     > 0
  AND unit_price   > 0
  AND invoice_no NOT LIKE 'C%';


-- ─── 3. OVERVIEW KPIs (sau khi clean) ─────────────────────────
SELECT
  COUNT(DISTINCT invoice_no)                        AS total_orders,
  COUNT(DISTINCT customer_id)                       AS total_customers,
  COUNT(DISTINCT stock_code)                        AS unique_products,
  ROUND(SUM(revenue), 2)                            AS total_revenue,
  ROUND(AVG(revenue), 2)                            AS avg_order_value,
  MIN(invoice_date)::DATE                           AS first_date,
  MAX(invoice_date)::DATE                           AS last_date
FROM retail_clean;


-- ─── 4. RFM CALCULATION ───────────────────────────────────────
-- Reference date: 1 ngày sau ngày giao dịch cuối cùng
WITH snapshot AS (
  SELECT MAX(invoice_date)::DATE + INTERVAL '1 day' AS ref_date
  FROM retail_clean
),
rfm_raw AS (
  SELECT
    r.customer_id,
    MAX(r.invoice_date)::DATE                                      AS last_purchase,
    (s.ref_date - MAX(r.invoice_date)::DATE)                       AS recency_days,
    COUNT(DISTINCT r.invoice_no)                                   AS frequency,
    ROUND(SUM(r.revenue), 2)                                       AS monetary
  FROM retail_clean r, snapshot s
  GROUP BY r.customer_id, s.ref_date
)
SELECT * FROM rfm_raw
ORDER BY monetary DESC;


-- ─── 5. RFM SCORING (1–5, higher = better) ───────────────────
WITH snapshot AS (
  SELECT MAX(invoice_date)::DATE + INTERVAL '1 day' AS ref_date
  FROM retail_clean
),
rfm_raw AS (
  SELECT
    r.customer_id,
    (s.ref_date - MAX(r.invoice_date)::DATE)  AS recency_days,
    COUNT(DISTINCT r.invoice_no)              AS frequency,
    ROUND(SUM(r.revenue), 2)                  AS monetary
  FROM retail_clean r, snapshot s
  GROUP BY r.customer_id, s.ref_date
),
rfm_scored AS (
  SELECT
    customer_id,
    recency_days,
    frequency,
    monetary,
    -- Recency: ít ngày = điểm cao
    NTILE(5) OVER (ORDER BY recency_days DESC) AS r_score,
    NTILE(5) OVER (ORDER BY frequency   ASC)  AS f_score,
    NTILE(5) OVER (ORDER BY monetary    ASC)  AS m_score
  FROM rfm_raw
)
SELECT
  *,
  ROUND((r_score + f_score + m_score) / 3.0, 2) AS rfm_avg,
  CONCAT(r_score, f_score, m_score)              AS rfm_cell
FROM rfm_scored;


-- ─── 6. CUSTOMER SEGMENTATION ────────────────────────────────
WITH snapshot AS (
  SELECT MAX(invoice_date)::DATE + INTERVAL '1 day' AS ref_date FROM retail_clean
),
rfm_raw AS (
  SELECT
    r.customer_id,
    (s.ref_date - MAX(r.invoice_date)::DATE) AS recency_days,
    COUNT(DISTINCT r.invoice_no)             AS frequency,
    ROUND(SUM(r.revenue), 2)                 AS monetary
  FROM retail_clean r, snapshot s
  GROUP BY r.customer_id, s.ref_date
),
rfm_scored AS (
  SELECT *,
    NTILE(5) OVER (ORDER BY recency_days DESC) AS r_score,
    NTILE(5) OVER (ORDER BY frequency   ASC)  AS f_score,
    NTILE(5) OVER (ORDER BY monetary    ASC)  AS m_score
  FROM rfm_raw
)
SELECT
  customer_id, recency_days, frequency, monetary,
  r_score, f_score, m_score,
  CASE
    WHEN r_score >= 4 AND f_score >= 4 AND m_score >= 4 THEN 'Champions'
    WHEN r_score >= 3 AND f_score >= 3                  THEN 'Loyal Customers'
    WHEN r_score >= 4 AND f_score <= 2                  THEN 'New Customers'
    WHEN r_score >= 3 AND f_score <= 2                  THEN 'Promising'
    WHEN r_score <= 2 AND f_score >= 3 AND m_score >= 3 THEN 'At Risk'
    WHEN r_score <= 2 AND f_score >= 4                  THEN 'Cant Lose Them'
    WHEN r_score <= 2 AND f_score <= 2 AND m_score >= 3 THEN 'Hibernating'
    ELSE                                                     'Lost'
  END AS segment
FROM rfm_scored;


-- ─── 7. SEGMENT SUMMARY ──────────────────────────────────────
WITH segments AS (
  -- (paste CTE từ query 6 vào đây hoặc tạo VIEW)
  SELECT 'placeholder' AS segment, 0 AS monetary -- replace with query 6
)
SELECT
  segment,
  COUNT(*)                              AS customers,
  ROUND(COUNT(*) * 100.0
    / SUM(COUNT(*)) OVER (), 1)         AS pct_customers,
  ROUND(AVG(monetary), 2)              AS avg_monetary,
  ROUND(SUM(monetary), 2)              AS total_revenue,
  ROUND(AVG(recency_days), 1)          AS avg_recency_days,
  ROUND(AVG(frequency), 1)             AS avg_frequency
FROM rfm_scored   -- thay bằng tên view/CTE của bạn
GROUP BY segment
ORDER BY total_revenue DESC;


-- ─── 8. COHORT ANALYSIS ───────────────────────────────────────
-- Cohort = tháng đầu tiên khách hàng mua hàng
WITH first_purchase AS (
  SELECT
    customer_id,
    DATE_TRUNC('month', MIN(invoice_date)) AS cohort_month
  FROM retail_clean
  GROUP BY customer_id
),
monthly_activity AS (
  SELECT
    r.customer_id,
    DATE_TRUNC('month', r.invoice_date) AS activity_month
  FROM retail_clean r
  GROUP BY r.customer_id, DATE_TRUNC('month', r.invoice_date)
),
cohort_data AS (
  SELECT
    fp.cohort_month,
    ma.activity_month,
    COUNT(DISTINCT ma.customer_id) AS active_customers,
    -- Số tháng kể từ cohort tháng đầu
    EXTRACT(YEAR  FROM AGE(ma.activity_month, fp.cohort_month)) * 12 +
    EXTRACT(MONTH FROM AGE(ma.activity_month, fp.cohort_month))       AS month_number
  FROM first_purchase fp
  JOIN monthly_activity ma USING (customer_id)
  GROUP BY 1, 2
),
cohort_size AS (
  SELECT cohort_month, COUNT(*) AS cohort_customers
  FROM first_purchase
  GROUP BY cohort_month
)
SELECT
  cd.cohort_month,
  cd.month_number,
  cd.active_customers,
  cs.cohort_customers,
  ROUND(cd.active_customers * 100.0 / cs.cohort_customers, 1) AS retention_rate
FROM cohort_data cd
JOIN cohort_size cs USING (cohort_month)
ORDER BY cd.cohort_month, cd.month_number;


-- ─── 9. TOP PRODUCTS BY REVENUE ──────────────────────────────
SELECT
  stock_code,
  MAX(description)                      AS description,
  COUNT(DISTINCT invoice_no)            AS orders,
  SUM(quantity)                         AS units_sold,
  ROUND(SUM(revenue), 2)                AS total_revenue,
  ROUND(AVG(unit_price), 2)             AS avg_price
FROM retail_clean
GROUP BY stock_code
ORDER BY total_revenue DESC
LIMIT 20;


-- ─── 10. REVENUE BY COUNTRY ──────────────────────────────────
SELECT
  country,
  COUNT(DISTINCT customer_id)           AS customers,
  COUNT(DISTINCT invoice_no)            AS orders,
  ROUND(SUM(revenue), 2)                AS total_revenue,
  ROUND(SUM(revenue)
    / SUM(SUM(revenue)) OVER () * 100, 2) AS revenue_share_pct
FROM retail_clean
GROUP BY country
ORDER BY total_revenue DESC
LIMIT 15;


-- ─── 11. MONTHLY REVENUE TREND ───────────────────────────────
SELECT
  DATE_TRUNC('month', invoice_date)::DATE AS month,
  COUNT(DISTINCT customer_id)             AS active_customers,
  COUNT(DISTINCT invoice_no)              AS orders,
  ROUND(SUM(revenue), 2)                  AS monthly_revenue,
  ROUND(AVG(revenue), 2)                  AS avg_order_value
FROM retail_clean
GROUP BY 1
ORDER BY 1;
