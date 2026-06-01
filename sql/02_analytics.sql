-- 02_analytics.sql
-- Core analytical queries for the Consumer Credit-Card Transaction project.
-- Demonstrates CTEs, window functions, rolling aggregates and rule-based
-- anomaly detection in pure PostgreSQL. Each block is self-contained.

-- ============================================================
-- 1. PORTFOLIO KPIs  (the headline numbers for the dashboard)
-- ============================================================
SELECT
    count(*)                                   AS total_txns,
    count(DISTINCT cc_num)                     AS active_cards,
    round(sum(amt), 2)                         AS total_spend,
    round(avg(amt), 2)                         AS avg_ticket,
    sum(is_fraud)                              AS fraud_txns,
    round(100.0 * sum(is_fraud) / count(*), 3) AS fraud_rate_pct,
    round(sum(amt) FILTER (WHERE is_fraud = 1), 2) AS fraud_dollars
FROM transactions;

-- ============================================================
-- 2. MONTHLY SPEND TREND + month-over-month growth
--    (window LAG over an aggregated CTE)
-- ============================================================
WITH monthly AS (
    SELECT date_trunc('month', trans_datetime) AS month,
           sum(amt)                            AS spend,
           count(*)                            AS txns,
           sum(is_fraud)                       AS frauds
    FROM transactions
    GROUP BY 1
)
SELECT
    month,
    round(spend, 2)                                                   AS spend,
    txns,
    round(100.0 * frauds / txns, 3)                                   AS fraud_rate_pct,
    round(100.0 * (spend - lag(spend) OVER (ORDER BY month))
          / NULLIF(lag(spend) OVER (ORDER BY month), 0), 2)           AS mom_growth_pct
FROM monthly
ORDER BY month;

-- ============================================================
-- 3. MERCHANT-CATEGORY KPIs  (spend mix + risk ranking)
-- ============================================================
SELECT
    category,
    count(*)                                          AS txns,
    round(sum(amt), 2)                                AS spend,
    round(avg(amt), 2)                                AS avg_ticket,
    round(100.0 * sum(is_fraud) / count(*), 3)        AS fraud_rate_pct,
    round(100.0 * sum(amt) / sum(sum(amt)) OVER (), 2) AS pct_of_total_spend
FROM transactions
GROUP BY category
ORDER BY spend DESC;

-- ============================================================
-- 4. CUSTOMER SEGMENTATION by spend (NTILE quartiles -> tiers)
-- ============================================================
WITH cust AS (
    SELECT customer_id,
           sum(amt)  AS lifetime_spend,
           count(*)  AS txns,
           avg(amt)  AS avg_ticket
    FROM transactions
    GROUP BY customer_id
),
tiered AS (
    SELECT *,
           ntile(4) OVER (ORDER BY lifetime_spend DESC) AS quartile
    FROM cust
)
SELECT
    CASE quartile WHEN 1 THEN 'Platinum (top 25%)'
                  WHEN 2 THEN 'Gold'
                  WHEN 3 THEN 'Silver'
                  ELSE 'Bronze (bottom 25%)' END AS segment,
    count(*)                AS customers,
    round(avg(lifetime_spend), 2) AS avg_lifetime_spend,
    round(avg(avg_ticket), 2)     AS avg_ticket
FROM tiered
GROUP BY quartile
ORDER BY quartile;

-- ============================================================
-- 5. ANOMALY DETECTION (rule-based, explainable) -- top suspicious txns
--    Rules (each contributes 1 point to a 0-3 risk score):
--      a) velocity : another charge on the same card within 10 minutes
--      b) amount   : > 3 std-devs above the card's own historical mean
--      c) odd hour : transaction between 00:00 and 04:00
--    NOTE: a "distance from home" rule was tested but rejected -- because
--    cardholders legitimately travel cross-country, dist_km > 1500 flagged
--    ~60% of all txns (useless precision). We keep dist_km as a *display*
--    field for the analyst but NOT as a firing rule. COALESCE handles the
--    first-txn-per-card case where there is no previous timestamp.
-- ============================================================
WITH card_stats AS (   -- each card's spending baseline
    SELECT cc_num,
           avg(amt)        AS mean_amt,
           stddev_pop(amt) AS sd_amt
    FROM transactions
    GROUP BY cc_num
),
enriched AS (          -- seconds since previous txn on same card
    SELECT trans_id, cc_num, trans_datetime, amt, dist_km, category, is_fraud,
           EXTRACT(HOUR FROM trans_datetime) AS hour,
           EXTRACT(EPOCH FROM (trans_datetime
               - lag(trans_datetime) OVER (PARTITION BY cc_num
                                           ORDER BY trans_datetime))) AS secs_since_prev
    FROM transactions
),
scored AS (
    SELECT e.*,
           (e.amt - c.mean_amt) / NULLIF(c.sd_amt, 0) AS amt_zscore,
           ( COALESCE((e.secs_since_prev < 600)::int, 0)
           + COALESCE(((e.amt - c.mean_amt) / NULLIF(c.sd_amt,0) > 3)::int, 0)
           + (e.hour < 4)::int ) AS rule_risk_score
    FROM enriched e JOIN card_stats c USING (cc_num)
)
SELECT trans_id, cc_num, trans_datetime, category, amt, dist_km,
       round(amt_zscore, 2) AS amt_zscore,
       secs_since_prev, rule_risk_score, is_fraud
FROM scored
WHERE rule_risk_score >= 1
ORDER BY rule_risk_score DESC, amt_zscore DESC NULLS LAST
LIMIT 25;

-- ============================================================
-- 6. RULE BACKTEST: confusion of the 3-rule engine vs actual fraud
--    Shows the precision/recall trade-off that motivates the ML model.
-- ============================================================
WITH card_stats AS (
    SELECT cc_num, avg(amt) AS mean_amt, stddev_pop(amt) AS sd_amt
    FROM transactions GROUP BY cc_num
),
scored AS (
    SELECT t.is_fraud,
           ( COALESCE((EXTRACT(EPOCH FROM (t.trans_datetime
                - lag(t.trans_datetime) OVER (PARTITION BY t.cc_num
                                              ORDER BY t.trans_datetime))) < 600)::int, 0)
           + COALESCE(((t.amt - c.mean_amt) / NULLIF(c.sd_amt,0) > 3)::int, 0)
           + (EXTRACT(HOUR FROM t.trans_datetime) < 4)::int ) AS rule_risk_score
    FROM transactions t JOIN card_stats c USING (cc_num)
)
SELECT
    (rule_risk_score >= 2)                          AS flagged,   -- require >=2 rules
    count(*)                                        AS txns,
    sum(is_fraud)                                   AS frauds,
    round(100.0 * sum(is_fraud) / count(*), 2)      AS pct_fraud_in_bucket
FROM scored
GROUP BY 1
ORDER BY 1;
