-- 03_extracts.sql : write clean aggregate CSVs that feed the dashboard
--   (Tableau / Power BI / Streamlit all read these same files)
-- Run with:  psql -d cards -f sql/03_extracts.sql

\copy (SELECT count(*) total_txns, count(DISTINCT cc_num) active_cards, round(sum(amt),2) total_spend, round(avg(amt),2) avg_ticket, sum(is_fraud) fraud_txns, round(100.0*sum(is_fraud)/count(*),3) fraud_rate_pct, round(sum(amt) FILTER (WHERE is_fraud=1),2) fraud_dollars FROM transactions) TO 'outputs/kpis.csv' WITH (FORMAT csv, HEADER true)

\copy (SELECT date_trunc('month',trans_datetime)::date AS ym, round(sum(amt),2) spend, count(*) txns, sum(is_fraud) frauds, round(100.0*sum(is_fraud)/count(*),3) fraud_rate_pct FROM transactions GROUP BY 1 ORDER BY 1) TO 'outputs/monthly_trend.csv' WITH (FORMAT csv, HEADER true)

\copy (SELECT category, count(*) txns, round(sum(amt),2) spend, round(avg(amt),2) avg_ticket, round(100.0*sum(is_fraud)/count(*),3) fraud_rate_pct FROM transactions GROUP BY category ORDER BY spend DESC) TO 'outputs/category_kpis.csv' WITH (FORMAT csv, HEADER true)

\copy (SELECT EXTRACT(HOUR FROM trans_datetime)::int AS hr, count(*) txns, round(100.0*sum(is_fraud)/count(*),3) fraud_rate_pct FROM transactions GROUP BY 1 ORDER BY 1) TO 'outputs/hourly_fraud.csv' WITH (FORMAT csv, HEADER true)

\copy (SELECT state, count(*) txns, round(sum(amt),2) spend, round(100.0*sum(is_fraud)/count(*),3) fraud_rate_pct FROM transactions GROUP BY state ORDER BY spend DESC) TO 'outputs/state_kpis.csv' WITH (FORMAT csv, HEADER true)

\copy (WITH c AS (SELECT customer_id, sum(amt) ls, count(*) n FROM transactions GROUP BY 1), t AS (SELECT *, ntile(4) OVER (ORDER BY ls DESC) q FROM c) SELECT CASE q WHEN 1 THEN 'Platinum' WHEN 2 THEN 'Gold' WHEN 3 THEN 'Silver' ELSE 'Bronze' END segment, count(*) customers, round(avg(ls),2) avg_lifetime_spend, round(avg(n),1) avg_txns FROM t GROUP BY q ORDER BY q) TO 'outputs/segments.csv' WITH (FORMAT csv, HEADER true)
