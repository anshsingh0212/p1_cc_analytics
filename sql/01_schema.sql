-- 01_schema.sql : staging + typed fact table for credit-card transactions
DROP TABLE IF EXISTS transactions;

CREATE TABLE transactions (
    trans_id        TEXT PRIMARY KEY,
    trans_datetime  TIMESTAMP   NOT NULL,
    cc_num          BIGINT      NOT NULL,
    customer_id     INTEGER     NOT NULL,
    gender          CHAR(1),
    state           TEXT,
    city_pop        INTEGER,
    job             TEXT,
    age             INTEGER,
    merchant        TEXT,
    category        TEXT,
    amt             NUMERIC(10,2) NOT NULL,
    merch_lat       NUMERIC(9,4),
    merch_long      NUMERIC(9,4),
    home_lat        NUMERIC(9,4),
    home_long       NUMERIC(9,4),
    dist_km         NUMERIC(8,1),
    is_fraud        SMALLINT     NOT NULL
);

-- indexes that make the analytical queries below fast
CREATE INDEX idx_txn_dt       ON transactions (trans_datetime);
CREATE INDEX idx_txn_cc_dt    ON transactions (cc_num, trans_datetime);
CREATE INDEX idx_txn_category ON transactions (category);
CREATE INDEX idx_txn_fraud    ON transactions (is_fraud);
