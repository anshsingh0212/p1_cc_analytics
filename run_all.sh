#!/usr/bin/env bash
# End-to-end local run. Assumes PostgreSQL is reachable via PG* env vars
# (e.g. export PGHOST=localhost PGPORT=5432 PGUSER=postgres PGPASSWORD=postgres).
set -e
DB=${PGDATABASE:-cards}

echo "1/5  generating data"
python3 src/generate_data.py --rows 1000000 --out data/transactions.csv

echo "2/5  creating schema"
psql -d "$DB" -f sql/01_schema.sql

echo "3/5  loading data"
psql -d "$DB" -c "\copy transactions FROM 'data/transactions.csv' WITH (FORMAT csv, HEADER true)"

echo "4/5  running analytics + writing dashboard extracts"
psql -d "$DB" -f sql/02_analytics.sql > outputs/analytics_results.txt
psql -d "$DB" -f sql/03_extracts.sql

echo "5/5  training fraud model"
python3 src/train_model.py --csv data/transactions.csv --out outputs

echo "Done. Launch dashboard with:  streamlit run dashboard/app.py"
