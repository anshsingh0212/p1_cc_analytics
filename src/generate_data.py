"""
generate_data.py
-----------------
Generates a realistic synthetic consumer credit-card transaction dataset.

The schema deliberately mirrors the public Kaggle "Credit Card Transactions
Fraud Detection" (Sparkov) dataset, so you can drop the real fraudTrain.csv in
place of this file with zero code changes.

Fraud is NOT random noise: it is injected through interpretable signals an
analyst can defend in an interview --
  * higher transaction amounts
  * late-night hours (00:00-04:00)
  * online / "card-not-present" categories
  * transaction velocity (bursts of charges on one card in minutes)
  * large geographic distance between the cardholder's home and the merchant

Because the signal is real, a model trained on this data genuinely learns it.

Usage:
    python src/generate_data.py --rows 1000000 --out data/transactions.csv
"""
import argparse
import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)

CATEGORIES = [
    # category, base_amount_mean, is_card_not_present, base_fraud_weight
    ("grocery_pos",      55,  0, 0.6),
    ("gas_transport",    42,  0, 0.5),
    ("home",            120,  0, 0.7),
    ("kids_pets",        65,  0, 0.6),
    ("shopping_pos",     90,  0, 0.8),
    ("food_dining",      48,  0, 0.6),
    ("personal_care",    38,  0, 0.5),
    ("health_fitness",   70,  0, 0.6),
    ("travel",          280,  0, 1.2),
    ("entertainment",    60,  0, 0.7),
    ("shopping_net",    110,  1, 2.4),   # online -> higher fraud weight
    ("misc_net",         95,  1, 2.6),   # online
    ("grocery_net",      75,  1, 1.8),   # online
]

STATES = ["CA", "TX", "NY", "FL", "IL", "PA", "OH", "GA", "NC", "MI"]
JOBS = ["Engineer", "Teacher", "Nurse", "Analyst", "Manager", "Technician",
        "Designer", "Accountant", "Consultant", "Clerk"]


def haversine(lat1, lon1, lat2, lon2):
    """Great-circle distance in km (vectorized)."""
    r = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlmb = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlmb / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(a))


def main(rows: int, out: str, n_customers: int = 2000, n_merchants: int = 700):
    n = rows

    # --- customer master (home location, demographics) ---
    cust_id = np.arange(n_customers)
    cust_lat = RNG.uniform(25, 48, n_customers)
    cust_lon = RNG.uniform(-122, -71, n_customers)
    cust_state = RNG.choice(STATES, n_customers)
    cust_age = RNG.integers(18, 80, n_customers)
    cust_job = RNG.choice(JOBS, n_customers)
    cust_gender = RNG.choice(["M", "F"], n_customers)
    cust_pop = RNG.integers(1_000, 2_000_000, n_customers)
    cc_num = RNG.integers(4_000_0000_0000_0000, 4_999_9999_9999_9999, n_customers)

    # --- merchant master ---
    merch_lat = RNG.uniform(25, 48, n_merchants)
    merch_lon = RNG.uniform(-122, -71, n_merchants)
    merch_name = np.array([f"merch_{i:04d}" for i in range(n_merchants)])

    # --- transactions ---
    cust = RNG.integers(0, n_customers, n)
    merch = RNG.integers(0, n_merchants, n)
    cat_idx = RNG.integers(0, len(CATEGORIES), n)
    cat_name = np.array([CATEGORIES[i][0] for i in cat_idx])
    cat_mean = np.array([CATEGORIES[i][1] for i in cat_idx])
    cat_cnp = np.array([CATEGORIES[i][2] for i in cat_idx])
    cat_fw = np.array([CATEGORIES[i][3] for i in cat_idx])

    # amounts: log-normal around the category mean
    amt = np.round(RNG.lognormal(mean=np.log(cat_mean), sigma=0.6), 2)
    amt = np.clip(amt, 1, 6000)

    # timestamps across ~180 days
    start = np.datetime64("2024-01-01T00:00:00")
    secs = RNG.integers(0, 180 * 24 * 3600, n)
    ts = start + secs.astype("timedelta64[s]")
    ts = pd.to_datetime(ts)
    hour = ts.hour.values

    # geo distance home -> merchant
    dist = haversine(cust_lat[cust], cust_lon[cust], merch_lat[merch], merch_lon[merch])

    # ---- FRAUD SIGNAL (logit model -> probability) ----
    z = (
        -8.6
        + 0.0016 * amt                       # bigger amounts
        + 1.3 * cat_cnp                       # online card-not-present
        + 0.45 * np.log1p(cat_fw)             # category risk weight
        + 1.1 * ((hour >= 0) & (hour < 4))    # late night
        + 0.0009 * dist                       # far from home
    )
    p_fraud = 1 / (1 + np.exp(-z))
    is_fraud = (RNG.uniform(0, 1, n) < p_fraud).astype(int)

    # fraud transactions skew to larger amounts
    boost = (is_fraud == 1)
    amt[boost] = np.round(amt[boost] * RNG.uniform(1.5, 3.0, boost.sum()), 2)

    df = pd.DataFrame({
        "trans_datetime": ts,
        "cc_num": cc_num[cust],
        "customer_id": cust,
        "gender": cust_gender[cust],
        "state": cust_state[cust],
        "city_pop": cust_pop[cust],
        "job": cust_job[cust],
        "age": cust_age[cust],
        "merchant": merch_name[merch],
        "category": cat_name,
        "amt": amt,
        "merch_lat": np.round(merch_lat[merch], 4),
        "merch_long": np.round(merch_lon[merch], 4),
        "home_lat": np.round(cust_lat[cust], 4),
        "home_long": np.round(cust_lon[cust], 4),
        "dist_km": np.round(dist, 1),
        "is_fraud": is_fraud,
    })

    # ---- inject velocity bursts on a sample of fraud cards ----
    # take some fraud rows and clone rapid repeats on the same card (minutes apart)
    fraud_rows = df.index[df.is_fraud == 1].to_numpy()
    burst_seed = RNG.choice(fraud_rows, size=min(4000, len(fraud_rows)), replace=False)
    bursts = []
    for i in burst_seed:
        base = df.loc[i]
        k = RNG.integers(2, 5)
        for j in range(k):
            r = base.copy()
            r["trans_datetime"] = base["trans_datetime"] + pd.Timedelta(minutes=int(RNG.integers(1, 8)))
            r["amt"] = round(float(base["amt"]) * float(RNG.uniform(0.8, 1.2)), 2)
            bursts.append(r)
    if bursts:
        df = pd.concat([df, pd.DataFrame(bursts)], ignore_index=True)

    df = df.sort_values("trans_datetime").reset_index(drop=True)
    df.insert(0, "trans_id", [f"T{ix:08d}" for ix in range(len(df))])

    df.to_csv(out, index=False)
    print(f"Rows: {len(df):,}  | fraud rate: {df.is_fraud.mean():.4%}  -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=1_000_000)
    ap.add_argument("--out", default="data/transactions.csv")
    a = ap.parse_args()
    main(a.rows, a.out)
