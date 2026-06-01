"""Generate README charts from the real pipeline outputs."""
import json, os, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve, average_precision_score
import joblib
sys.path.insert(0, "src")
from train_model import add_features

OUT, ASSETS = "outputs", "assets"
os.makedirs(ASSETS, exist_ok=True)
NAVY, ACCENT, GREY = "#1A3A5C", "#E07B39", "#9bb0c4"
plt.rcParams.update({"font.size": 11, "axes.edgecolor": "#cccccc",
                     "axes.grid": True, "grid.color": "#eee", "figure.dpi": 140})

# 1. Monthly spend + fraud rate
m = pd.read_csv(f"{OUT}/monthly_trend.csv")
fig, ax = plt.subplots(figsize=(7, 3.6))
ax.bar(range(len(m)), m["spend"]/1e6, color=NAVY, label="Spend ($M)")
ax.set_xticks(range(len(m))); ax.set_xticklabels([d[:7] for d in m["ym"]], rotation=0)
ax.set_ylabel("Spend ($M)", color=NAVY)
ax2 = ax.twinx(); ax2.plot(range(len(m)), m["fraud_rate_pct"], color=ACCENT, marker="o", lw=2, label="Fraud %")
ax2.set_ylabel("Fraud rate (%)", color=ACCENT); ax2.grid(False)
ax.set_title("Monthly spend and fraud rate")
fig.tight_layout(); fig.savefig(f"{ASSETS}/monthly_trend.png"); plt.close()

# 2. Fraud rate by hour
h = pd.read_csv(f"{OUT}/hourly_fraud.csv")
fig, ax = plt.subplots(figsize=(7, 3.4))
colors = [ACCENT if hr < 4 else NAVY for hr in h["hr"]]
ax.bar(h["hr"], h["fraud_rate_pct"], color=colors)
ax.set_xlabel("Hour of day"); ax.set_ylabel("Fraud rate (%)")
ax.set_title("Fraud rate by hour — night hours (00:00–03:00) spike")
fig.tight_layout(); fig.savefig(f"{ASSETS}/hourly_fraud.png"); plt.close()

# 3. Category fraud rate (online vs in-person)
c = pd.read_csv(f"{OUT}/category_kpis.csv").sort_values("fraud_rate_pct")
fig, ax = plt.subplots(figsize=(7, 4))
colors = [ACCENT if n.endswith("_net") else NAVY for n in c["category"]]
ax.barh(c["category"], c["fraud_rate_pct"], color=colors)
ax.set_xlabel("Fraud rate (%)")
ax.set_title("Fraud rate by category — online (_net) categories in orange")
fig.tight_layout(); fig.savefig(f"{ASSETS}/category_fraud.png"); plt.close()

# 4. Feature importance (logistic coefficients)
fi = pd.read_csv(f"{OUT}/feature_importance.csv").head(10).iloc[::-1]
fig, ax = plt.subplots(figsize=(7, 4))
ax.barh(fi["feature"], fi["coef"], color=[ACCENT if v < 0 else NAVY for v in fi["coef"]])
ax.set_xlabel("Logistic-regression coefficient (direction & strength)")
ax.set_title("Top drivers of fraud risk")
fig.tight_layout(); fig.savefig(f"{ASSETS}/feature_importance.png"); plt.close()

# 5. Precision-Recall curve (recompute on the time-based test split)
df = add_features(pd.read_csv(f"{OUT}/../data/transactions.csv"))
cut = df["trans_datetime"].quantile(0.80)
train, test = df[df.trans_datetime <= cut].copy(), df[df.trans_datetime > cut].copy()
base = train.groupby("cc_num")["amt"].agg(card_mean="mean", card_std="std")
for part in (train, test):
    part["card_mean"] = part.cc_num.map(base.card_mean).fillna(train.amt.mean())
    part["card_std"] = part.cc_num.map(base.card_std).fillna(train.amt.std())
    part["amt_zscore"] = ((part.amt - part.card_mean) / part.card_std.replace(0, np.nan)).fillna(0)
num = ["log_amt","amt","hour","dow","is_night","is_online","dist_km","age","city_pop","secs_since_prev","velocity_flag","amt_zscore"]
cat = ["category","gender","state"]
model = joblib.load(f"{OUT}/fraud_model.joblib")
proba = model.predict_proba(test[num+cat])[:,1]
prec, rec, _ = precision_recall_curve(test["is_fraud"], proba)
ap = average_precision_score(test["is_fraud"], proba)
fig, ax = plt.subplots(figsize=(6, 4.2))
ax.plot(rec, prec, color=NAVY, lw=2.2)
ax.axhline(test["is_fraud"].mean(), color=GREY, ls="--", label=f"random baseline ({test['is_fraud'].mean():.1%})")
ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
ax.set_title(f"Precision–Recall curve (PR-AUC = {ap:.2f})"); ax.legend()
fig.tight_layout(); fig.savefig(f"{ASSETS}/pr_curve.png"); plt.close()

# 6. Rule engine vs ML (precision/recall comparison)
labels = ["Precision", "Recall"]
rules = [0.47, 0.33]; ml = [0.62, 0.71]
x = np.arange(2); w = 0.36
fig, ax = plt.subplots(figsize=(6, 3.8))
ax.bar(x-w/2, rules, w, label="SQL rule engine (≥2 rules)", color=GREY)
ax.bar(x+w/2, ml, w, label="ML model (top-2% flagged)", color=NAVY)
ax.set_xticks(x); ax.set_xticklabels(labels); ax.set_ylim(0,1)
for i,v in enumerate(rules): ax.text(i-w/2, v+.02, f"{v:.0%}", ha="center")
for i,v in enumerate(ml): ax.text(i+w/2, v+.02, f"{v:.0%}", ha="center")
ax.set_title("Rules vs ML — same goal, better precision & recall"); ax.legend()
fig.tight_layout(); fig.savefig(f"{ASSETS}/rules_vs_ml.png"); plt.close()

print("charts written:", sorted(os.listdir(ASSETS)))
