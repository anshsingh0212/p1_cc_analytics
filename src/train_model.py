"""
train_model.py
--------------
Trains and evaluates a supervised fraud-detection model on the transaction data.

Design choices (each is an interview talking point):
  * TIME-BASED split, not random: train on the earliest 80% of transactions,
    test on the most recent 20%. A random split would leak "future" patterns
    into training and inflate the score. Fraud detection is a forecasting
    problem, so the split must respect time.
  * Card-level baseline features (mean/std amount) are FIT ON TRAIN ONLY, then
    applied to the test set -- otherwise test information leaks into training.
  * Class imbalance (~1.8% fraud) handled with class_weight, not row deletion.
  * Primary metric is PR-AUC (average precision), because with 98% non-fraud a
    model that predicts "never fraud" already gets 98% accuracy and 0.98 ROC is
    easy -- precision/recall on the rare class is what matters.

Usage:
    python src/train_model.py --csv data/transactions.csv --out outputs
"""
import argparse, json, os
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (roc_auc_score, average_precision_score,
                             precision_recall_fscore_support, confusion_matrix,
                             classification_report)
import joblib


def add_features(df):
    df = df.sort_values("trans_datetime").copy()
    df["trans_datetime"] = pd.to_datetime(df["trans_datetime"])
    df["hour"] = df["trans_datetime"].dt.hour
    df["dow"] = df["trans_datetime"].dt.dayofweek
    df["is_night"] = ((df["hour"] >= 0) & (df["hour"] < 4)).astype(int)
    df["is_online"] = df["category"].str.endswith("_net").astype(int)
    df["log_amt"] = np.log1p(df["amt"])
    # causal velocity: seconds since this card's previous txn (uses only the past)
    df["secs_since_prev"] = (
        df.groupby("cc_num")["trans_datetime"].diff().dt.total_seconds()
    ).fillna(1e6)
    df["velocity_flag"] = (df["secs_since_prev"] < 600).astype(int)
    return df


def main(csv, out):
    os.makedirs(out, exist_ok=True)
    df = add_features(pd.read_csv(csv))

    # ---- time-based split ----
    cut = df["trans_datetime"].quantile(0.80)
    train = df[df["trans_datetime"] <= cut].copy()
    test = df[df["trans_datetime"] > cut].copy()

    # ---- card baseline FIT ON TRAIN ONLY, then mapped to both sets ----
    base = train.groupby("cc_num")["amt"].agg(card_mean="mean", card_std="std")
    for part in (train, test):
        part["card_mean"] = part["cc_num"].map(base["card_mean"]).fillna(train["amt"].mean())
        part["card_std"] = part["cc_num"].map(base["card_std"]).fillna(train["amt"].std())
        part["amt_zscore"] = (part["amt"] - part["card_mean"]) / part["card_std"].replace(0, np.nan)
        part["amt_zscore"] = part["amt_zscore"].fillna(0)

    num = ["log_amt", "amt", "hour", "dow", "is_night", "is_online",
           "dist_km", "age", "city_pop", "secs_since_prev", "velocity_flag", "amt_zscore"]
    cat = ["category", "gender", "state"]
    y_tr, y_te = train["is_fraud"].values, test["is_fraud"].values

    pre = ColumnTransformer([
        ("num", StandardScaler(), num),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat),
    ])

    models = {
        "logreg": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "hgb": HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.08, max_depth=6,
            class_weight="balanced", random_state=42),
    }

    results, best_name, best_ap, best_pipe = {}, None, -1, None
    for name, clf in models.items():
        pipe = Pipeline([("pre", pre), ("clf", clf)])
        pipe.fit(train[num + cat], y_tr)
        proba = pipe.predict_proba(test[num + cat])[:, 1]
        ap = average_precision_score(y_te, proba)        # PR-AUC
        roc = roc_auc_score(y_te, proba)
        # operating point: flag the riskiest 2% of test transactions
        thr = np.quantile(proba, 0.98)
        pred = (proba >= thr).astype(int)
        p, r, f1, _ = precision_recall_fscore_support(y_te, pred, average="binary", zero_division=0)
        cm = confusion_matrix(y_te, pred).tolist()
        results[name] = {"pr_auc": round(ap, 4), "roc_auc": round(roc, 4),
                         "precision@2pct": round(p, 4), "recall@2pct": round(r, 4),
                         "f1@2pct": round(f1, 4), "confusion_matrix": cm}
        print(f"\n=== {name} ===")
        print(f"PR-AUC={ap:.4f}  ROC-AUC={roc:.4f}  P@2%={p:.3f}  R@2%={r:.3f}")
        print(classification_report(y_te, pred, digits=3, zero_division=0))
        if ap > best_ap:
            best_ap, best_name, best_pipe = ap, name, pipe

    # ---- permutation-free importance for the linear model (coefficients) ----
    lr = models["logreg"]
    feat_names = (num + list(best_pipe.named_steps["pre"]
                  .named_transformers_["cat"].get_feature_names_out(cat))) \
                  if False else None  # coefficients reported from logreg pipe below

    # refit logreg alone to expose coefficients with names
    lr_pipe = Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=1000, class_weight="balanced"))])
    lr_pipe.fit(train[num + cat], y_tr)
    ohe = lr_pipe.named_steps["pre"].named_transformers_["cat"]
    names = num + list(ohe.get_feature_names_out(cat))
    coefs = lr_pipe.named_steps["clf"].coef_[0]
    imp = (pd.DataFrame({"feature": names, "coef": coefs})
           .assign(abs_coef=lambda d: d.coef.abs())
           .sort_values("abs_coef", ascending=False).head(15))
    imp.to_csv(os.path.join(out, "feature_importance.csv"), index=False)

    # ---- persist best model + metrics + a scored sample for the dashboard ----
    joblib.dump(best_pipe, os.path.join(out, "fraud_model.joblib"))
    proba_full = best_pipe.predict_proba(test[num + cat])[:, 1]
    scored = test[["trans_id", "trans_datetime", "cc_num", "category",
                   "amt", "dist_km", "is_fraud"]].copy()
    scored["fraud_score"] = np.round(proba_full, 4)
    scored.sort_values("fraud_score", ascending=False).head(500) \
          .to_csv(os.path.join(out, "scored_top500.csv"), index=False)

    summary = {"best_model": best_name, "rows_train": int(len(train)),
               "rows_test": int(len(test)), "test_fraud_rate": round(float(y_te.mean()), 4),
               "results": results}
    with open(os.path.join(out, "model_metrics.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("\nBest model:", best_name, "| top features by |coef|:")
    print(imp[["feature", "coef"]].head(8).to_string(index=False))
    print("\nArtifacts written to", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="data/transactions.csv")
    ap.add_argument("--out", default="outputs")
    a = ap.parse_args()
    main(a.csv, a.out)
