"""Train an xBA model on Statcast batted balls.

Features are the four physics columns: launch_speed, launch_angle, pull_angle,
and a categorical for batter side. That's exactly what MLB's published xBA
uses, with the exception that they also have sprint speed (we don't).

Split: train on 2021, hold out 2022 (the partial season we have). No leakage
of batter/game between splits.
"""

import argparse
import json
import os

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

NUMERIC = ["launch_speed", "launch_angle", "pull_angle"]


def add_features(df):
    out = df.copy()
    # one-hot for batter handedness; pitcher side is too noisy with the
    # spray-angle representation we already use
    out["bats_L"] = (out["batter_side"] == "L").astype(int)
    return out


def evaluate(name, y, p):
    return {
        "model": name,
        "log_loss": float(log_loss(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "auc": float(roc_auc_score(y, p)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/bip.parquet")
    ap.add_argument("--train-year", type=int, default=2021)
    ap.add_argument("--test-year", type=int, default=2022)
    ap.add_argument("--out-dir", default="models")
    args = ap.parse_args()

    df = add_features(pd.read_parquet(args.data))
    print(f"loaded {len(df):,} batted balls")

    feats = NUMERIC + ["bats_L"]
    df = df.dropna(subset=NUMERIC).reset_index(drop=True)
    train = df[df["game_year"] == args.train_year]
    test = df[df["game_year"] == args.test_year]
    print(f"  train ({args.train_year}): {len(train):,}  test ({args.test_year}): {len(test):,}")

    Xtr, ytr = train[feats].values, train["is_hit"].values
    Xte, yte = test[feats].values, test["is_hit"].values

    # carve a small validation set out of train for xgb early stopping;
    # uses a fixed seed so the metrics are reproducible run-to-run
    rng = np.random.default_rng(7)
    val_idx = rng.choice(len(Xtr), size=int(len(Xtr) * 0.1), replace=False)
    val_mask = np.zeros(len(Xtr), dtype=bool)
    val_mask[val_idx] = True
    Xva, yva = Xtr[val_mask], ytr[val_mask]
    Xtr, ytr = Xtr[~val_mask], ytr[~val_mask]
    print(f"  carved val: {len(Xva):,}  train after carve: {len(Xtr):,}")

    os.makedirs(args.out_dir, exist_ok=True)
    results = []

    # naive baseline: predict league hit rate every time
    base_rate = ytr.mean()
    results.append(evaluate("league_rate", yte, np.full_like(yte, base_rate, dtype=float)))

    # logistic regression (linear in features)
    scaler = StandardScaler()
    Xtr_s = scaler.fit_transform(Xtr)
    Xte_s = scaler.transform(Xte)
    logit = LogisticRegression(max_iter=2000, C=1.0)
    logit.fit(Xtr_s, ytr)
    p_logit = logit.predict_proba(Xte_s)[:, 1]
    results.append(evaluate("logistic", yte, p_logit))

    # random forest (the classic Statcast-style baseline)
    rf = RandomForestClassifier(
        n_estimators=400, max_depth=12, min_samples_leaf=50, n_jobs=-1, random_state=42
    )
    rf.fit(Xtr, ytr)
    p_rf = rf.predict_proba(Xte)[:, 1]
    results.append(evaluate("random_forest", yte, p_rf))

    # xgboost with early stopping on a held-out 10% slice of train
    xgb = XGBClassifier(
        n_estimators=1200, max_depth=5, learning_rate=0.05,
        subsample=0.85, colsample_bytree=0.85, reg_lambda=1.0,
        objective="binary:logistic", eval_metric="logloss",
        tree_method="hist", early_stopping_rounds=30, n_jobs=-1,
    )
    xgb.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
    print(f"xgb stopped at iteration {xgb.best_iteration} (val logloss {xgb.best_score:.4f})")
    p_xgb = xgb.predict_proba(Xte)[:, 1]
    results.append(evaluate("xgboost", yte, p_xgb))

    print()
    print(f"{'model':<16} {'log_loss':>10} {'brier':>10} {'auc':>8}")
    for r in results:
        print(f"{r['model']:<16} {r['log_loss']:>10.4f} {r['brier']:>10.4f} {r['auc']:>8.4f}")

    # importances
    imp = sorted(zip(feats, xgb.feature_importances_), key=lambda kv: -kv[1])
    print("\nxgb feature importance:")
    for n, v in imp:
        print(f"  {n:<14} {v:.3f}")

    # calibration
    cal = {}
    for label, p in [("xgb", p_xgb), ("rf", p_rf), ("logit", p_logit)]:
        pt, pp = calibration_curve(yte, p, n_bins=20, strategy="quantile")
        cal[label] = {"pred": pp.tolist(), "true": pt.tolist()}

    # save predictions for player-level analysis
    test_out = test[[
        "batter_name", "batter_side", "game_year", "events", "is_hit",
        "launch_speed", "launch_angle", "pull_angle", "bb_type",
    ]].copy()
    test_out["xba"] = p_xgb
    test_out.to_parquet(os.path.join(args.out_dir, "test_predictions.parquet"))

    xgb.save_model(os.path.join(args.out_dir, "xgboost.json"))

    report = {
        "metrics": results,
        "feature_importance": [{"feature": k, "importance": float(v)} for k, v in imp],
        "calibration": cal,
        "train_year": args.train_year,
        "test_year": args.test_year,
        "n_train": len(train),
        "n_test": len(test),
        "base_rate": float(base_rate),
    }
    with open(os.path.join(args.out_dir, "report.json"), "w") as f:
        json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
