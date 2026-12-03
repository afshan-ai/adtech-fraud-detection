"""Train a rule baseline, logistic regression and gradient boosting with a strict
time-based split, then write metrics, the model and a scored test file.

Examples
  python -m adfraud.models.train --simulate                       # synthetic, target=is_bot
  python -m adfraud.models.train --data data/raw/train.csv \
         --nrows 5000000                                          # TalkingData, target=is_attributed
"""
import argparse
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from adfraud import config
from adfraud.data.load import load_clicks
from adfraud.data.simulator import simulate
from adfraud.features.build import build_features
from adfraud.models.evaluate import best_threshold, cost_curve, summarize


def time_split(df):
    """Boolean masks (train, valid, test) cut by TIME, never shuffled."""
    t = df["click_time"]
    lo, hi = t.min(), t.max()
    cut1 = lo + (hi - lo) * config.TRAIN_END
    cut2 = lo + (hi - lo) * config.VALID_END
    return (t < cut1).to_numpy(), ((t >= cut1) & (t < cut2)).to_numpy(), (t >= cut2).to_numpy()


def make_gbm():
    try:
        from lightgbm import LGBMClassifier
        return LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31,
                              subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                              random_state=config.SEED, verbose=-1)
    except (ImportError, OSError):  # lets the project run without LightGBM installed
        from sklearn.ensemble import HistGradientBoostingClassifier
        return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1,
                                              random_state=config.SEED)


def rule_score(X, target):
    """Naive baseline: many clicks from one IP in an hour = suspicious."""
    s = np.clip(X["ip_cnt_1h"].to_numpy() / 50.0, 0, 1)
    return s if target == "is_bot" else 1.0 - s  # is_attributed: a download is the positive class


def run_experiment(df, target):
    """Fit everything and return (results dict, gbm, feature table, split masks, test scores)."""
    df = df.sort_values("click_time", kind="stable").reset_index(drop=True)
    X = build_features(df)
    y = df[target].to_numpy()
    tr, va, te = time_split(df)

    results = {"target": target, "rows": {"train": int(tr.sum()), "valid": int(va.sum()), "test": int(te.sum())}}
    results["rule"] = summarize(y[te], rule_score(X[te], target))

    lr = make_pipeline(SimpleImputer(strategy="constant", fill_value=-1), StandardScaler(),
                       LogisticRegression(max_iter=1000))
    lr.fit(X[tr], y[tr])
    results["logreg"] = summarize(y[te], lr.predict_proba(X[te])[:, 1])

    gbm = make_gbm()
    gbm.fit(X[tr], y[tr])
    p_va = gbm.predict_proba(X[va])[:, 1]
    p_te = gbm.predict_proba(X[te])[:, 1]
    results["gbm_valid"] = summarize(y[va], p_va)
    results["gbm"] = summarize(y[te], p_te)  # valid vs test gap = drift signal

    if target == "is_bot":
        # pick the threshold on VALID (money-based), then judge it on TEST
        thr = best_threshold(cost_curve(y[va], p_va, config.COST_FRAUD_PASSED, config.COST_LEGIT_BLOCKED))
        test_curve = cost_curve(y[te], p_te, config.COST_FRAUD_PASSED, config.COST_LEGIT_BLOCKED, n=1001)
        row = test_curve.iloc[(test_curve["threshold"] - thr).abs().argmin()]
        results["threshold"] = thr
        results["test_at_threshold"] = {k: float(row[k]) for k in ["fraud_caught", "legit_blocked", "net_savings"]}
        if "bot_type" in df:
            flagged = p_te >= thr
            bt = df.loc[te, "bot_type"].to_numpy()
            results["recall_by_bot_type"] = {
                b: float(flagged[bt == b].mean()) for b in sorted(set(bt)) if b != "human"}
            results["false_block_rate_humans"] = float(flagged[bt == "human"].mean())
    else:
        results["threshold"] = 0.5
        results["note"] = "target is a proxy (download vs no download), not confirmed fraud"
    return results, gbm, X, (tr, va, te), p_te, df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", help="TalkingData train.csv or a simulated CSV")
    ap.add_argument("--simulate", action="store_true", help="use the built-in simulator")
    ap.add_argument("--nrows", type=int, default=None)
    ap.add_argument("--target", choices=["is_bot", "is_attributed"], default=None)
    args = ap.parse_args()

    if args.simulate:
        df, target = simulate(), args.target or "is_bot"
    else:
        if not args.data:
            ap.error("give --data PATH or --simulate")
        df, target = load_clicks(args.data, args.nrows), args.target or "is_attributed"

    results, gbm, X, (tr, va, te), p_te, df = run_experiment(df, target)

    config.MODELS_DIR.mkdir(exist_ok=True)
    config.REPORTS_DIR.mkdir(exist_ok=True)
    joblib.dump({"model": gbm, "features": list(X.columns), "target": target,
                 "threshold": results["threshold"]}, config.MODELS_DIR / "gbm.joblib")
    (config.REPORTS_DIR / "metrics.json").write_text(json.dumps(results, indent=2))

    cols = [c for c in ["ip", "app", "channel", "click_time", "bot_type"] if c in df]
    scored = df.loc[te, cols].copy()
    scored["label"] = df.loc[te, target].to_numpy()
    scored["score"] = p_te
    scored.to_csv(config.REPORTS_DIR / "scored_test.csv", index=False)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
