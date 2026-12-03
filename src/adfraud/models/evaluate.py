"""Metrics that make sense for rare-event fraud, plus a money-based threshold curve."""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve


def summarize(y, score, fpr_target=0.01):
    """PR-AUC is the headline metric; accuracy is useless when positives are rare."""
    y = np.asarray(y)
    fpr, tpr, _ = roc_curve(y, score)
    ok = fpr <= fpr_target
    return {
        "pr_auc": float(average_precision_score(y, score)),
        "roc_auc": float(roc_auc_score(y, score)),
        "recall_at_1pct_fpr": float(tpr[ok].max()) if ok.any() else 0.0,
        "positive_rate": float(y.mean()),
    }


def cost_curve(y, score, c_fraud=0.5, c_legit=1.0, n=101):
    """Net savings if every click with score >= threshold is blocked.

    net = fraud_caught * c_fraud - legit_blocked * c_legit
    """
    y = np.asarray(y)
    score = np.asarray(score)
    rows = []
    for thr in np.linspace(0, 1, n):
        flagged = score >= thr
        caught = int((flagged & (y == 1)).sum())
        wrongly = int((flagged & (y == 0)).sum())
        rows.append((float(thr), caught, wrongly, caught * c_fraud - wrongly * c_legit))
    return pd.DataFrame(rows, columns=["threshold", "fraud_caught", "legit_blocked", "net_savings"])


def best_threshold(curve):
    return float(curve.sort_values("net_savings").iloc[-1]["threshold"])
