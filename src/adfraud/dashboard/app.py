"""Fraud monitor.  Run:  streamlit run src/adfraud/dashboard/app.py
Needs reports/scored_test.csv  (create it with `make train-sim`)."""
import json

import pandas as pd
import streamlit as st

from adfraud import config
from adfraud.models.evaluate import cost_curve

st.set_page_config(page_title="Ad fraud monitor", layout="wide")
st.title("Ad-click fraud monitor")

scored_path = config.REPORTS_DIR / "scored_test.csv"
if not scored_path.exists():
    st.warning("No scored data yet. Run `make train-sim` first.")
    st.stop()

df = pd.read_csv(scored_path, parse_dates=["click_time"])
metrics_path = config.REPORTS_DIR / "metrics.json"
metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
is_bot_target = metrics.get("target") == "is_bot"
if not is_bot_target:
    st.info("This run used a proxy label (download vs no download), so savings figures are not meaningful.")

st.sidebar.header("Cost assumptions")
c_fraud = st.sidebar.number_input("Cost of a fraudulent click that gets through", 0.0, 100.0, config.COST_FRAUD_PASSED)
c_legit = st.sidebar.number_input("Cost of blocking a legitimate click", 0.0, 100.0, config.COST_LEGIT_BLOCKED)
thr = st.sidebar.slider("Block threshold", 0.0, 1.0, float(metrics.get("threshold", 0.5)), 0.01)

flagged = df["score"] >= thr
caught = int((flagged & (df["label"] == 1)).sum())
wrong = int((flagged & (df["label"] == 0)).sum())

c1, c2, c3, c4 = st.columns(4)
c1.metric("Clicks scored", f"{len(df):,}")
c2.metric("Flagged", f"{int(flagged.sum()):,}")
c3.metric("Fraud caught" if is_bot_target else "Flagged with label=1", f"{caught:,}")
c4.metric("Net savings", f"{caught * c_fraud - wrong * c_legit:,.0f}")

st.subheader("Net savings by threshold")
curve = cost_curve(df["label"], df["score"], c_fraud, c_legit)
st.line_chart(curve.set_index("threshold")["net_savings"])

st.subheader("Most suspicious channels")
by_channel = (df.assign(flagged=flagged)
                .groupby("channel")
                .agg(clicks=("score", "size"), flagged_share=("flagged", "mean"), avg_score=("score", "mean"))
                .query("clicks >= 20")
                .sort_values("flagged_share", ascending=False)
                .head(20))
st.dataframe(by_channel)

if metrics.get("recall_by_bot_type"):
    st.subheader("Recall by bot type (shows drift: unseen patterns are missed)")
    st.bar_chart(pd.Series(metrics["recall_by_bot_type"]))
