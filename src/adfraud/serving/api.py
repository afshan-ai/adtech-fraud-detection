"""Scoring API.  Run:  uvicorn adfraud.serving.api:app --reload

The window features need recent history, so the request carries the recent
clicks plus the ones to score. The SAME build_features() used in training runs
here, which avoids training/serving skew. In production you would keep that
history in a store such as Redis instead of sending it with every request.
"""
import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

from adfraud import config
from adfraud.features.build import build_features

app = FastAPI(title="Ad-click fraud scoring")
_bundle = None


def bundle():
    global _bundle
    if _bundle is None:
        _bundle = joblib.load(config.MODELS_DIR / "gbm.joblib")
    return _bundle


class Click(BaseModel):
    ip: int
    app: int
    device: int
    os: int
    channel: int
    click_time: str  # ISO timestamp, e.g. "2017-11-09 14:03:11"


class ScoreRequest(BaseModel):
    clicks: list[Click]  # recent history + clicks to score, any order


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/score")
def score(req: ScoreRequest):
    b = bundle()
    df = pd.DataFrame([c.model_dump() for c in req.clicks])
    df["click_time"] = pd.to_datetime(df["click_time"])
    df["_pos"] = range(len(df))
    df = df.sort_values("click_time", kind="stable").reset_index(drop=True)
    X = build_features(df)[b["features"]]
    df["score"] = b["model"].predict_proba(X)[:, 1]
    df = df.sort_values("_pos")  # back to the caller's order
    scores = df["score"].round(4).tolist()
    return {"scores": scores, "flagged": [s >= b["threshold"] for s in scores],
            "threshold": b["threshold"], "target": b["target"]}
