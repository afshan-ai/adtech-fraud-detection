# Project plan: time-aware ad-click fraud detection

Budget: about 42 hours a week, 14 days (~6-7 hours a day).

## 1. Goal

A deployed, documented fraud-scoring system that shows leakage-free time-series
ML practice, honest evaluation and business framing (money saved), to use as a
portfolio project for ML / AI engineer applications.

## 2. Scope

In: click-level fraud scoring, time-window features, time-based evaluation,
simulator with ground truth, cost-based threshold, API, dashboard, tests, CI, write-up.
Out (unless time remains): real-time streaming infrastructure, deep learning
sequence models, a production feature store.

## 3. Success metrics (report all in the README)

| Metric | Target |
|---|---|
| PR-AUC and recall at 1% FPR on the time-based test period | beat the rule baseline clearly |
| Validation-to-test gap | reported and explained (drift) |
| Recall on the unseen "slow" bot pattern | reported before and after retraining |
| Net savings at the cost-optimal threshold | reported with the assumed costs |
| p95 latency of `/score` for a small request | under about 100 ms, measured |
| Tests | leakage test, feature tests, pipeline smoke test, API test; CI green |

## 4. Architecture

```
clicks (TalkingData CSV | simulator)
        |
   load.py  -> sorted by time
        |
 features/build.py  (past-only rolling counts, gaps, regularity)
        |
 models/train.py  -> time split -> rule | logreg | GBM -> metrics.json, gbm.joblib, scored_test.csv
        |                                   |
 serving/api.py  (/score)          dashboard/app.py (ranking, savings, drift)
```

## 5. What the scaffold already does

- Simulator with burst, farm, spam and a late-appearing "slow" bot type
- Loader for TalkingData-format CSVs
- Vectorised past-only features and a test proving there is no future leakage
- Rule, logistic regression and gradient-boosting training with a time split
- PR-AUC, recall at 1% FPR, cost curve and threshold selection
- API, dashboard, Dockerfile, CI (written; run them yourself on day 1)

## 6. Day-by-day plan

### Week 1: data, features, models

| Day | Tasks | Done when |
|---|---|---|
| 1 | Set up environment; `make test`, `make train-sim`; read all the code. Download TalkingData; basic EDA on the sample file (clicks per IP/app/channel, download rate, hour-of-day). | Tests pass; EDA notebook saved |
| 2 | Run `make train-real` on a time slice. Check the time span and ordering. Move heavy loading to DuckDB or Polars if memory is tight. Add MLflow tracking to `train.py`. | Baseline numbers on real data logged |
| 3 | Feature round 1: distinct apps/devices per IP per window, previous-click features, past-only channel conversion rates computed from the training period only. | Ablation table of feature groups |
| 4 | Model work: LightGBM tuning with early stopping on validation, calibration check, imbalance handling (weights vs none). | Tuned model; calibration plot |
| 5 | Evaluation: PR curves, recall at fixed FPR, error analysis of top false positives and false negatives. | Error-analysis notes in `reports/` |
| 6 | Cost-based thresholding: sensitivity to the fraud-cost / block-cost ratio; figures. | Savings-vs-threshold figures |
| 7 | Checkpoint: SHAP explanations, Isolation Forest as an extra signal, push to GitHub, draft README. | Repo public, README v1 |

### Week 2: drift, serving, polish

| Day | Tasks | Done when |
|---|---|---|
| 8 | Drift study: recall on the unseen slow pattern; retraining policy; show recovery after retraining with new labels. | Before/after table |
| 9 | Harden the API: input validation, API tests with FastAPI TestClient, latency benchmark (p50/p95), Docker build and run. | Container scores requests |
| 10 | Dashboard polish: channel ranking, savings, drift view; take screenshots. | Screenshots in README |
| 11 | Stretch (pick one): client-side bot-signal demo page that sends timing/behaviour hints to the API, or LLM-written explanations for flagged channels. | One stretch feature working, or skip |
| 12 | Write-up: architecture diagram, results table, "where it fails", limitations, design decisions. | README complete |
| 13 | Deploy (Streamlit and API on a free host), record a 2-minute demo, write the LinkedIn post. | Live link + video |
| 14 | Buffer, cleanup, CI green, resume bullets, start outreach and applications. | Applying with the project |

## 7. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Full dataset exceeds your RAM | Time slice with `--nrows`, or DuckDB/Polars |
| Label is only a proxy for fraud | State it plainly; use the simulator for exact labels |
| Accidental leakage (the classic mistake) | Keep the leakage test; never add features that use future rows or test labels |
| Over-polishing | Fixed daily deliverables; ship stretch goals only if on schedule |
| Simulated results look too good | Say so; show the drift failure case honestly |

## 8. Definition of done

- [ ] Real-data run and simulator run both reproducible with `make` commands
- [ ] Results table filled in, including drift and savings
- [ ] Leakage test and all tests pass in CI
- [ ] API runs in Docker; latency measured
- [ ] Dashboard screenshots and a 2-minute demo video
- [ ] README states limitations and what failed
- [ ] Project deployed with a public link

## 9. Resume and interview material (fill in with your real numbers)

- "Built a time-aware click-fraud scoring system with past-only rolling features
  and a leakage test; chose the blocking threshold from a cost model (net savings X)."
- "Designed a bot simulator with an unseen pattern to measure drift; recall on the
  new pattern fell from X to Y and recovered to Z after retraining."
- "Served the model through a FastAPI container with p95 latency of X ms."
- Be ready to explain: why random splits leak, why PR-AUC over accuracy, why the
  real label is a proxy, and why next-click features cannot be used in real time.
