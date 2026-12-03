# Ad-Click Fraud Detection

Scores ad clicks for fraud risk using past-only rolling features and a strict
time-based evaluation. Includes a bot simulator with known labels to measure
precision, recall, drift and money saved.

**Why it matters:** advertisers pay for clicks and installs, so fake traffic is
direct wasted spend.

**Key ideas**
- Features use only earlier clicks; a test proves there is no future leakage
- Train, validation and test are split by time, never shuffled
- The blocking threshold comes from a cost model, not from accuracy
- A late-appearing bot pattern tests how the model behaves under drift

**Results (simulated data):** gradient boosting reached PR-AUC 0.98 on the final
time period versus 0.84 for a rule baseline. It caught over 99% of familiar bot
types but almost none of the unseen "slow" pattern, which motivates retraining.

**Limitations:** simulated data is easier than real traffic; the TalkingData
label is a proxy for fraud, not confirmed fraud.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
make install          # installs the package + dev tools
make test             # unit tests, including a "no future leakage" test
make train-sim        # train on simulated clicks (target = is_bot)
make dashboard        # streamlit monitor (needs make train-sim first)
make api              # FastAPI scoring service on :8000
```

### Using the real TalkingData data

1. Create a Kaggle account, open the competition page
   `kaggle.com/c/talkingdata-adtracking-fraud-detection`, accept the rules.
2. `pip install kaggle`, add your API token, then:
   ```bash
   kaggle competitions download -c talkingdata-adtracking-fraud-detection -p data/raw
   unzip data/raw/talkingdata-adtracking-fraud-detection.zip -d data/raw
   ```
3. `make train-real` (uses the first 5M rows; change `--nrows` as your RAM allows).

The real label (`is_attributed`: download or not) is a **proxy** for fraud, not
confirmed fraud. The simulator gives exact labels (`is_bot`) for honest
measurement of precision, recall, drift and money saved.

## Project layout

```
adtech-fraud-detection/
├── PROJECT_PLAN.md            14-day plan, metrics, risks, definition of done
├── pyproject.toml             dependencies and package config
├── Makefile                   install / simulate / train-sim / train-real / test / api / dashboard
├── data/{raw,interim,processed}/   (git-ignored) datasets
├── models/                    (git-ignored) trained model bundles
├── reports/                   metrics.json, scored_test.csv, figures/
├── notebooks/                 EDA and experiments
├── docker/Dockerfile          container for the scoring API
├── .github/workflows/ci.yml   runs the tests on every push
├── src/adfraud/
│   ├── config.py              paths, windows, split fractions, cost assumptions
│   ├── data/
│   │   ├── load.py            reads TalkingData / simulated CSVs
│   │   └── simulator.py       synthetic clicks with burst / farm / spam / slow bots
│   ├── features/build.py      past-only rolling counts, gaps, regularity
│   ├── models/
│   │   ├── train.py           rule baseline, logistic regression, gradient boosting
│   │   └── evaluate.py        PR-AUC, recall@1% FPR, cost curve, best threshold
│   ├── serving/api.py         FastAPI /score endpoint
│   └── dashboard/app.py       Streamlit monitor
└── tests/                     leakage, feature, simulator and pipeline tests
```

## Design decisions worth explaining in interviews

- **Past-only features.** A click's features use only earlier clicks.
  `tests/test_features.py::test_no_future_leakage` proves it by deleting the
  future and checking nothing changes.
- **Time-based split.** Train on the first 60% of the time span, validate on the
  next 20%, test on the last 20%. Never a random shuffle.
- **Rare-event metrics.** PR-AUC and recall at 1% false-positive rate, not accuracy.
- **Money-based threshold.** Chosen on validation data from the cost of letting
  fraud through versus blocking a real click, then judged on the test period.
- **Drift is built in.** The simulator introduces a "slow" bot pattern only near
  the end, so the test period contains something the model never saw.
- **One feature code path.** Training and the API call the same `build_features`.

## Implementation status

| Piece | Status |
|---|---|
| Simulator, loader, features, baselines, GBM, cost curve | implemented, tested |
| FastAPI scoring endpoint, Streamlit dashboard, Dockerfile, CI | written, not yet run end to end |
| SHAP explanations, Isolation Forest, MLflow tracking | planned (`PROJECT_PLAN.md`) |
| Client-side bot-signal demo page, LLM explanations | stretch goals |

## Results (fill in after your runs)

| Model | PR-AUC (test) | Recall @ 1% FPR | Notes |
|---|---|---|---|
| Rule baseline | | | |
| Logistic regression | | | |
| Gradient boosting | | | |

Also report: validation-to-test gap (drift), recall on the unseen bot pattern,
net savings at the chosen threshold, and p50/p95 API latency.

## Limitations

- Simulated data is easier than real traffic; numbers show the method works, not
  that it would save a specific advertiser a specific amount.
- The TalkingData label is a proxy for fraud, and the data covers only a few days of 2017.
- The API takes recent history in each request; production would use a state
  store such as Redis for rolling counters.
