"""Central settings. Change values here instead of hunting through scripts."""
import os
from pathlib import Path

# Project root. Override with ADFRAUD_HOME (the Dockerfile does this).
ROOT = Path(os.environ.get("ADFRAUD_HOME", Path(__file__).resolve().parents[2]))
DATA_RAW = ROOT / "data" / "raw"
DATA_INTERIM = ROOT / "data" / "interim"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"

# Columns we keep from the TalkingData click files.
CLICK_COLS = ["ip", "app", "device", "os", "channel", "click_time", "is_attributed"]
EXTRA_COLS = ["is_bot", "bot_type"]  # present only in simulated data
CATEGORICAL = ["app", "device", "os", "channel"]

# Time-based split, as fractions of the TIME SPAN (not of the row count).
TRAIN_END = 0.6   # train:  first 60% of the time span
VALID_END = 0.8   # valid:  next 20%; test: final 20%

# Rolling windows (seconds) used by the feature builder.
WINDOWS = {"1m": 60, "1h": 3600}

# Cost model used to choose the blocking threshold (money per click).
COST_FRAUD_PASSED = 0.50   # lost when a fraudulent click is NOT blocked
COST_LEGIT_BLOCKED = 1.00  # lost when a legitimate click IS blocked

SEED = 42
