"""Load click data (TalkingData train.csv or a simulated CSV)."""
import pandas as pd

from adfraud import config

_DTYPES = {
    "ip": "uint32", "app": "uint16", "device": "uint16",
    "os": "uint16", "channel": "uint16", "is_attributed": "uint8",
}


def load_clicks(path, nrows=None):
    """Read clicks, keep only the needed columns, return them sorted by time.

    For the full 7 GB TalkingData file use `nrows` (or DuckDB/Polars) instead of
    loading everything. Rows are sorted by click_time after loading.
    """
    wanted = config.CLICK_COLS + config.EXTRA_COLS
    header = pd.read_csv(path, nrows=0).columns
    usecols = [c for c in header if c in wanted]
    dtypes = {c: t for c, t in _DTYPES.items() if c in usecols}
    df = pd.read_csv(path, nrows=nrows, usecols=usecols, dtype=dtypes)
    # ISO8601 handles timestamps with or without fractional seconds; a silent
    # parse failure here would break every time-based feature downstream.
    df["click_time"] = pd.to_datetime(df["click_time"], format="ISO8601")
    return df.sort_values("click_time", kind="stable").reset_index(drop=True)
