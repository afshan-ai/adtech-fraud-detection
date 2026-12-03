"""Past-only, time-window features.

Every feature for a click uses ONLY clicks that happened before it. That is the
rule that keeps training honest and matches what a real-time system can know.
(tests/test_features.py checks it by truncating the future and comparing.)

Implementation note: windows are computed with one sorted search over a
composite key (group id * BIG + seconds), so it stays vectorised and fast even
on millions of rows.
"""
import numpy as np
import pandas as pd

from adfraud import config

_BIG = 10**10  # larger than any time span in seconds; separates groups

KEY_SETS = {
    "ip": ["ip"],
    "ipapp": ["ip", "app"],
    "ipdevos": ["ip", "device", "os"],
    "channel": ["channel"],
    "app": ["app"],
    "appchannel": ["app", "channel"],
}


def _prep(df, keys):
    """Return group ids and seconds, sorted by (group, time), plus the ordering."""
    gid = df.groupby(keys, sort=False).ngroup().to_numpy().astype("int64")
    secs = (df["click_time"] - df["click_time"].min()).dt.total_seconds()
    t = secs.to_numpy().astype("int64")
    order = np.lexsort((t, gid))  # stable: primary gid, then time
    return gid[order], t[order], order


def window_count(df, keys, seconds):
    """Number of EARLIER clicks with the same key in the last `seconds` seconds."""
    g, t, order = _prep(df, keys)
    comp = g * _BIG + t
    pos = np.searchsorted(comp, comp - seconds, side="left")
    out = np.empty(len(df), dtype="int32")
    out[order] = np.arange(len(comp)) - pos
    return out


def prev_gaps(df, keys):
    """Seconds since the previous same-key click (gap1) and the gap before it (gap2)."""
    g, t, order = _prep(df, keys)
    same = np.r_[False, g[1:] == g[:-1]]
    gap1 = np.where(same, np.r_[0, np.diff(t)], np.nan)
    same2 = np.r_[False, same[:-1]] & same
    gap2 = np.where(same2, np.r_[np.nan, gap1[:-1]], np.nan)
    out1 = np.empty(len(df))
    out2 = np.empty(len(df))
    out1[order] = gap1
    out2[order] = gap2
    return out1, out2


def build_features(df):
    """Feature table (RangeIndex, same row order as df).

    Needs columns: ip, app, device, os, channel, click_time.
    """
    df = df.reset_index(drop=True)
    feats = pd.DataFrame(index=df.index)
    for name, keys in KEY_SETS.items():
        for wname, secs in config.WINDOWS.items():
            feats[f"{name}_cnt_{wname}"] = window_count(df, keys, secs)

    g1, g2 = prev_gaps(df, ["ip"])
    feats["ip_gap_prev"] = g1
    feats["ip_gap_prev2"] = g2
    feats["ip_gap_regularity"] = np.abs(g1 - g2)  # small = suspiciously regular rhythm
    d1, _ = prev_gaps(df, ["ip", "device", "os"])
    feats["ipdevos_gap_prev"] = d1

    feats["hour"] = df["click_time"].dt.hour.astype("int16")
    for c in config.CATEGORICAL:
        feats[c] = df[c].astype("int32")
    return feats
