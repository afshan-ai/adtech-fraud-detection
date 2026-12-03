import pandas as pd

from adfraud.data.simulator import simulate
from adfraud.features.build import build_features, prev_gaps, window_count


def _df(ips, secs):
    return pd.DataFrame({
        "ip": ips, "app": 1, "device": 1, "os": 1, "channel": 1,
        "click_time": pd.Timestamp("2017-11-06") + pd.to_timedelta(secs, unit="s"),
    })


def test_window_count_counts_only_earlier_clicks():
    df = _df([7, 7, 7, 7], [0, 10, 20, 4000])
    assert window_count(df, ["ip"], 3600).tolist() == [0, 1, 2, 0]
    assert window_count(df, ["ip"], 60).tolist() == [0, 1, 2, 0]


def test_different_keys_do_not_mix():
    df = _df([1, 2, 1, 2], [0, 5, 10, 15])
    assert window_count(df, ["ip"], 3600).tolist() == [0, 0, 1, 1]


def test_prev_gaps():
    df = _df([1, 1, 1], [0, 30, 100])
    g1, g2 = prev_gaps(df, ["ip"])
    assert pd.isna(g1[0]) and g1[1] == 30 and g1[2] == 70
    assert pd.isna(g2[0]) and pd.isna(g2[1]) and g2[2] == 30


def test_no_future_leakage():
    """Features of the first k rows must not change when the future is removed."""
    df = simulate(n_human_clicks=5_000, seed=1)
    k = len(df) // 2
    full = build_features(df).iloc[:k].reset_index(drop=True)
    past_only = build_features(df.iloc[:k].reset_index(drop=True))
    pd.testing.assert_frame_equal(full, past_only, check_dtype=False)
