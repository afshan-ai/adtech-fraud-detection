from adfraud.data.simulator import simulate


def test_schema_and_labels():
    df = simulate(n_human_clicks=5_000, seed=0)
    needed = {"ip", "app", "device", "os", "channel", "click_time",
              "is_attributed", "is_bot", "bot_type"}
    assert needed <= set(df.columns)
    assert df["click_time"].is_monotonic_increasing
    assert set(df["bot_type"]) == {"human", "burst", "farm", "spam", "slow"}
    assert set(df["is_bot"].unique()) == {0, 1}


def test_slow_bots_only_appear_late():
    df = simulate(n_human_clicks=5_000, seed=0, novel_from=0.8)
    cut = df["click_time"].min() + (df["click_time"].max() - df["click_time"].min()) * 0.75
    assert not (df.loc[df["bot_type"] == "slow", "click_time"] < cut).any()
