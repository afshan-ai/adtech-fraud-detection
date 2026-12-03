from adfraud.data.simulator import simulate
from adfraud.models.train import run_experiment


def test_model_beats_rule_baseline_on_simulated_data():
    df = simulate(n_human_clicks=40_000, seed=3)
    results, *_ = run_experiment(df, "is_bot")
    assert results["gbm"]["pr_auc"] > results["rule"]["pr_auc"]
    assert results["rows"]["train"] > 0 and results["rows"]["test"] > 0
