import numpy as np
import pytest

from src.evaluation import evaluate_baselines
from src.preprocessing import RF_FEATURE_COLS
from src.random_forest_model import RandomForestModel, make_synthetic_target, synthetic_target_proba


def test_target_is_reproducible_and_binary(df):
    a, b = make_synthetic_target(df), make_synthetic_target(df)
    assert a.equals(b)
    assert set(a.unique()) <= {0, 1}


def test_target_probability_is_bounded_and_never_deterministic(df):
    p = synthetic_target_proba(df)
    assert p.min() >= 0.05 and p.max() <= 0.95  # acurácia ~100% é impossível


def test_rf_accuracy_does_not_exceed_theoretical_ceiling_by_much(df, rf):
    y = make_synthetic_target(df)
    res = evaluate_baselines(df[RF_FEATURE_COLS].values, y, df, rf_accuracy=rf.test_accuracy)
    # Folga de 5 p.p. por variação amostral do conjunto de teste (781 itens).
    assert rf.test_accuracy <= res["theoretical_ceiling"] + 0.05
    assert res["majority_accuracy"] < rf.test_accuracy


def test_load_rejects_model_trained_with_other_features(rf, tmp_path, monkeypatch):
    import joblib

    from src import random_forest_model as m

    bad = RandomForestModel(n_estimators=2)
    bad._feature_columns = ["price_zscore", "popularity_zscore", "efficiency_index", "score", "reviews"]
    monkeypatch.setattr(m, "MODELS_DIR", tmp_path)
    joblib.dump(bad, tmp_path / "random_forest.joblib")
    with pytest.raises(RuntimeError):
        RandomForestModel.load(expected_features=RF_FEATURE_COLS)
