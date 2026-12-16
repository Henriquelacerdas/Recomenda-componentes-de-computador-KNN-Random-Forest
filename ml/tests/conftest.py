import pytest

from src import pipeline
from src.preprocessing import RF_FEATURE_COLS, engineer_features, load_data
from src.random_forest_model import RandomForestModel, make_synthetic_target


@pytest.fixture(scope="session")
def df():
    return engineer_features(load_data())


@pytest.fixture(scope="session")
def rf(df):
    """RF treinado em memória (não toca em models/random_forest.joblib)."""
    model = RandomForestModel(n_estimators=20, max_depth=6)
    model.fit(df[RF_FEATURE_COLS].values, make_synthetic_target(df), feature_columns=RF_FEATURE_COLS)
    return model


@pytest.fixture()
def client(df, rf, monkeypatch):
    from fastapi.testclient import TestClient

    from src import api

    monkeypatch.setattr(pipeline, "_df_cache", df)
    monkeypatch.setattr(pipeline, "_rf_cache", rf)
    monkeypatch.setattr(pipeline, "_cov_matrix_cache", None)
    monkeypatch.setattr(api, "_valid_ids", None)
    return TestClient(api.app)
