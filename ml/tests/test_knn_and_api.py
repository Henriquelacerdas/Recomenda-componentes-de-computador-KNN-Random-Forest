import numpy as np

from src.knn_model import extract_user_profile, find_candidates
from src.preprocessing import FEATURE_COLS


def _some_ids(df, n=2):
    return [str(i) for i in df.index[:n]]


def test_user_profile_is_mean_of_cart_zscores(df):
    ids = _some_ids(df, 3)
    assert np.allclose(extract_user_profile(ids, df), df.loc[ids, FEATURE_COLS].mean().values)


def test_candidates_exclude_cart_and_are_sorted_by_distance(df):
    cart = _some_ids(df, 2)
    profile = extract_user_profile(cart, df)
    cat = df.loc[cart[0], "categoria"]
    for metric in ("euclidean", "cosine", "mahalanobis"):
        res = find_candidates(profile, cat, df, cart, k=15, metric=metric)
        assert len(res) == 15
        assert not res.index.isin(cart).any()
        assert res["knn_distance"].is_monotonic_increasing


def test_api_ok_default_metric(client, df):
    r = client.post("/recommendations/ml", json={"cartProductIds": _some_ids(df), "topN": 3})
    assert r.status_code == 200
    body = r.json()
    assert body["distanceMetric"] == "mahalanobis"
    assert "Cooler e ventoinhas" not in body["recommendationsByCategory"]
    assert all(len(v) <= 3 for v in body["recommendationsByCategory"].values())


def test_api_accepts_each_distance_metric(client, df):
    for m in ("euclidean", "manhattan", "chebyshev", "cosine", "mahalanobis"):
        r = client.post("/recommendations/ml", json={"cartProductIds": _some_ids(df), "distanceMetric": m})
        assert r.status_code == 200 and r.json()["distanceMetric"] == m


def test_api_validation_errors(client, df):
    assert client.post("/recommendations/ml", json={"cartProductIds": []}).status_code == 400
    assert client.post("/recommendations/ml", json={"cartProductIds": ["nao-existe"]}).status_code == 400
    assert client.post("/recommendations/ml", json={"cartProductIds": _some_ids(df), "topN": 0}).status_code == 400
    assert client.post(
        "/recommendations/ml", json={"cartProductIds": _some_ids(df), "distanceMetric": "minkowski"}
    ).status_code == 400
