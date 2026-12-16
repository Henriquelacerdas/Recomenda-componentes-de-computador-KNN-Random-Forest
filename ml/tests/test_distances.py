import numpy as np
import pytest

from src.distances import DISTANCE_METRICS, compute_distance, compute_distances_batch


def test_known_values():
    u, v = np.array([0.0, 0.0, 0.0]), np.array([3.0, 4.0, 0.0])
    assert compute_distance(u, v, "euclidean") == pytest.approx(5.0)
    assert compute_distance(u, v, "manhattan") == pytest.approx(7.0)
    assert compute_distance(u, v, "chebyshev") == pytest.approx(4.0)


def test_cosine_ignores_magnitude_and_handles_zero_vector():
    u = np.array([1.0, 2.0, 3.0])
    assert compute_distance(u, 5 * u, "cosine") == pytest.approx(0.0, abs=1e-12)
    assert compute_distance(np.zeros(3), u, "cosine") == 1.0


def test_mahalanobis_equals_euclidean_with_identity_covariance():
    u, v = np.array([1.0, 0.0, 2.0]), np.array([0.0, 1.0, 0.0])
    assert compute_distance(u, v, "mahalanobis", np.eye(3)) == pytest.approx(compute_distance(u, v, "euclidean"))


def test_mahalanobis_requires_cov_inv_and_unknown_metric_fails():
    u = np.ones(3)
    with pytest.raises(ValueError):
        compute_distance(u, u, "mahalanobis")
    with pytest.raises(ValueError):
        compute_distance(u, u, "minkowski")


def test_batch_shape_for_every_metric():
    X = np.random.default_rng(0).normal(size=(10, 3))
    for m in DISTANCE_METRICS:
        out = compute_distances_batch(np.ones(3), X, m, np.eye(3))
        assert out.shape == (10,)
