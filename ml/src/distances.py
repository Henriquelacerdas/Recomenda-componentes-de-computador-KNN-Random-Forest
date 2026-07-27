"""
Métricas de distância usadas para localizar candidatos (KNN) no espaço de
Z-Scores do usuário. Centralizado aqui para que o mesmo conjunto de métricas
seja usado tanto no pipeline de recomendação quanto no relatório comparativo.
"""
import numpy as np
from scipy.spatial.distance import chebyshev, cityblock, cosine, euclidean, mahalanobis

# Ordem também define a ordem das linhas nas tabelas do relatório.
DISTANCE_METRICS = ["euclidean", "manhattan", "chebyshev", "cosine", "mahalanobis"]

METRIC_LABELS = {
    "euclidean": "Euclidiana",
    "manhattan": "Manhattan",
    "chebyshev": "Chebyshev",
    "cosine": "Cosseno",
    "mahalanobis": "Mahalanobis",
}


def compute_distance(u: np.ndarray, v: np.ndarray, metric: str, cov_inv: np.ndarray = None) -> float:
    """Calcula a distância entre dois vetores de features segundo a métrica escolhida."""
    if metric == "euclidean":
        return float(euclidean(u, v))
    if metric == "manhattan":
        return float(cityblock(u, v))
    if metric == "chebyshev":
        return float(chebyshev(u, v))
    if metric == "cosine":
        # Vetor nulo torna o cosseno indefinido (divisão por zero) — trata como distância máxima.
        if not np.any(u) or not np.any(v):
            return 1.0
        return float(cosine(u, v))
    if metric == "mahalanobis":
        if cov_inv is None:
            raise ValueError("Distância de Mahalanobis requer a matriz de covariância inversa (cov_inv).")
        return float(mahalanobis(u, v, cov_inv))
    raise ValueError(f"Métrica de distância desconhecida: {metric}")


def compute_distances_batch(user_profile: np.ndarray, X: np.ndarray, metric: str, cov_inv: np.ndarray = None) -> np.ndarray:
    """Aplica compute_distance entre user_profile e cada linha de X."""
    return np.array([compute_distance(user_profile, x, metric, cov_inv) for x in X])
