import numpy as np
import pandas as pd

from .distances import compute_distances_batch
from .preprocessing import FEATURE_COLS


def extract_user_profile(cart_ids: list[str], df: pd.DataFrame) -> np.ndarray:
    """
    Calcula o vetor de perfil do usuário: média dos Z-Scores dos itens no carrinho.
    Representa o segmento de consumo (Premium, Custo-Benefício, etc.).
    """
    cart_df = df.loc[df.index.isin(cart_ids), FEATURE_COLS]
    return cart_df.mean(axis=0).values  # vetor 3D


def compute_covariance_matrix(df: pd.DataFrame) -> np.ndarray:
    """
    Calcula a matriz de covariância dos Z-Scores em todo o dataset.
    Usada para normalizar as correlações entre features na distância de Mahalanobis.
    """
    X = df[FEATURE_COLS].values
    return np.cov(X.T)


def find_candidates(
    user_profile: np.ndarray,
    target_category: str,
    df: pd.DataFrame,
    cart_ids: list[str],
    k: int = 15,
    cov_matrix: np.ndarray = None,
    metric: str = "mahalanobis",
) -> pd.DataFrame:
    """
    Filtra o dataset pela categoria alvo e retorna os k produtos cujo vetor Z-Score
    é mais próximo do perfil do usuário segundo a métrica de distância escolhida,
    excluindo itens já no carrinho.

    Métricas suportadas: euclidean, manhattan, chebyshev, cosine, mahalanobis
    (ver src/distances.py). Mahalanobis leva em conta correlações entre features
    (price, popularity, efficiency) — se dois features são correlacionados, a
    distância não os penaliza duplamente; as demais métricas tratam as features
    como independentes.
    """
    cat_df = df[df["categoria"] == target_category].copy()
    cat_df = cat_df[~cat_df.index.isin(cart_ids)]

    if cat_df.empty:
        return pd.DataFrame()

    X_cat = cat_df[FEATURE_COLS].values

    cov_inv = None
    if metric == "mahalanobis":
        # Se não receber matriz de covariância, usa a do dataset inteiro como fallback
        if cov_matrix is None:
            cov_matrix = compute_covariance_matrix(df)
        try:
            cov_inv = np.linalg.inv(cov_matrix)
        except np.linalg.LinAlgError:
            # Se matriz singular, regulariza adicionando pequena diagonal
            cov_inv = np.linalg.inv(cov_matrix + np.eye(cov_matrix.shape[0]) * 1e-6)

    distances = compute_distances_batch(user_profile, X_cat, metric, cov_inv)

    # Ordena e retorna os k mais próximos
    top_k_indices = np.argsort(distances)[:min(k, len(distances))]

    result = cat_df.iloc[top_k_indices].copy()
    result["knn_distance"] = distances[top_k_indices]
    result = result.sort_values("knn_distance")

    return result
