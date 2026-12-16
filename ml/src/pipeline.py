import numpy as np
import pandas as pd

from .knn_model import compute_covariance_matrix, extract_user_profile, find_candidates
from .distances import DISTANCE_METRICS
from .preprocessing import ALLOWED_CATEGORIES, RF_FEATURE_COLS, engineer_features, load_data
from .random_forest_model import RandomForestModel

_df_cache: pd.DataFrame = None
_rf_cache: RandomForestModel = None
_cov_matrix_cache: np.ndarray = None


def _get_df() -> pd.DataFrame:
    global _df_cache
    if _df_cache is None:
        _df_cache = engineer_features(load_data())
    return _df_cache


def _get_rf() -> RandomForestModel:
    global _rf_cache
    if _rf_cache is None:
        _rf_cache = RandomForestModel.load(expected_features=RF_FEATURE_COLS)
    return _rf_cache


def _get_cov_matrix() -> np.ndarray:
    global _cov_matrix_cache
    if _cov_matrix_cache is None:
        _cov_matrix_cache = compute_covariance_matrix(_get_df())
    return _cov_matrix_cache


def _recommend_for_category(
    user_profile: np.ndarray,
    target_category: str,
    df: pd.DataFrame,
    cart_product_ids: list[str],
    rf: RandomForestModel,
    cov_matrix: np.ndarray,
    top_n: int,
    metric: str = "mahalanobis",
) -> list[dict]:
    """
    Roda KNN (métrica configurável; padrão Mahalanobis) + Random Forest para uma única categoria alvo
    e retorna a lista de recomendações ranqueadas (pode ser vazia).
    """
    candidates_df = find_candidates(
        user_profile,
        target_category,
        df,
        cart_product_ids,
        k=15,
        cov_matrix=cov_matrix,
        metric=metric,
    )
    if candidates_df.empty:
        return []

    X = candidates_df[RF_FEATURE_COLS].values
    probas = rf.predict_proba(X)
    recommendation_scores = probas[:, 1] if probas.shape[1] > 1 else probas[:, 0]

    candidates_df = candidates_df.copy()
    candidates_df["recommendation_score"] = recommendation_scores
    candidates_df = candidates_df.sort_values("recommendation_score", ascending=False)

    results = []
    for id_produto, row in candidates_df.head(top_n).iterrows():
        results.append({
            "id_produto": str(id_produto),
            "name": row["name"],
            "categoria": row["categoria"],
            "price": round(float(row["price"]), 2),
            "score": float(row["score"]),
            "reviews": int(row["reviews"]),
            "image_url": row["image_url"] if isinstance(row.get("image_url"), str) else None,
            "knn_distance": round(float(row["knn_distance"]), 4),
            "recommendation_score": round(float(row["recommendation_score"]), 4),
        })
    return results


def recommend(
    cart_product_ids: list[str],
    top_n: int = 5,
    metric: str = "mahalanobis",
) -> dict:
    """
    Pipeline completo, executado para TODAS as categorias permitidas:
      1. Extrai perfil do usuário (vetor Z-Score médio do carrinho)
      2. Para cada categoria permitida, inclusive as já presentes no carrinho:
         a. KNN (métrica escolhida; padrão Mahalanobis) busca os 15 candidatos mais próximos do perfil
         b. RandomForest ranqueia os candidatos por probabilidade de recomendação
      3. Retorna top_n produtos por categoria, agrupados por categoria
    """
    if metric not in DISTANCE_METRICS:
        raise ValueError(f"Métrica desconhecida: {metric}. Use uma de {DISTANCE_METRICS}.")

    df = _get_df()
    rf = _get_rf()
    cov_matrix = _get_cov_matrix()

    unknown_ids = [pid for pid in cart_product_ids if pid not in df.index]
    if unknown_ids:
        raise ValueError(f"IDs não encontrados no dataset: {unknown_ids}")

    # Passo 1: perfil do usuário
    user_profile = extract_user_profile(cart_product_ids, df)

    recommendations_by_category = {}
    for category in sorted(ALLOWED_CATEGORIES):
        recommendations_by_category[category] = _recommend_for_category(
            user_profile, category, df, cart_product_ids, rf, cov_matrix, top_n, metric
        )

    return {
        "distanceMetric": metric,
        "userProfile": _profile_dict(user_profile),
        "recommendationsByCategory": recommendations_by_category,
    }


def _profile_dict(profile: np.ndarray) -> dict:
    return {
        "price_zscore":      round(float(profile[0]), 4),
        "popularity_zscore": round(float(profile[1]), 4),
        "efficiency_index":  round(float(profile[2]), 4),
    }


def recommend_flat(
    cart_product_ids: list[str],
    metric: str = "mahalanobis",
    top_n: int = 3,
    df: pd.DataFrame = None,
    rf: RandomForestModel = None,
    cov_matrix: np.ndarray = None,
) -> dict:
    """
    Variante de `recommend()` que NÃO agrupa por categoria: roda KNN (com a
    métrica de distância escolhida) + Random Forest em todas as categorias
    permitidas, junta todos os candidatos num único pool e retorna o top_n
    global por probabilidade do Random Forest.

    Usada pelo relatório comparativo (src/report.py) para colocar diferentes
    métricas de distância lado a lado sobre o mesmo carrinho.

    Retorna também duas métricas de qualidade da recomendação:
      - mean_error: distância média (no espaço da métrica escolhida) entre o
        perfil do usuário e os itens recomendados — quanto menor, mais "perto"
        do perfil estão os produtos escolhidos. Escala própria de cada métrica,
        não comparável diretamente entre métricas diferentes.
      - mean_confidence: probabilidade média atribuída pelo Random Forest aos
        itens recomendados (0 a 1) — comparável entre métricas, pois vem do
        mesmo classificador treinado uma única vez.
      - mean_product_score: nota média (0 a 10) dos produtos recomendados,
        também comparável entre métricas.
    """
    df = df if df is not None else _get_df()
    rf = rf if rf is not None else _get_rf()
    cov_matrix = cov_matrix if cov_matrix is not None else _get_cov_matrix()

    unknown_ids = [pid for pid in cart_product_ids if pid not in df.index]
    if unknown_ids:
        raise ValueError(f"IDs não encontrados no dataset: {unknown_ids}")

    user_profile = extract_user_profile(cart_product_ids, df)

    all_candidates = []
    for category in sorted(ALLOWED_CATEGORIES):
        candidates_df = find_candidates(
            user_profile,
            category,
            df,
            cart_product_ids,
            k=15,
            cov_matrix=cov_matrix,
            metric=metric,
        )
        if candidates_df.empty:
            continue

        X = candidates_df[RF_FEATURE_COLS].values
        probas = rf.predict_proba(X)
        recommendation_scores = probas[:, 1] if probas.shape[1] > 1 else probas[:, 0]

        candidates_df = candidates_df.copy()
        candidates_df["recommendation_score"] = recommendation_scores
        all_candidates.append(candidates_df)

    if not all_candidates:
        return {
            "metric": metric,
            "items": [],
            "mean_error": None,
            "mean_confidence": None,
            "mean_product_score": None,
        }

    combined = pd.concat(all_candidates).sort_values("recommendation_score", ascending=False)
    top = combined.head(top_n)

    items = []
    for id_produto, row in top.iterrows():
        items.append({
            "id_produto": str(id_produto),
            "name": row["name"],
            "categoria": row["categoria"],
            "price": round(float(row["price"]), 2),
            "score": float(row["score"]),
            "knn_distance": round(float(row["knn_distance"]), 4),
            "recommendation_score": round(float(row["recommendation_score"]), 4),
        })

    return {
        "metric": metric,
        "items": items,
        "mean_error": round(float(top["knn_distance"].mean()), 4),
        "mean_confidence": round(float(top["recommendation_score"].mean()), 4),
        "mean_product_score": round(float(top["score"].mean()), 4),
    }
