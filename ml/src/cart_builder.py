"""
Monta carrinhos de exemplo, variados e reprodutíveis, para o relatório
comparativo (src/report.py).

Existem 10 arquétipos de perfil de consumo (BASE_PROFILES), cada um com um
"alvo" de price_zscore (o quão premium/econômico é o segmento) e um conjunto
de categorias que compõem o carrinho. Para gerar um número maior de carrinhos
(ex.: 100), cada arquétipo é replicado em várias variações: o alvo de preço é
levemente perturbado (jitter) e o conjunto de categorias é parcialmente
alterado (uma categoria pode ser removida ou trocada por outra). Tudo é
determinístico dada a mesma seed, então a mesma execução sempre produz os
mesmos carrinhos.

Para cada categoria do perfil, escolhe-se o produto real do dataset cujo
price_zscore está mais próximo do alvo — isso monta um carrinho coerente
(todas as peças do mesmo patamar de preço) sem depender de nomes de produtos
específicos, tornando o script robusto a mudanças no CSV de origem.
"""
import random

import pandas as pd

ALL_CATEGORIES = [
    "Processador (CPU)",
    "Placa-mãe",
    "Memória RAM",
    "Placa de vídeo (GPU)",
    "Armazenamento (SSD ou HD)",
    "Fonte de alimentação",
    "Gabinete",
]

BASE_PROFILES = [
    {
        "label": "Home Office / Entrada",
        "target_zscore": -1.5,
        "categories": ["Processador (CPU)", "Memória RAM", "Armazenamento (SSD ou HD)"],
    },
    {
        "label": "Gamer Iniciante",
        "target_zscore": -0.6,
        "categories": ["Processador (CPU)", "Placa de vídeo (GPU)", "Memória RAM", "Fonte de alimentação"],
    },
    {
        "label": "Gamer Intermediário",
        "target_zscore": 0.0,
        "categories": ["Processador (CPU)", "Placa-mãe", "Placa de vídeo (GPU)", "Memória RAM"],
    },
    {
        "label": "Gamer Avançado",
        "target_zscore": 0.8,
        "categories": ["Processador (CPU)", "Placa-mãe", "Placa de vídeo (GPU)", "Memória RAM", "Armazenamento (SSD ou HD)"],
    },
    {
        "label": "Workstation Criador de Conteúdo",
        "target_zscore": 1.0,
        "categories": ["Processador (CPU)", "Memória RAM", "Armazenamento (SSD ou HD)", "Placa de vídeo (GPU)"],
    },
    {
        "label": "Streaming / Live",
        "target_zscore": 0.7,
        "categories": ["Processador (CPU)", "Placa de vídeo (GPU)", "Memória RAM", "Gabinete"],
    },
    {
        "label": "Silencioso / Compacto",
        "target_zscore": -0.2,
        "categories": ["Processador (CPU)", "Gabinete", "Fonte de alimentação", "Memória RAM"],
    },
    {
        "label": "Entusiasta Overclock",
        "target_zscore": 1.5,
        "categories": ["Processador (CPU)", "Placa-mãe", "Memória RAM"],
    },
    {
        "label": "Mineração / Compute",
        "target_zscore": 1.2,
        "categories": ["Placa de vídeo (GPU)", "Fonte de alimentação", "Placa-mãe"],
    },
    {
        "label": "Premium Extremo",
        "target_zscore": 2.5,
        "categories": ["Processador (CPU)", "Placa-mãe", "Placa de vídeo (GPU)", "Memória RAM", "Armazenamento (SSD ou HD)"],
    },
]


def _generate_profiles(n: int, seed: int = 42) -> list[dict]:
    """
    Expande os 10 arquétipos de BASE_PROFILES em n variações determinísticas.
    """
    rng = random.Random(seed)
    base_count = len(BASE_PROFILES)
    variants_per_base = -(-n // base_count)  # ceil division

    profiles = []
    for base in BASE_PROFILES:
        for variant_idx in range(variants_per_base):
            if len(profiles) >= n:
                break

            target_zscore = base["target_zscore"] + rng.gauss(0, 0.35)

            categories = set(base["categories"])
            if len(categories) > 3 and rng.random() < 0.4:
                categories.discard(rng.choice(sorted(categories)))
            extra_pool = [c for c in ALL_CATEGORIES if c not in categories]
            if extra_pool and rng.random() < 0.4:
                categories.add(rng.choice(extra_pool))

            profiles.append({
                "label": f"{base['label']} #{variant_idx + 1:02d}",
                "target_zscore": target_zscore,
                "categories": sorted(categories),
            })
        if len(profiles) >= n:
            break

    return profiles[:n]


def _closest_product_id(df: pd.DataFrame, category: str, target_zscore: float, exclude_ids: set) -> str | None:
    cat_df = df[(df["categoria"] == category) & (~df.index.isin(exclude_ids))]
    if cat_df.empty:
        return None
    return (cat_df["price_zscore"] - target_zscore).abs().idxmin()


def build_sample_carts(df: pd.DataFrame, n: int = 100, seed: int = 42) -> list[dict]:
    """
    Retorna uma lista de n carrinhos: [{"label": str, "items": [(id, row), ...]}, ...]

    Cada carrinho é uma variação determinística de um dos 10 arquétipos em
    BASE_PROFILES (mesma seed → mesmos carrinhos entre execuções).
    """
    profiles = _generate_profiles(n, seed=seed)
    carts = []
    for profile in profiles:
        exclude_ids: set = set()
        items = []
        for category in profile["categories"]:
            pid = _closest_product_id(df, category, profile["target_zscore"], exclude_ids)
            if pid is None:
                continue
            exclude_ids.add(pid)
            items.append((pid, df.loc[pid]))
        carts.append({"label": profile["label"], "items": items})
    return carts
