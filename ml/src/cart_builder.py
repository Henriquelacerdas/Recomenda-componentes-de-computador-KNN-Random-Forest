"""
Monta carrinhos de exemplo, variados e reprodutíveis, para o relatório
comparativo (src/report.py).

Cada perfil define um "alvo" de price_zscore (o quão premium/econômico é o
segmento) e um conjunto de categorias que compõem o carrinho. Para cada
categoria do perfil, escolhe-se o produto real do dataset cujo price_zscore
está mais próximo do alvo — isso monta um carrinho coerente (todas as peças
do mesmo patamar de preço) sem depender de nomes de produtos específicos,
tornando o script robusto a mudanças no CSV de origem.
"""
import pandas as pd

CART_PROFILES = [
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


def _closest_product_id(df: pd.DataFrame, category: str, target_zscore: float, exclude_ids: set) -> str | None:
    cat_df = df[(df["categoria"] == category) & (~df.index.isin(exclude_ids))]
    if cat_df.empty:
        return None
    return (cat_df["price_zscore"] - target_zscore).abs().idxmin()


def build_sample_carts(df: pd.DataFrame, n: int = 10) -> list[dict]:
    """
    Retorna uma lista de até n carrinhos: [{"label": str, "items": [(id, row), ...]}, ...]
    """
    carts = []
    for profile in CART_PROFILES[:n]:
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
