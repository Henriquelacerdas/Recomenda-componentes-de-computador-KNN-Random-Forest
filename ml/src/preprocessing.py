from pathlib import Path

import numpy as np
import pandas as pd

CSV_PATH = Path(__file__).resolve().parents[2] / "ComponentesPC_Scraper_DataSet.csv"

CATEGORY_MAP = {
    "Placas Base":           "Placa-mãe",
    "Procesadores":          "Processador (CPU)",
    "Memoria RAM":           "Memória RAM",
    "Tarjetas graficas":     "Placa de vídeo (GPU)",
    "Discos Duros":          "Armazenamento (SSD ou HD)",
    "Fuentes Alimentacion":  "Fonte de alimentação",
    "Torres":                "Gabinete",
}

# "Cooler e ventoinhas" foi removida: nenhuma categoria do CSV mapeia para ela,
# então ela nunca teria produtos (só gerava listas vazias na API).
ALLOWED_CATEGORIES = set(CATEGORY_MAP.values())

# Moeda dos preços do dataset. O CSV não declara a moeda; as lojas (PcComponentes
# e PcBox) são espanholas, então os valores são tratados como euros.
CURRENCY_SYMBOL = "€"

# Features usadas pelo KNN (perfil do usuário = média desses 3 z-scores)
FEATURE_COLS = ["price_zscore", "popularity_zscore", "efficiency_index"]

# Features usadas pelo Random Forest.
# IMPORTANTE: não incluir "score" nem "reviews" brutos aqui — o alvo sintético
# (random_forest_model.make_synthetic_target) é derivado exatamente dessas duas
# colunas. Se elas também fossem features de entrada, o modelo apenas
# reconstruiria a regra do alvo em vez de aprender um padrão (vazamento de dado,
# o que explicava a acurácia de ~99,9% antes desse ajuste).
RF_FEATURE_COLS = ["price_zscore", "popularity_zscore", "efficiency_index"]


def load_data() -> pd.DataFrame:
    df = pd.read_csv(CSV_PATH)

    # Mapeia categorias espanhol → português e filtra apenas as permitidas
    df["categoria"] = df["category"].map(CATEGORY_MAP)
    df = df[df["categoria"].notna()].copy()

    # Deduplica: mesmo produto pode aparecer várias vezes (scraping em datas diferentes)
    # Mantém a entrada com maior score para cada (name, category)
    df = (
        df.sort_values("score", ascending=False)
          .drop_duplicates(subset=["name", "category"])
          .reset_index(drop=True)
    )

    df.index = df.index.astype(str)
    df.index.name = "id_produto"

    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Cria features de Z-Score relativas à categoria.
    Todos os valores NaN (std=0 ou price=0) são preenchidos com 0.
    """
    out = df.copy()

    def _zscore_by_cat(series: pd.Series, cat_series: pd.Series) -> pd.Series:
        mean = series.groupby(cat_series).transform("mean")
        std  = series.groupby(cat_series).transform("std").replace(0, np.nan)
        return ((series - mean) / std).fillna(0.0)

    out["price_zscore"]      = _zscore_by_cat(out["price"],   out["categoria"])
    out["popularity_zscore"] = _zscore_by_cat(out["reviews"], out["categoria"])

    # Eficiência = score / price (custo-benefício); evita divisão por zero
    out["efficiency_index_raw"] = out["score"] / out["price"].replace(0, np.nan)
    out["efficiency_index"]     = _zscore_by_cat(out["efficiency_index_raw"].fillna(0), out["categoria"])
    out.drop(columns=["efficiency_index_raw"], inplace=True)

    return out
