from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

MODELS_DIR = Path(__file__).resolve().parents[1] / "models"


def make_synthetic_target(df: pd.DataFrame, noise: float = 0.15, random_state: int = 42) -> pd.Series:
    """
    REGRA DIDÁTICA — não é lógica de negócio real, e sim um substituto para dado
    de comportamento (cliques/compras) que este PoC não possui.

    Um produto "bom" tem score alto (≥ 8.0) E número de avaliações acima da
    mediana da própria categoria. Só que preferência real nunca é 100%
    determinística — então essa regra vira uma PROBABILIDADE, e o rótulo final
    é sorteado a partir dela (ruído `noise` empurra a probabilidade para perto
    de 50%, simulando incerteza do mundo real).

    Isso é proposital: o alvo depende de "score" e "reviews" brutos, mas essas
    colunas NÃO estão em RF_FEATURE_COLS (ver preprocessing.py) — se estivessem,
    o modelo apenas reconstruiria esta regra em vez de aprender algo a partir
    do perfil (z-scores) dos produtos. Com essa separação + o ruído, uma
    acurácia de ~100% deixa de ser possível mesmo em teoria.
    """
    rng = np.random.default_rng(random_state)
    proba = synthetic_target_proba(df, noise)
    return pd.Series(rng.binomial(1, proba), index=df.index)


def synthetic_target_proba(df: pd.DataFrame, noise: float = 0.15) -> pd.Series:
    """
    Probabilidade (por produto) de o rótulo sintético ser 1, antes do sorteio.

    Exposta separadamente para permitir calcular o TETO teórico de acurácia
    (ver evaluation.py): nenhum modelo, nem um que conheça a regra exata,
    consegue acertar mais do que mean(max(p, 1 - p)).
    """
    med_reviews_cat = df.groupby("categoria")["reviews"].transform("median")

    signal = (
        (df["score"] >= 8.0).astype(float) * 0.5
        + (df["reviews"] >= med_reviews_cat).astype(float) * 0.5
    )
    return np.clip(signal * (1 - noise) + noise / 2, 0.05, 0.95)


class RandomForestModel:
    def __init__(self, n_estimators: int = 100, max_depth: int = 8, random_state: int = 42):
        self.clf = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=random_state,
            n_jobs=-1,
        )
        self._feature_columns: list = []
        self.test_accuracy: float = None

    def fit(self, X: np.ndarray, y: pd.Series, feature_columns: list) -> "RandomForestModel":
        self._feature_columns = feature_columns
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, stratify=y, random_state=42
        )
        self.clf.fit(X_train, y_train)
        y_pred = self.clf.predict(X_test)
        self.test_accuracy = float(accuracy_score(y_test, y_pred))
        print(f"\nAccuracy: {self.test_accuracy:.4f}")
        print(classification_report(y_test, y_pred, target_names=["não recomendado", "recomendado"]))
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.clf.predict_proba(X)

    @property
    def feature_columns(self) -> list:
        return self._feature_columns

    def save(self):
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, MODELS_DIR / "random_forest.joblib")

    @staticmethod
    def load(expected_features: list = None) -> "RandomForestModel":
        """
        Carrega o modelo salvo. Se `expected_features` for informado e o modelo
        tiver sido treinado com outras colunas (ex.: versão antiga, com `score`
        e `reviews` vazando para o RF), falha com uma mensagem clara em vez de
        servir recomendações de um modelo desatualizado.
        """
        path = MODELS_DIR / "random_forest.joblib"
        if not path.exists():
            raise FileNotFoundError(f"Modelo não encontrado em {path}. Rode `python train.py` antes.")
        model = joblib.load(path)
        if expected_features is not None and list(model.feature_columns) != list(expected_features):
            raise RuntimeError(
                f"Modelo salvo foi treinado com {list(model.feature_columns)}, "
                f"mas o código espera {list(expected_features)}. Rode `python train.py` para retreinar."
            )
        return model
