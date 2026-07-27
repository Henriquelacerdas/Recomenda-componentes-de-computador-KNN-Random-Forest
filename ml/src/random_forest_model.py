from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

MODELS_DIR = Path(__file__).resolve().parents[1] / "models"


def make_synthetic_target(df: pd.DataFrame) -> pd.Series:
    # REGRA DIDÁTICA — não é lógica de negócio real.
    # Produto "bom" = score alto (≥ 8.0 numa escala 0-10) E número de avaliações
    # acima da mediana da própria categoria (prova social mínima).
    med_reviews_cat = df.groupby("categoria")["reviews"].transform("median")
    return ((df["score"] >= 8.0) & (df["reviews"] >= med_reviews_cat)).astype(int)


class RandomForestModel:
    def __init__(self, n_estimators: int = 100, max_depth: int = 8, random_state: int = 42):
        self.clf = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=random_state,
            n_jobs=-1,
        )
        self._feature_columns: list = []

    def fit(self, X: np.ndarray, y: pd.Series, feature_columns: list) -> "RandomForestModel":
        self._feature_columns = feature_columns
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, stratify=y, random_state=42
        )
        self.clf.fit(X_train, y_train)
        y_pred = self.clf.predict(X_test)
        print(f"\nAccuracy: {accuracy_score(y_test, y_pred):.4f}")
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
    def load() -> "RandomForestModel":
        return joblib.load(MODELS_DIR / "random_forest.joblib")
