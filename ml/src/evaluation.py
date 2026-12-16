"""
Avaliação honesta do Random Forest sobre o alvo SINTÉTICO.

O alvo é derivado de `score` e `reviews` (ver random_forest_model.py), então
uma acurácia isolada não diz muito. Este módulo dá três pontos de referência:

  - baseline "classe majoritária": quanto se acerta sem aprender nada;
  - baseline "regressão logística" nos mesmos 3 z-scores: um modelo linear
    simples; se o RF não ganha dele, a complexidade extra não se justifica;
  - TETO teórico: acurácia máxima possível para qualquer modelo que conheça a
    regra exata do alvo, dada a aleatoriedade (ruído) do sorteio do rótulo —
    mean(max(p, 1 - p)). Um modelo acima do teto indicaria vazamento ou sorte
    no conjunto de teste.

Tudo usa a MESMA divisão 80/20 estratificada (random_state=42) do treino.
"""
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

from .random_forest_model import synthetic_target_proba


def evaluate_baselines(X: np.ndarray, y: pd.Series, df: pd.DataFrame, rf_accuracy: float = None) -> dict:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    majority = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
    logreg = LogisticRegression(max_iter=1000).fit(X_train, y_train)

    proba = synthetic_target_proba(df).values
    ceiling = float(np.mean(np.maximum(proba, 1 - proba)))

    result = {
        "majority_accuracy": float(accuracy_score(y_test, majority.predict(X_test))),
        "logreg_accuracy": float(accuracy_score(y_test, logreg.predict(X_test))),
        "theoretical_ceiling": ceiling,
        "rf_accuracy": rf_accuracy,
    }
    return result


def print_baselines(result: dict) -> None:
    print("\n=== Referências de avaliação (mesmo split 80/20) ===")
    print(f"  Baseline classe majoritária : {result['majority_accuracy']:.4f}")
    print(f"  Baseline regressão logística: {result['logreg_accuracy']:.4f}")
    if result.get("rf_accuracy") is not None:
        print(f"  Random Forest               : {result['rf_accuracy']:.4f}")
    print(f"  Teto teórico (alvo ruidoso) : {result['theoretical_ceiling']:.4f}")
    print("  (alvo sintético: o teto mostra o máximo possível mesmo conhecendo a regra do alvo)")
