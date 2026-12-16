"""
Script de treino completo.
Executa: preprocessing + feature engineering → Random Forest → salva modelo → sanity test.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.preprocessing import RF_FEATURE_COLS, engineer_features, load_data
from src.random_forest_model import RandomForestModel, make_synthetic_target
from src.evaluation import evaluate_baselines, print_baselines
from src.report import run_multi_cart_demo


def main():
    print("=== Carregando e processando dados ===")
    df_raw = load_data()
    df = engineer_features(df_raw)
    print(f"  {len(df)} produtos únicos carregados.")
    print(f"  Categorias: {sorted(df['categoria'].unique())}")

    print("\n=== Construindo target e features ===")
    y = make_synthetic_target(df)
    X = df[RF_FEATURE_COLS].values
    print(f"  Feature matrix: {X.shape}")
    print(f"  Recomendados (target=1): {y.sum()} / {len(y)}")

    print("\n=== Treinando Random Forest ===")
    rf = RandomForestModel(n_estimators=100, max_depth=8)
    rf.fit(X, y, feature_columns=RF_FEATURE_COLS)
    rf.save()
    print_baselines(evaluate_baselines(X, y, df, rf_accuracy=rf.test_accuracy))
    print("  Modelo salvo em models/random_forest.joblib")

    # =========================================================================
    # DEMONSTRAÇÃO COMPARATIVA
    # Monta 100 carrinhos variados e, para cada um, compara as recomendações
    # geradas com 5 métricas de distância diferentes (KNN) + Random Forest.
    # Ao final, compara a qualidade média de cada métrica entre todos os carrinhos.
    # =========================================================================
    run_multi_cart_demo(df, rf, n_carts=100, top_n=3)

    print("\n=== Treino e demonstração concluídos ===")


if __name__ == "__main__":
    main()
