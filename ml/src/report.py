"""
Relatório comparativo em terminal: monta N carrinhos variados, roda a
recomendação híbrida (KNN + Random Forest) com cada métrica de distância
disponível e imprime, por carrinho, uma tabela distância × recomendações.
Ao final, compara a qualidade média de cada métrica de distância.
"""
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from .cart_builder import build_sample_carts
from .distances import DISTANCE_METRICS, METRIC_LABELS
from .preprocessing import CURRENCY_SYMBOL
from .knn_model import compute_covariance_matrix, extract_user_profile
from .pipeline import recommend_flat
from .random_forest_model import RandomForestModel

NAME_COL_WIDTH = 24
REC_COL_WIDTH = NAME_COL_WIDTH + 10  # nome truncado + " €xxxxx"


def _fmt_item(item: dict | None) -> str:
    if item is None:
        return "-"
    name = item["name"]
    if len(name) > NAME_COL_WIDTH:
        name = name[: NAME_COL_WIDTH - 3] + "..."
    return f"{name} {CURRENCY_SYMBOL}{item['price']:.0f}"


def _fmt_float(value) -> str:
    return f"{value:.4f}" if value is not None else "n/d"


def print_cart_section(
    cart: dict,
    idx: int,
    total: int,
    df: pd.DataFrame,
    rf: RandomForestModel,
    cov_matrix: np.ndarray,
    top_n: int = 3,
) -> dict:
    """Imprime a seção completa de um carrinho e retorna as métricas por distância."""
    label = cart["label"]
    items = cart["items"]
    cart_ids = [pid for pid, _ in items]

    print("\n" + "=" * 118)
    print(f"CARRINHO {idx}/{total} — {label}")
    print("=" * 118)

    print("Produtos no carrinho:")
    for pid, row in items:
        name = row["name"][:50]
        print(f"  [{pid:>5}] {name:<50} {row['categoria']:<28} {CURRENCY_SYMBOL}{row['price']:>9.2f}  score={row['score']}")

    user_profile = extract_user_profile(cart_ids, df)
    print(
        f"\nPerfil do usuário (Z-Scores médios do carrinho): "
        f"price={user_profile[0]:+.2f}  popularity={user_profile[1]:+.2f}  efficiency={user_profile[2]:+.2f}"
    )

    print(f"\nRecomendações por métrica de distância (Top {top_n}, rankeadas pelo Random Forest):\n")

    col_headers = "".join(f"{'Rec. ' + str(i):<{REC_COL_WIDTH + 2}}" for i in range(1, top_n + 1))
    header = f"{'Distância':<13}{'Erro Médio':>12}{'Confiança RF':>14}{'Score Prod.':>13}  {col_headers}"
    print(header)
    print("-" * len(header))

    metric_stats = {}
    for metric in DISTANCE_METRICS:
        result = recommend_flat(cart_ids, metric=metric, top_n=top_n, df=df, rf=rf, cov_matrix=cov_matrix)
        metric_stats[metric] = result

        padded_items = result["items"] + [None] * (top_n - len(result["items"]))
        rec_cols = "".join(f"{_fmt_item(it):<{REC_COL_WIDTH + 2}}" for it in padded_items)

        error_str = f"{result['mean_error']:.4f}" if result["mean_error"] is not None else "n/d"
        conf_str = f"{result['mean_confidence']:.4f}" if result["mean_confidence"] is not None else "n/d"
        prod_str = f"{result['mean_product_score']:.4f}" if result["mean_product_score"] is not None else "n/d"

        row = f"{METRIC_LABELS[metric]:<13}{error_str:>12}{conf_str:>14}{prod_str:>13}  {rec_cols}"
        print(row)

    return metric_stats


def print_final_comparison(aggregate: dict) -> None:
    print("\n\n" + "#" * 118)
    print("COMPARATIVO FINAL — Qualidade média da recomendação por métrica de distância")
    print("#" * 118)
    print(
        "\nObs.: 'Erro Médio' está na escala própria de cada métrica (unidades diferentes, NÃO comparável entre linhas)."
        "\n      'Confiança RF' (0-1) e 'Score Produto' (0-10) vêm do mesmo Random Forest e do mesmo dataset em"
        "\n      todas as linhas, portanto SÃO comparáveis entre métricas — são a base do ranking abaixo.\n"
    )

    header = f"{'Distância':<13}{'Erro Médio':>12}{'Confiança RF':>14}{'Score Produto':>15}{'Carrinhos':>12}"
    print(header)
    print("-" * len(header))

    summary = {}
    for metric in DISTANCE_METRICS:
        errors = aggregate[metric]["errors"]
        confidences = aggregate[metric]["confidences"]
        product_scores = aggregate[metric]["product_scores"]

        avg_error = float(np.mean(errors)) if errors else float("nan")
        avg_conf = float(np.mean(confidences)) if confidences else float("nan")
        avg_prod = float(np.mean(product_scores)) if product_scores else float("nan")
        summary[metric] = {"error": avg_error, "confidence": avg_conf, "product_score": avg_prod}

        print(
            f"{METRIC_LABELS[metric]:<13}{avg_error:>12.4f}{avg_conf:>14.4f}{avg_prod:>15.4f}{len(confidences):>12}"
        )

    ranked_by_conf = sorted(summary.items(), key=lambda kv: kv[1]["confidence"], reverse=True)
    ranked_by_prod = sorted(summary.items(), key=lambda kv: kv[1]["product_score"], reverse=True)

    _print_significance(aggregate, ranked_by_conf[0][0])

    print("\nRanking por Confiança RF média (maior = Random Forest mais seguro das recomendações):")
    for pos, (metric, stats) in enumerate(ranked_by_conf, 1):
        print(f"  {pos}. {METRIC_LABELS[metric]:<13} {stats['confidence']:.4f}")

    print("\nRanking por Score de Produto médio (maior = peças recomendadas com melhor avaliação):")
    for pos, (metric, stats) in enumerate(ranked_by_prod, 1):
        print(f"  {pos}. {METRIC_LABELS[metric]:<13} {stats['product_score']:.4f}")

    best_overall = ranked_by_conf[0][0]
    print(f"\n>>> Métrica recomendada para este dataset: {METRIC_LABELS[best_overall]}"
          f" (maior confiança média do classificador nas recomendações)")


def _print_significance(aggregate: dict, best: str) -> None:
    """
    Teste de Wilcoxon pareado (por carrinho) da melhor métrica contra cada uma das
    outras, sobre a Confiança RF. Mostra se a diferença entre métricas é maior que
    o acaso. Lembrete: a Confiança RF é circular (ver README), então isto mede
    consistência entre métricas, não qualidade real de recomendação.
    """
    print(f"\nSignificância (Wilcoxon pareado, Confiança RF, {METRIC_LABELS[best]} vs. demais):")
    best_conf = np.array(aggregate[best]["confidences"])
    print(f"  {'Distância':<13}{'Média':>9}{'Desvio':>9}{'Δ vs melhor':>14}{'p-valor':>10}")
    for metric in DISTANCE_METRICS:
        conf = np.array(aggregate[metric]["confidences"])
        delta = float(np.mean(best_conf - conf)) if len(conf) == len(best_conf) else float("nan")
        if metric == best or len(conf) != len(best_conf) or np.allclose(conf, best_conf):
            pval = "-"
        else:
            pval = f"{wilcoxon(best_conf, conf).pvalue:.4f}"
        print(f"  {METRIC_LABELS[metric]:<13}{conf.mean():>9.4f}{conf.std(ddof=1):>9.4f}{delta:>14.4f}{pval:>10}")


def run_multi_cart_demo(df: pd.DataFrame, rf: RandomForestModel, n_carts: int = 100, top_n: int = 3) -> None:
    """Ponto de entrada chamado por train.py após o treino do modelo."""
    print("\n\n" + "=" * 118)
    print(f"DEMONSTRAÇÃO COMPARATIVA — {n_carts} carrinhos variados × {len(DISTANCE_METRICS)} métricas de distância")
    print("=" * 118)

    carts = build_sample_carts(df, n=n_carts)
    cov_matrix = compute_covariance_matrix(df)

    aggregate = {m: {"errors": [], "confidences": [], "product_scores": []} for m in DISTANCE_METRICS}

    for i, cart in enumerate(carts, 1):
        metric_stats = print_cart_section(cart, i, len(carts), df, rf, cov_matrix, top_n=top_n)
        for metric, result in metric_stats.items():
            if result["mean_error"] is not None:
                aggregate[metric]["errors"].append(result["mean_error"])
                aggregate[metric]["confidences"].append(result["mean_confidence"])
                aggregate[metric]["product_scores"].append(result["mean_product_score"])

    print_final_comparison(aggregate)
