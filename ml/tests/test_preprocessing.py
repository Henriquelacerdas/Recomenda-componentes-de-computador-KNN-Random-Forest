import numpy as np

from src.preprocessing import ALLOWED_CATEGORIES, CATEGORY_MAP, FEATURE_COLS, RF_FEATURE_COLS


def test_rf_features_do_not_include_target_columns():
    # score/reviews geram o alvo sintético: não podem ser feature do RF (vazamento).
    assert "score" not in RF_FEATURE_COLS
    assert "reviews" not in RF_FEATURE_COLS


def test_allowed_categories_are_the_mapped_ones():
    assert ALLOWED_CATEGORIES == set(CATEGORY_MAP.values())


def test_dataset_is_deduplicated_and_in_allowed_categories(df):
    assert not df.duplicated(subset=["name", "category"]).any()
    assert set(df["categoria"]) <= ALLOWED_CATEGORIES
    assert df.index.is_unique


def test_zscores_are_centered_per_category(df):
    for col in ("price_zscore", "popularity_zscore"):
        means = df.groupby("categoria")[col].mean()
        assert np.allclose(means, 0, atol=1e-9)
    assert not df[FEATURE_COLS].isna().any().any()
