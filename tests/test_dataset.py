"""Contract tests for the committed modeling dataset.

These pin the shape and basic properties of
``Datasets/modeling_dataset.csv`` that ``src/pipeline.py`` and the README
rely on, so a regenerated or accidentally truncated CSV fails loudly
instead of silently changing the reported results.
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from pipeline import (  # noqa: E402
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    load_modeling_dataset,
    prepare_features,
    split_dataset,
)

DATASET_PATH = os.path.join(
    os.path.dirname(__file__), "..", "Datasets", "modeling_dataset.csv"
)


@pytest.fixture(scope="module")
def missions():
    return load_modeling_dataset(DATASET_PATH)


def test_dataset_schema_and_size(missions):
    assert list(missions.columns) == FEATURE_COLUMNS + [TARGET_COLUMN]
    assert len(missions) == 4324


def test_target_is_binary_with_known_balance(missions):
    counts = missions[TARGET_COLUMN].value_counts().to_dict()
    assert counts == {1: 3879, 0: 445}
    assert missions[TARGET_COLUMN].mean() == pytest.approx(0.8971, abs=1e-4)


def test_only_year_has_missing_values(missions):
    missing = missions.isna().sum().to_dict()
    assert missing.pop("year") == 126
    assert all(count == 0 for count in missing.values())


def test_year_range_covers_1957_to_2020(missions):
    assert missions["year"].min() == 1957
    assert missions["year"].max() == 2020


@pytest.mark.parametrize(
    "column,expected_codes",
    [
        ("company", 56),
        ("loc_city", 129),
        ("loc_state", 37),
        ("loc_country", 22),
    ],
)
def test_encoded_categories_are_contiguous_codes(missions, column, expected_codes):
    # Label-encoded categories: codes run 0..n-1 with no gaps, which is
    # what the notebook's encoding step produces.
    assert sorted(missions[column].unique()) == list(range(expected_codes))


def test_status_rocket_is_binary(missions):
    assert set(missions["status_rocket"].unique()) == {0, 1}


def test_rocket_values_are_positive(missions):
    assert (missions["rocket"] > 0).all()
    assert missions["rocket"].median() == pytest.approx(62.0)


def test_prepare_features_removes_all_missing_values(missions):
    X, y = prepare_features(missions)
    assert X.shape == (4324, len(FEATURE_COLUMNS))
    assert X.isna().sum().sum() == 0
    assert len(y) == 4324


def test_real_split_sizes_and_stratification(missions):
    X_train, X_test, y_train, y_test = split_dataset(missions)
    assert len(X_train) == 3459
    assert len(X_test) == 865
    # Stratified: both splits keep roughly the overall 89.7% success rate.
    assert y_train.mean() == pytest.approx(0.897, abs=0.01)
    assert y_test.mean() == pytest.approx(0.897, abs=0.01)
