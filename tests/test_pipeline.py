"""Tests for src/pipeline.py and for the project's two main findings.

Run from the project root:  python -m pytest -v
"""

import numpy as np
import pytest

from src.pipeline import (
    COURSE_NOMINAL, COURSE_NUMERIC, COURSE_ORDINAL, UCI_NOMINAL, UCI_NUMERIC,
    build_preprocessor, cross_validate_models, get_models, load_course_data,
    load_uci_heart, permutation_check,
)

BASELINE = "Baseline (most frequent)"


@pytest.fixture(scope="module")
def course():
    X, y = load_course_data()
    return X, y, build_preprocessor(COURSE_NUMERIC, COURSE_NOMINAL, COURSE_ORDINAL)


@pytest.fixture(scope="module")
def uci():
    X, y = load_uci_heart()
    return X, y, build_preprocessor(UCI_NUMERIC, UCI_NOMINAL)


# --------------------------------------------------------------------------- #
# Data loading
# --------------------------------------------------------------------------- #

def test_course_data_shape(course):
    X, y, _ = course
    assert X.shape == (1800, 8)
    assert sorted(y.unique()) == ["Type A", "Type B", "Type C"]


def test_course_data_missing_values_are_where_expected(course):
    X, _, _ = course
    missing = X.isna().sum()
    assert set(missing[missing > 0].index) == {"BMI", "Cholesterol", "Smoking_Habit"}
    assert (missing[missing > 0] == 90).all()


def test_uci_data_shape_and_binary_target(uci):
    X, y, _ = uci
    assert X.shape == (303, 13)
    assert set(y) == {"disease", "healthy"}
    assert (y == "disease").sum() == 139


# --------------------------------------------------------------------------- #
# Preprocessing
# --------------------------------------------------------------------------- #

def test_preprocessor_removes_all_missing_values(course, uci):
    for X, _, pre in (course, uci):
        Z = pre.fit_transform(X)
        assert not np.isnan(Z).any()


def test_course_preprocessor_output_width(course):
    X, _, pre = course
    # 5 numeric + 2 one-hot columns for each of 2 nominal features + 1 ordinal
    assert pre.fit_transform(X).shape[1] == 10


def test_activity_level_keeps_its_order(course):
    X, _, pre = course
    pre.fit(X)
    encoder = pre.named_transformers_["ord"].named_steps["encode"]
    assert list(encoder.categories_[0]) == ["Low", "Moderate", "High"]


def test_scaler_is_fitted_on_training_rows_only(course):
    """No leakage: statistics come only from the rows passed to fit()."""
    X, _, pre = course
    train = X.iloc[:900]
    pre.fit(train)
    scaler = pre.named_transformers_["num"].named_steps["scale"]
    # Age is the first numeric column and has no missing values
    assert scaler.mean_[0] == pytest.approx(train["Age"].mean())
    assert scaler.mean_[0] != pytest.approx(X["Age"].mean())


# --------------------------------------------------------------------------- #
# Models and evaluation
# --------------------------------------------------------------------------- #

def test_model_set_has_baseline_plus_five_classifiers():
    models = get_models()
    assert BASELINE in models
    assert len(models) == 6


def test_baseline_scores_the_majority_class_share(course):
    X, y, pre = course
    cv = cross_validate_models(X, y, pre, models={BASELINE: get_models()[BASELINE]})
    assert cv.loc[BASELINE, "accuracy_mean"] == pytest.approx(y.value_counts(normalize=True).max(), abs=0.01)
    assert cv.loc[BASELINE, "auc_mean"] == pytest.approx(0.5)


# --------------------------------------------------------------------------- #
# The findings
# --------------------------------------------------------------------------- #

def test_finding_course_models_do_not_beat_the_baseline(course):
    X, y, pre = course
    cv = cross_validate_models(X, y, pre)
    baseline = cv.loc[BASELINE, "accuracy_mean"]
    best = cv.drop(index=BASELINE)["accuracy_mean"].max()
    assert best - baseline < 0.02
    assert cv.drop(index=BASELINE)["auc_mean"].max() < 0.55


def test_finding_uci_models_all_beat_the_baseline(uci):
    X, y, pre = uci
    cv = cross_validate_models(X, y, pre)
    baseline = cv.loc[BASELINE, "accuracy_mean"]
    assert (cv.drop(index=BASELINE)["accuracy_mean"] > baseline + 0.15).all()
    assert cv.loc["Logistic Regression", "auc_mean"] > 0.85


def test_finding_permutation_test_separates_the_datasets(course, uci):
    model = get_models()["Logistic Regression"]
    _, _, p_course = permutation_check(*course, model, n_permutations=30)
    _, _, p_uci = permutation_check(*uci, model, n_permutations=30)
    assert p_course > 0.2      # course labels: no better than shuffled
    assert p_uci < 0.05        # UCI labels: clearly better than shuffled
