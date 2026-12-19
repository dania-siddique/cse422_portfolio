"""Shared data loading, preprocessing and evaluation code.

Both datasets in the notebook go through exactly the same functions, so any
difference in results comes from the data, not from the code.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate, permutation_test_score
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

SEED = 42
DATA_DIR = Path(__file__).resolve().parent.parent / "data"


# --------------------------------------------------------------------------- #
# Data loading
# --------------------------------------------------------------------------- #

# Course dataset: column groups and the order of the one ordinal feature.
COURSE_NUMERIC = ["Age", "BMI", "Blood_Pressure", "Cholesterol", "Heart_Rate"]
COURSE_NOMINAL = ["Smoking_Habit", "Family_History"]
COURSE_ORDINAL = {"Physical_Activity_Level": ["Low", "Moderate", "High"]}
COURSE_TARGET = "Disease_Type"


def load_course_data(path=DATA_DIR / "disease_classification_dataset.csv"):
    """Return (X, y) for the CSE422 course dataset."""
    df = pd.read_csv(path, na_values=["", " ", "NA", "NaN"])
    return df.drop(columns=COURSE_TARGET), df[COURSE_TARGET]


# UCI Heart Disease (Cleveland), processed file from the UCI repository.
UCI_COLUMNS = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal", "num",
]
UCI_NUMERIC = ["age", "trestbps", "chol", "thalach", "oldpeak", "ca", "sex", "fbs", "exang"]
UCI_NOMINAL = ["cp", "restecg", "slope", "thal"]


def load_uci_heart(path=DATA_DIR / "uci_heart" / "processed.cleveland.data"):
    """Return (X, y) for UCI Cleveland. y is 'disease' if num > 0, else 'healthy'."""
    df = pd.read_csv(path, header=None, names=UCI_COLUMNS, na_values="?")
    y = np.where(df["num"] > 0, "disease", "healthy")
    return df.drop(columns="num"), pd.Series(y, name="target")


# --------------------------------------------------------------------------- #
# Preprocessing and models
# --------------------------------------------------------------------------- #

def build_preprocessor(numeric, nominal, ordinal=None):
    """Impute, scale and encode. Fitted inside each CV fold, so nothing leaks
    from the test fold into training."""
    ordinal = ordinal or {}
    steps = [
        ("num", Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]), numeric),
        ("nom", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), nominal),
    ]
    if ordinal:
        steps.append(("ord", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("encode", OrdinalEncoder(categories=list(ordinal.values()))),
            ("scale", StandardScaler()),
        ]), list(ordinal.keys())))
    return ColumnTransformer(steps)


def get_models():
    """The five classifiers from the original project (same settings), plus a
    baseline that always predicts the most common class."""
    return {
        "Baseline (most frequent)": DummyClassifier(strategy="most_frequent"),
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "Decision Tree": DecisionTreeClassifier(max_depth=10, random_state=SEED),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=SEED),
        "Naive Bayes": GaussianNB(),
        "Neural Network": MLPClassifier(hidden_layer_sizes=(100, 50), max_iter=500,
                                        random_state=SEED),
    }


def make_pipeline(preprocessor, model):
    return Pipeline([("prep", preprocessor), ("model", model)])


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #

def _cv(n_splits=5):
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)


def _auc_scoring(y):
    return "roc_auc" if pd.Series(y).nunique() == 2 else "roc_auc_ovr"


def cross_validate_models(X, y, preprocessor, models=None, n_splits=5):
    """Stratified k-fold CV for every model. Returns one row per model with the
    mean and standard deviation of accuracy, macro F1 and ROC AUC."""
    models = models or get_models()
    scoring = {"accuracy": "accuracy", "f1_macro": "f1_macro", "auc": _auc_scoring(y)}
    rows = []
    for name, model in models.items():
        scores = cross_validate(make_pipeline(preprocessor, model), X, y,
                                cv=_cv(n_splits), scoring=scoring)
        row = {"Model": name}
        for key in scoring:
            vals = scores[f"test_{key}"]
            row[f"{key}_mean"] = vals.mean()
            row[f"{key}_std"] = vals.std()
        rows.append(row)
    return pd.DataFrame(rows).set_index("Model")


def permutation_check(X, y, preprocessor, model, n_permutations=200, n_splits=5):
    """Shuffle the labels many times and re-run CV each time.

    If the real score sits inside the cloud of shuffled scores, the features
    carry no usable information about the label. Returns
    (real_score, shuffled_scores, p_value).
    """
    return permutation_test_score(
        make_pipeline(preprocessor, model), X, y, cv=_cv(n_splits),
        scoring="accuracy", n_permutations=n_permutations,
        random_state=SEED, n_jobs=-1,
    )
