"""Popularity classification: data preparation, training and evaluation.

Task
----
Predict whether a track is *popular* - in the top quartile of popularity -
from its audio features, key/mode, duration, release year and primary genre.

Leakage controls
----------------
* The popularity threshold is computed on the **training split only**.
* The split is **grouped by artist** (no artist appears in both train and
  test). Tracks by the same artist - including re-releases of the same song
  under different IDs - share popularity patterns, so a random row split
  would overstate test performance.
* Excluded features: popularity itself and anything derived from it
  (``popularity_tier``), identifiers and free text (names, artist, album,
  playlist IDs) and playlist-inclusion counts (``n_playlists``/``n_genres``),
  which reflect how curators picked tracks rather than the song itself.
* All preprocessing (imputation, scaling, one-hot encoding) lives inside the
  scikit-learn ``Pipeline`` and is fitted on training data only.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import config

NUMERIC_FEATURES = [
    "danceability", "energy", "speechiness", "acousticness", "instrumentalness",
    "liveness", "valence", "loudness", "tempo", "duration_min", "release_year",
]
CATEGORICAL_FEATURES = ["primary_genre", "key", "mode"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET_SOURCE = "track_popularity"
GROUP_COLUMN = "track_artist"
POPULAR_QUANTILE = 0.75
CLASS_LABELS = ["Not popular", "Popular"]


@dataclass
class SplitData:
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    groups_train: pd.Series
    threshold: float


def prepare_features(tracks: pd.DataFrame) -> pd.DataFrame:
    """Select model columns with consistent dtypes (categoricals as strings)."""
    X = tracks[FEATURES].copy()
    for col in NUMERIC_FEATURES:
        X[col] = pd.to_numeric(X[col], errors="coerce").astype(float)
    for col in CATEGORICAL_FEATURES:
        X[col] = X[col].astype("string").astype(object).where(X[col].notna(), np.nan)
    return X


def split_data(tracks: pd.DataFrame, test_size: float = 0.2,
               random_state: int = config.RANDOM_STATE) -> SplitData:
    """Artist-grouped train/test split and train-only popularity threshold."""
    data = tracks.dropna(subset=[TARGET_SOURCE, GROUP_COLUMN]).reset_index(drop=True)
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_idx, test_idx = next(splitter.split(data, groups=data[GROUP_COLUMN]))
    train, test = data.iloc[train_idx], data.iloc[test_idx]

    threshold = float(train[TARGET_SOURCE].quantile(POPULAR_QUANTILE))
    return SplitData(
        X_train=prepare_features(train),
        X_test=prepare_features(test),
        y_train=(train[TARGET_SOURCE] >= threshold).astype(int),
        y_test=(test[TARGET_SOURCE] >= threshold).astype(int),
        groups_train=train[GROUP_COLUMN],
        threshold=threshold,
    )


def build_preprocessor(scale: bool) -> ColumnTransformer:
    numeric_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        numeric_steps.append(("scale", StandardScaler()))
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", Pipeline(numeric_steps), NUMERIC_FEATURES),
        ("cat", categorical, CATEGORICAL_FEATURES),
    ])


def build_models(random_state: int = config.RANDOM_STATE) -> dict[str, Pipeline]:
    """Baseline, linear model and random forest, each as a full pipeline."""
    return {
        "Baseline (majority class)": Pipeline([
            ("prep", build_preprocessor(scale=False)),
            ("clf", DummyClassifier(strategy="most_frequent")),
        ]),
        "Logistic regression": Pipeline([
            ("prep", build_preprocessor(scale=True)),
            ("clf", LogisticRegression(max_iter=2000, class_weight="balanced")),
        ]),
        "Random forest": Pipeline([
            ("prep", build_preprocessor(scale=False)),
            ("clf", RandomForestClassifier(
                n_estimators=300, min_samples_leaf=10, max_features="sqrt",
                class_weight="balanced_subsample", n_jobs=-1, random_state=random_state,
            )),
        ]),
    }


def evaluate(model: Pipeline, X: pd.DataFrame, y: pd.Series) -> dict:
    """Classification metrics on a held-out set."""
    pred = model.predict(X)
    proba = model.predict_proba(X)[:, 1]
    has_both = y.nunique() == 2
    fpr, tpr, _ = roc_curve(y, proba) if has_both else ([0, 1], [0, 1], None)
    # Down-sample the ROC curve so it stays small in JSON.
    idx = np.linspace(0, len(fpr) - 1, num=min(len(fpr), 200)).astype(int)
    return {
        "accuracy": accuracy_score(y, pred),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "roc_auc": roc_auc_score(y, proba) if has_both else float("nan"),
        "average_precision": average_precision_score(y, proba) if has_both else float("nan"),
        "confusion_matrix": confusion_matrix(y, pred, labels=[0, 1]).tolist(),
        "roc_curve": {"fpr": np.asarray(fpr)[idx].round(4).tolist(),
                      "tpr": np.asarray(tpr)[idx].round(4).tolist()},
    }


def cross_validate(model: Pipeline, split: SplitData, n_splits: int = 5) -> dict:
    """Artist-grouped k-fold ROC-AUC on the training split."""
    scores = cross_val_score(model, split.X_train, split.y_train, groups=split.groups_train,
                             cv=GroupKFold(n_splits=n_splits), scoring="roc_auc", n_jobs=1)
    return {"cv_roc_auc_mean": float(scores.mean()), "cv_roc_auc_std": float(scores.std())}


def feature_importance(model: Pipeline, X: pd.DataFrame, y: pd.Series,
                       n_repeats: int = 5, random_state: int = config.RANDOM_STATE) -> pd.DataFrame:
    """Permutation importance (drop in ROC-AUC) on the *test* set, per original feature."""
    result = permutation_importance(model, X, y, scoring="roc_auc", n_repeats=n_repeats,
                                    random_state=random_state, n_jobs=1)
    return (
        pd.DataFrame({"feature": X.columns, "importance": result.importances_mean,
                      "std": result.importances_std})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )


def impurity_importance(model: Pipeline) -> pd.DataFrame:
    """Random forest impurity importance, summed back to original features."""
    clf = model.named_steps["clf"]
    names = model.named_steps["prep"].get_feature_names_out()
    df = pd.DataFrame({"encoded": names, "importance": clf.feature_importances_})
    df["feature"] = df["encoded"].str.split("__").str[1]
    for cat in CATEGORICAL_FEATURES:
        df.loc[df["feature"].str.startswith(cat + "_"), "feature"] = cat
    return (df.groupby("feature", as_index=False)["importance"].sum()
              .sort_values("importance", ascending=False).reset_index(drop=True))
