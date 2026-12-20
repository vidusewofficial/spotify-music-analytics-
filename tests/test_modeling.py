import numpy as np
import pandas as pd
import pytest

from src import config, modeling


@pytest.fixture
def synthetic_tracks():
    rng = np.random.default_rng(0)
    n = 600
    df = pd.DataFrame({
        "track_id": [f"t{i}" for i in range(n)],
        "track_artist": [f"artist{i % 60}" for i in range(n)],
        "primary_genre": rng.choice(["pop", "rock", "edm"], n),
        "key": rng.integers(0, 12, n), "mode": rng.integers(0, 2, n),
        "release_year": rng.integers(1990, 2020, n),
    })
    for f in ["danceability", "energy", "speechiness", "acousticness", "instrumentalness",
              "liveness", "valence"]:
        df[f] = rng.uniform(0, 1, n)
    df["loudness"] = rng.uniform(-20, 0, n)
    df["tempo"] = rng.uniform(60, 180, n)
    df["duration_min"] = rng.uniform(2, 6, n)
    # Popularity driven by danceability so the model has a signal to learn.
    df["track_popularity"] = (df["danceability"] * 80 + rng.normal(0, 8, n)).clip(0, 100)
    return df


def test_split_is_grouped_by_artist(synthetic_tracks):
    split = modeling.split_data(synthetic_tracks)
    train_artists = set(synthetic_tracks.loc[split.X_train.index, "track_artist"])
    test_artists = set(synthetic_tracks.loc[split.X_test.index, "track_artist"])
    assert train_artists == set(split.groups_train)
    assert train_artists.isdisjoint(test_artists)
    assert len(split.X_train) + len(split.X_test) == len(synthetic_tracks)


def test_threshold_uses_training_data_only(synthetic_tracks):
    split = modeling.split_data(synthetic_tracks)
    assert 0 < split.y_train.mean() < 0.5
    assert set(split.X_train.columns) == set(modeling.FEATURES)
    assert "track_popularity" not in split.X_train.columns


def test_models_train_and_beat_baseline(synthetic_tracks):
    split = modeling.split_data(synthetic_tracks)
    scores = {}
    for name, model in modeling.build_models().items():
        model.fit(split.X_train, split.y_train)
        scores[name] = modeling.evaluate(model, split.X_test, split.y_test)
    assert scores["Baseline (majority class)"]["roc_auc"] == pytest.approx(0.5)
    assert scores["Random forest"]["roc_auc"] > 0.75
    cm = np.array(scores["Random forest"]["confusion_matrix"])
    assert cm.sum() == len(split.X_test)


def test_feature_importance_finds_the_signal(synthetic_tracks):
    split = modeling.split_data(synthetic_tracks)
    model = modeling.build_models()["Random forest"]
    model.fit(split.X_train, split.y_train)
    perm = modeling.feature_importance(model, split.X_test, split.y_test, n_repeats=3)
    assert perm.iloc[0]["feature"] == "danceability"
    imp = modeling.impurity_importance(model)
    assert set(imp["feature"]) == set(modeling.FEATURES)


@pytest.mark.skipif(not config.METRICS_JSON.exists(), reason="model not trained")
def test_saved_metrics_are_complete():
    import json

    m = json.loads(config.METRICS_JSON.read_text())
    assert m["final_model"] in m["models"]
    final = m["models"][m["final_model"]]
    for key in ("accuracy", "precision", "recall", "f1", "roc_auc", "confusion_matrix"):
        assert key in final
    assert final["roc_auc"] > m["models"]["Baseline (majority class)"]["roc_auc"]
