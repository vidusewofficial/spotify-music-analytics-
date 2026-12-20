import math

import pandas as pd
import pytest

from src import analysis, config


@pytest.fixture
def data(cleaned):
    tracks, memberships, _ = cleaned
    return tracks, memberships


def test_dataset_summary(data):
    tracks, memberships = data
    s = analysis.dataset_summary(tracks, memberships)
    assert s["n_tracks"] == 4
    assert s["n_artists"] == 2
    assert s["n_genres"] == 3
    assert s["avg_popularity"] == pytest.approx((80 + 20 + 0 + 65) / 4)
    assert (s["min_year"], s["max_year"]) == (1999, 2019)


def test_top_artists_by_count(data):
    tracks, _ = data
    out = analysis.top_artists_by_count(tracks, n=5)
    assert out.iloc[0]["track_artist"] == "Artist A"
    assert out.iloc[0]["n_tracks"] == 2
    assert out.iloc[0]["avg_popularity"] == pytest.approx(50.0)


def test_top_artists_by_popularity_respects_min_tracks(data):
    tracks, _ = data
    assert analysis.top_artists_by_popularity(tracks, min_tracks=3).empty
    out = analysis.top_artists_by_popularity(tracks, min_tracks=1)
    assert out.iloc[0]["track_artist"] == "Artist A"        # 50.0 vs 32.5


def test_genre_distribution_counts_each_genre_once_per_track(data):
    tracks, memberships = data
    out = analysis.genre_distribution(memberships, tracks).set_index("playlist_genre")
    assert out.loc["pop", "n_tracks"] == 2     # t1 (in two pop playlists) + t2
    assert out.loc["rock", "n_tracks"] == 2    # t1 + t3
    assert out["share"].sum() == pytest.approx(100, abs=0.05)
    assert out.loc["pop", "genre_label"] == "Pop"


def test_filter_tracks(data):
    tracks, memberships = data
    assert set(analysis.filter_tracks(tracks, memberships, genres=["rock"])["track_id"]) == {"t1", "t3"}
    assert set(analysis.filter_tracks(tracks, year_range=(2010, 2016))["track_id"]) == {"t2", "t4"}
    assert set(analysis.filter_tracks(tracks, popularity_range=(60, 100))["track_id"]) == {"t1", "t4"}
    with pytest.raises(ValueError):
        analysis.filter_tracks(tracks, genres=["pop"])


def test_releases_by_year_flags_partial_year():
    tracks = pd.DataFrame({
        "track_id": ["a", "b", "c"], "release_year": [2019, 2019, 2020],
        "track_popularity": [10, 20, 30],
    })
    out = analysis.releases_by_year(tracks).set_index("release_year")
    assert out.loc[2019, "n_tracks"] == 2
    assert not out.loc[2019, "partial_year"]
    assert out.loc[config.LAST_COMPLETE_YEAR + 1, "partial_year"]


def test_popularity_distribution_covers_all_tracks(data):
    tracks, _ = data
    out = analysis.popularity_distribution(tracks)
    assert out["n_tracks"].sum() == len(tracks)
    assert len(out) == 10
    assert out.iloc[-1]["popularity_bin"] == "90-100"


def test_correlations_are_symmetric_and_bounded(data):
    tracks, _ = data
    corr = analysis.correlation_matrix(tracks, ["danceability", "track_popularity"])
    assert corr.loc["danceability", "track_popularity"] == corr.loc["track_popularity", "danceability"]
    assert corr.abs().max().max() <= 1 + 1e-9


def test_popularity_correlations_on_known_relationship():
    tracks = pd.DataFrame({"x": [0.1, 0.2, 0.3, 0.4], "track_popularity": [10, 20, 30, 40]})
    out = analysis.popularity_correlations(tracks, ["x"])
    assert out.loc[0, "pearson"] == pytest.approx(1.0)
    assert out.loc[0, "spearman"] == pytest.approx(1.0)


def test_features_by_popularity_tier_order(data):
    tracks, _ = data
    out = analysis.features_by_popularity_tier(tracks, ["danceability"])
    assert list(out.index) == config.POPULARITY_TIER_LABELS
    assert math.isnan(out.loc[config.POPULARITY_TIER_LABELS[1], "danceability"])  # no medium tracks


def test_artist_profile(data):
    tracks, _ = data
    p = analysis.artist_profile(tracks, "Artist A")
    assert p["n_tracks"] == 2 and p["max_popularity"] == 80 and p["main_genre"] == "pop"
    assert analysis.artist_profile(tracks, "Nobody") == {}


def test_generate_insights_returns_text(data):
    tracks, memberships = data
    insights = analysis.generate_insights(tracks, memberships)
    assert insights and all(isinstance(i, str) for i in insights)
    assert analysis.generate_insights(tracks.iloc[0:0], memberships) == [
        "No tracks match the current filters."]
