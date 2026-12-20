"""Central configuration: paths, dataset source and analysis constants.

All paths are derived from this file's location so the project runs the same
way on any machine (local, CI or Streamlit Community Cloud).
"""

from __future__ import annotations

from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
MODELS_DIR = PROJECT_ROOT / "models"
ARTIFACTS_DIR = MODELS_DIR / "artifacts"

RAW_CSV = RAW_DIR / "spotify_songs.csv"
TRACKS_CSV = PROCESSED_DIR / "tracks_clean.csv"
MEMBERSHIPS_CSV = PROCESSED_DIR / "track_playlists_clean.csv"
CLEANING_REPORT_JSON = PROCESSED_DIR / "cleaning_report.json"
DATABASE_PATH = PROCESSED_DIR / "spotify_music.db"

MODEL_PATH = ARTIFACTS_DIR / "popularity_model.joblib"
METRICS_JSON = ARTIFACTS_DIR / "metrics.json"

# --------------------------------------------------------------------------- #
# Dataset source (TidyTuesday 2020-01-21, data collected with the spotifyr
# R package from the Spotify Web API). Repository licence: CC0 1.0 Universal.
# --------------------------------------------------------------------------- #
DATASET_NAME = "TidyTuesday 2020-01-21: Spotify Songs"
DATASET_URL = (
    "https://raw.githubusercontent.com/rfordatascience/tidytuesday/main/"
    "data/2020/2020-01-21/spotify_songs.csv"
)
DATASET_PAGE = (
    "https://github.com/rfordatascience/tidytuesday/blob/main/"
    "data/2020/2020-01-21/readme.md"
)
DATASET_LICENSE = "CC0 1.0 Universal (TidyTuesday repository)"

# --------------------------------------------------------------------------- #
# Schema
# --------------------------------------------------------------------------- #
EXPECTED_COLUMNS = [
    "track_id", "track_name", "track_artist", "track_popularity",
    "track_album_id", "track_album_name", "track_album_release_date",
    "playlist_name", "playlist_id", "playlist_genre", "playlist_subgenre",
    "danceability", "energy", "key", "loudness", "mode", "speechiness",
    "acousticness", "instrumentalness", "liveness", "valence", "tempo",
    "duration_ms",
]

TEXT_COLUMNS = [
    "track_id", "track_name", "track_artist", "track_album_id",
    "track_album_name", "track_album_release_date", "playlist_name",
    "playlist_id", "playlist_genre", "playlist_subgenre",
]

# Audio features on a 0-1 scale.
UNIT_FEATURES = [
    "danceability", "energy", "speechiness", "acousticness",
    "instrumentalness", "liveness", "valence",
]

AUDIO_FEATURES = UNIT_FEATURES + ["loudness", "tempo", "duration_min"]

# Columns describing the playlist a track was found in (one track can be in
# several playlists, so these live in the "memberships" table).
PLAYLIST_COLUMNS = [
    "track_id", "playlist_id", "playlist_name", "playlist_genre",
    "playlist_subgenre",
]

GENRE_LABELS = {
    "edm": "EDM",
    "latin": "Latin",
    "pop": "Pop",
    "r&b": "R&B",
    "rap": "Rap",
    "rock": "Rock",
}

POPULARITY_TIER_BINS = [-1, 29, 59, 100]
POPULARITY_TIER_LABELS = ["Low (0-29)", "Medium (30-59)", "High (60-100)"]

# The data was collected in January 2020, so 2020 is a partial year.
LAST_COMPLETE_YEAR = 2019

RANDOM_STATE = 42
