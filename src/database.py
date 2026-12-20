"""SQLite storage and analytical SQL queries.

Schema
------
``tracks``           one row per track (primary key ``track_id``)
``playlist_tracks``  one row per (track, playlist, genre, sub-genre)
``artists`` (view)   per-artist aggregates computed from ``tracks``

All user-supplied values are passed as query parameters, never formatted into
SQL strings.
"""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

import pandas as pd

from src import config

TRACK_COLUMNS = [
    "track_id", "track_name", "track_artist", "track_popularity", "track_album_id",
    "track_album_name", "track_album_release_date", "release_date", "release_year",
    "release_decade", "release_date_precision", "primary_genre", "genres",
    "n_playlists", "n_genres", "danceability", "energy", "key", "loudness", "mode",
    "mode_label", "speechiness", "acousticness", "instrumentalness", "liveness",
    "valence", "tempo", "duration_ms", "duration_min", "popularity_tier",
]

SCHEMA = """
DROP VIEW  IF EXISTS artists;
DROP TABLE IF EXISTS playlist_tracks;
DROP TABLE IF EXISTS tracks;

CREATE TABLE tracks (
    track_id                 TEXT PRIMARY KEY,
    track_name               TEXT NOT NULL,
    track_artist             TEXT NOT NULL,
    track_popularity         INTEGER CHECK (track_popularity BETWEEN 0 AND 100),
    track_album_id           TEXT,
    track_album_name         TEXT,
    track_album_release_date TEXT,
    release_date             TEXT,
    release_year             INTEGER,
    release_decade           INTEGER,
    release_date_precision   TEXT,
    primary_genre            TEXT,
    genres                   TEXT,
    n_playlists              INTEGER,
    n_genres                 INTEGER,
    danceability             REAL,
    energy                   REAL,
    key                      INTEGER,
    loudness                 REAL,
    mode                     INTEGER,
    mode_label               TEXT,
    speechiness              REAL,
    acousticness             REAL,
    instrumentalness         REAL,
    liveness                 REAL,
    valence                  REAL,
    tempo                    REAL,
    duration_ms              INTEGER,
    duration_min             REAL,
    popularity_tier          TEXT
);

CREATE TABLE playlist_tracks (
    track_id          TEXT NOT NULL REFERENCES tracks(track_id),
    playlist_id       TEXT NOT NULL,
    playlist_name     TEXT,
    playlist_genre    TEXT,
    playlist_subgenre TEXT,
    PRIMARY KEY (track_id, playlist_id, playlist_genre, playlist_subgenre)
);

CREATE INDEX idx_tracks_artist     ON tracks(track_artist);
CREATE INDEX idx_tracks_year       ON tracks(release_year);
CREATE INDEX idx_tracks_popularity ON tracks(track_popularity);
CREATE INDEX idx_pt_genre          ON playlist_tracks(playlist_genre);

CREATE VIEW artists AS
SELECT track_artist                    AS artist,
       COUNT(*)                        AS n_tracks,
       COUNT(DISTINCT track_album_id)  AS n_albums,
       ROUND(AVG(track_popularity), 2) AS avg_popularity,
       MAX(track_popularity)           AS max_popularity,
       MIN(release_year)               AS first_year,
       MAX(release_year)               AS last_year
FROM tracks
GROUP BY track_artist;
"""

# Catalogue of analytical queries: name -> (description, SQL, default params).
QUERIES: dict[str, tuple[str, str, dict]] = {
    "top_artists_by_tracks": (
        "Artists with the most tracks",
        """SELECT artist, n_tracks, n_albums, avg_popularity
           FROM artists ORDER BY n_tracks DESC, avg_popularity DESC LIMIT :limit""",
        {"limit": 10},
    ),
    "top_artists_by_popularity": (
        "Highest average popularity (artists with at least :min_tracks tracks)",
        """SELECT artist, n_tracks, avg_popularity, max_popularity
           FROM artists WHERE n_tracks >= :min_tracks
           ORDER BY avg_popularity DESC, n_tracks DESC LIMIT :limit""",
        {"limit": 10, "min_tracks": 5},
    ),
    "genre_summary": (
        "Tracks, mean popularity and mean audio features per genre",
        """SELECT pt.playlist_genre               AS genre,
                  COUNT(DISTINCT t.track_id)      AS n_tracks,
                  ROUND(AVG(t.track_popularity),2) AS avg_popularity,
                  ROUND(AVG(t.danceability),3)    AS avg_danceability,
                  ROUND(AVG(t.energy),3)          AS avg_energy,
                  ROUND(AVG(t.valence),3)         AS avg_valence
           FROM (SELECT DISTINCT track_id, playlist_genre FROM playlist_tracks) pt
           JOIN tracks t USING (track_id)
           GROUP BY pt.playlist_genre ORDER BY n_tracks DESC""",
        {},
    ),
    "top_subgenres": (
        "Largest sub-genres by number of tracks",
        """SELECT playlist_genre AS genre, playlist_subgenre AS subgenre,
                  COUNT(DISTINCT track_id) AS n_tracks
           FROM playlist_tracks GROUP BY playlist_genre, playlist_subgenre
           ORDER BY n_tracks DESC LIMIT :limit""",
        {"limit": 10},
    ),
    "releases_by_year": (
        "Tracks released per year since :from_year",
        """SELECT release_year, COUNT(*) AS n_tracks,
                  ROUND(AVG(track_popularity),2) AS avg_popularity
           FROM tracks WHERE release_year >= :from_year
           GROUP BY release_year ORDER BY release_year""",
        {"from_year": 2000},
    ),
    "popularity_by_decade": (
        "Mean popularity and share of high-popularity (>= 60) tracks per decade",
        """SELECT release_decade, COUNT(*) AS n_tracks,
                  ROUND(AVG(track_popularity),2) AS avg_popularity,
                  ROUND(100.0 * SUM(track_popularity >= 60) / COUNT(*), 2) AS pct_high_popularity
           FROM tracks WHERE release_decade IS NOT NULL
           GROUP BY release_decade ORDER BY release_decade""",
        {},
    ),
    "most_popular_tracks": (
        "Most popular tracks",
        """SELECT track_name, track_artist, release_year, primary_genre, track_popularity
           FROM tracks ORDER BY track_popularity DESC, track_name LIMIT :limit""",
        {"limit": 10},
    ),
    "cross_genre_tracks": (
        "Tracks found in playlists of the most genres",
        """SELECT t.track_name, t.track_artist, t.n_genres, t.genres, t.track_popularity
           FROM tracks t WHERE t.n_genres > 1
           ORDER BY t.n_genres DESC, t.track_popularity DESC LIMIT :limit""",
        {"limit": 10},
    ),
    "mode_comparison": (
        "Major vs minor key: count and mean popularity",
        """SELECT mode_label, COUNT(*) AS n_tracks,
                  ROUND(AVG(track_popularity),2) AS avg_popularity
           FROM tracks GROUP BY mode_label ORDER BY n_tracks DESC""",
        {},
    ),
    "artist_tracks": (
        "All tracks of one artist",
        """SELECT track_name, track_album_name, release_year, track_popularity
           FROM tracks WHERE track_artist = :artist
           ORDER BY track_popularity DESC""",
        {"artist": "Ed Sheeran"},
    ),
}


def _prepare_tracks(tracks: pd.DataFrame) -> pd.DataFrame:
    out = tracks[TRACK_COLUMNS].copy()
    out["release_date"] = pd.to_datetime(out["release_date"]).dt.strftime("%Y-%m-%d")
    return out


def create_database(
    tracks: pd.DataFrame,
    memberships: pd.DataFrame,
    db_path: Path = config.DATABASE_PATH,
) -> Path:
    """(Re)create the SQLite database from the cleaned tables."""
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(db_path)) as conn:
        conn.executescript(SCHEMA)
        _prepare_tracks(tracks).to_sql("tracks", conn, if_exists="append", index=False)
        memberships[config.PLAYLIST_COLUMNS].to_sql(
            "playlist_tracks", conn, if_exists="append", index=False
        )
        conn.commit()
    return db_path


def get_connection(db_path: Path = config.DATABASE_PATH, read_only: bool = True) -> sqlite3.Connection:
    """Open a connection; read-only by default (URI mode)."""
    db_path = Path(db_path)
    if not db_path.exists():
        raise FileNotFoundError(f"Database not found: {db_path}. Run `python -m src.pipeline`.")
    if read_only:
        return sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True,
                               check_same_thread=False)
    return sqlite3.connect(db_path, check_same_thread=False)


def run_query(sql: str, params: dict | None = None,
              db_path: Path = config.DATABASE_PATH) -> pd.DataFrame:
    """Run a parameterised SELECT and return the result as a dataframe."""
    with closing(get_connection(db_path)) as conn:
        return pd.read_sql_query(sql, conn, params=params or {})


def run_named_query(name: str, db_path: Path = config.DATABASE_PATH, **params) -> pd.DataFrame:
    """Run a query from :data:`QUERIES`, overriding its default parameters."""
    if name not in QUERIES:
        raise KeyError(f"Unknown query '{name}'. Available: {sorted(QUERIES)}")
    _, sql, defaults = QUERIES[name]
    return run_query(sql, {**defaults, **params}, db_path=db_path)


def table_counts(db_path: Path = config.DATABASE_PATH) -> dict[str, int]:
    with closing(get_connection(db_path)) as conn:
        return {
            t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]  # noqa: S608 (fixed names)
            for t in ("tracks", "playlist_tracks", "artists")
        }
