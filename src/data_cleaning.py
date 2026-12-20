"""Cleaning and feature preparation for the Spotify songs dataset.

Structure of the raw data
-------------------------
Each raw row is a *track found in a playlist*. The same ``track_id`` can appear
in several playlists (and therefore in several genres), so the raw file holds
32,833 rows but only ~28,356 distinct tracks. Cleaning produces two tables:

* ``tracks``      - one row per ``track_id`` (used for artist, popularity,
                    release and audio-feature analysis and for the ML model).
* ``memberships`` - one row per (track, playlist, genre, sub-genre) record
                    (used for genre and sub-genre analysis).

Every decision is recorded in a cleaning report so the numbers can be audited.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src import config

REQUIRED_TEXT = ["track_id", "track_name", "track_artist", "track_album_name"]
NUMERIC_COLUMNS = [
    "track_popularity", "danceability", "energy", "key", "loudness", "mode",
    "speechiness", "acousticness", "instrumentalness", "liveness", "valence",
    "tempo", "duration_ms",
]


# --------------------------------------------------------------------------- #
# Individual steps (each returns a new frame; inputs are never mutated)
# --------------------------------------------------------------------------- #
def standardize_text(df: pd.DataFrame) -> pd.DataFrame:
    """Strip whitespace from text columns, turn empty strings into NA and
    lower-case the genre labels."""
    out = df.copy()
    for col in config.TEXT_COLUMNS:
        if col in out.columns:
            out[col] = out[col].astype("string").str.strip().replace("", pd.NA)
    for col in ("playlist_genre", "playlist_subgenre"):
        if col in out.columns:
            out[col] = out[col].str.lower()
    return out


def convert_types(df: pd.DataFrame) -> pd.DataFrame:
    """Convert numeric columns (invalid entries become NaN) and use compact
    integer types for discrete columns."""
    out = df.copy()
    for col in NUMERIC_COLUMNS:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    for col in ("track_popularity", "key", "mode", "duration_ms"):
        if col in out.columns:
            out[col] = out[col].astype("Int64")
    return out


def parse_release_date(series: pd.Series) -> pd.DataFrame:
    """Parse album release dates that come in three precisions.

    Spotify reports ``YYYY-MM-DD`` (day), ``YYYY-MM`` (month) or ``YYYY``
    (year). Missing parts are set to the first month / day, and the original
    precision is kept so analyses can account for it.
    """
    s = series.astype("string").str.strip()
    precision = pd.Series(pd.NA, index=s.index, dtype="string")
    precision[s.str.fullmatch(r"\d{4}-\d{2}-\d{2}", na=False)] = "day"
    precision[s.str.fullmatch(r"\d{4}-\d{2}", na=False)] = "month"
    precision[s.str.fullmatch(r"\d{4}", na=False)] = "year"

    normalised = s.copy()
    normalised[precision == "month"] = s[precision == "month"] + "-01"
    normalised[precision == "year"] = s[precision == "year"] + "-01-01"
    dates = pd.to_datetime(normalised, format="%Y-%m-%d", errors="coerce")
    precision[dates.isna()] = pd.NA

    return pd.DataFrame(
        {
            "release_date": dates,
            "release_year": dates.dt.year.astype("Int64"),
            "release_date_precision": precision,
        },
        index=series.index,
    )


def handle_missing_values(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Drop rows that cannot be attributed to a track/artist/album.

    In the source data these are a handful of rows where name, artist and
    album are all missing; without an artist they cannot take part in artist
    analysis, so they are removed rather than imputed.
    """
    present = [c for c in REQUIRED_TEXT if c in df.columns]
    mask = df[present].isna().any(axis=1)
    info = {
        "rows_dropped_missing_identifiers": int(mask.sum()),
        "track_ids_dropped_missing_identifiers": sorted(
            df.loc[mask, "track_id"].dropna().unique().tolist()
        ),
    }
    return df.loc[~mask].copy(), info


def fix_invalid_values(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Set physically impossible values to NaN instead of keeping them.

    * 0-1 audio features outside [0, 1]
    * tempo <= 0 BPM (Spotify returns 0 when it cannot detect a beat)
    * duration <= 0 ms
    * popularity outside [0, 100]
    """
    out = df.copy()
    info: dict[str, int] = {}
    for col in config.UNIT_FEATURES:
        bad = (out[col] < 0) | (out[col] > 1)
        info[col] = int(bad.sum())
        out.loc[bad, col] = np.nan
    bad_tempo = out["tempo"] <= 0
    info["tempo"] = int(bad_tempo.sum())
    out.loc[bad_tempo, "tempo"] = np.nan

    bad_dur = out["duration_ms"] <= 0
    info["duration_ms"] = int(bad_dur.fillna(False).sum())
    out.loc[bad_dur.fillna(False), "duration_ms"] = pd.NA

    bad_pop = (out["track_popularity"] < 0) | (out["track_popularity"] > 100)
    info["track_popularity"] = int(bad_pop.fillna(False).sum())
    out.loc[bad_pop.fillna(False), "track_popularity"] = pd.NA
    return out, {k: v for k, v in info.items() if v}


def remove_duplicates(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Remove exact duplicate rows and repeated track-playlist-genre records.

    Note: in the source data some playlists are labelled with more than one
    genre/sub-genre, so the same (track, playlist) pair can legitimately occur
    with different genre labels. Those rows are *kept*; only records whose
    track, playlist, genre and sub-genre are all identical are removed.
    """
    n0 = len(df)
    out = df.drop_duplicates()
    n_exact = n0 - len(out)
    n1 = len(out)
    out = out.drop_duplicates(subset=config.PLAYLIST_COLUMNS, keep="first")
    multi_label = int(out.duplicated(subset=["track_id", "playlist_id"]).sum())
    return out.copy(), {
        "exact_duplicate_rows_removed": int(n_exact),
        "duplicate_track_playlist_genre_records_removed": int(n1 - len(out)),
        "track_playlist_pairs_with_multiple_genre_labels": multi_label,
    }


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add derived columns used by the analysis, dashboard and model."""
    out = df.copy()
    out["duration_min"] = (out["duration_ms"].astype("Float64") / 60_000).round(3)
    out["release_decade"] = (out["release_year"] // 10 * 10).astype("Int64")
    out["popularity_tier"] = pd.cut(
        out["track_popularity"].astype("Float64"),
        bins=config.POPULARITY_TIER_BINS,
        labels=config.POPULARITY_TIER_LABELS,
    ).astype("string")
    out["mode_label"] = out["mode"].map({1: "Major", 0: "Minor"}).astype("string")
    return out


# --------------------------------------------------------------------------- #
# Table builders
# --------------------------------------------------------------------------- #
def build_memberships(df: pd.DataFrame) -> pd.DataFrame:
    """One row per (track, playlist) with the playlist's genre labels."""
    return (
        df[config.PLAYLIST_COLUMNS]
        .drop_duplicates()
        .sort_values(["track_id", "playlist_id"])
        .reset_index(drop=True)
    )


def build_tracks(df: pd.DataFrame) -> pd.DataFrame:
    """Collapse playlist rows into one row per ``track_id``.

    Track-level columns (name, artist, popularity, audio features, ...) are
    identical across a track's playlist rows, so the first row is kept. Genre
    information is summarised as:

    * ``primary_genre`` - the genre the track appears in most often
      (ties go to the first playlist row in the source file);
    * ``genres``        - every genre the track appears in, ``|``-separated;
    * ``n_playlists`` / ``n_genres``.
    """
    track_cols = [c for c in df.columns if c not in config.PLAYLIST_COLUMNS or c == "track_id"]
    tracks = df.drop_duplicates("track_id", keep="first")[track_cols].set_index("track_id")

    order = df.reset_index(drop=True).reset_index().rename(columns={"index": "_row"})
    counts = (
        order.groupby(["track_id", "playlist_genre"], observed=True)
        .agg(n=("_row", "size"), first_row=("_row", "min"))
        .reset_index()
        .sort_values(["track_id", "n", "first_row"], ascending=[True, False, True])
    )
    primary = counts.drop_duplicates("track_id").set_index("track_id")["playlist_genre"]
    genres = counts.sort_values(["track_id", "playlist_genre"]).groupby("track_id")[
        "playlist_genre"
    ].agg("|".join)
    stats = df.groupby("track_id").agg(
        n_playlists=("playlist_id", "nunique"), n_genres=("playlist_genre", "nunique")
    )

    tracks["primary_genre"] = primary.astype("string")
    tracks["genres"] = genres.astype("string")
    tracks = tracks.join(stats)
    return tracks.reset_index()


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def clean_dataset(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Run every cleaning step and return ``(tracks, memberships, report)``."""
    report: dict = {"raw_rows": int(len(raw)), "raw_unique_tracks": int(raw["track_id"].nunique())}

    df = standardize_text(raw)
    df = convert_types(df)

    df, info = handle_missing_values(df)
    report.update(info)

    df, info = remove_duplicates(df)
    report.update(info)

    df, info = fix_invalid_values(df)
    report["invalid_values_set_to_nan"] = info

    dates = parse_release_date(df["track_album_release_date"])
    df = pd.concat([df, dates], axis=1)
    report["release_date_precision_counts"] = {
        str(k): int(v) for k, v in dates["release_date_precision"].value_counts().items()
    }
    report["unparseable_release_dates"] = int(dates["release_date"].isna().sum())

    df = add_features(df)

    memberships = build_memberships(df)
    tracks = build_tracks(df)

    # Same song released several times (e.g. single + album) keeps separate IDs
    # and separate popularity scores on Spotify, so these are *reported* but
    # intentionally not merged.
    report["same_name_and_artist_different_id"] = int(
        tracks.duplicated(["track_name", "track_artist"]).sum()
    )
    report["clean_membership_rows"] = int(len(memberships))
    report["clean_unique_tracks"] = int(len(tracks))
    report["remaining_missing_values"] = {
        k: int(v) for k, v in tracks.isna().sum().items() if v > 0
    }
    return tracks, memberships, report


def save_processed(
    tracks: pd.DataFrame,
    memberships: pd.DataFrame,
    report: dict,
    out_dir: Path = config.PROCESSED_DIR,
) -> None:
    """Write the cleaned tables and the cleaning report to ``out_dir``."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tracks.to_csv(out_dir / config.TRACKS_CSV.name, index=False)
    memberships.to_csv(out_dir / config.MEMBERSHIPS_CSV.name, index=False)
    (out_dir / config.CLEANING_REPORT_JSON.name).write_text(
        json.dumps(report, indent=2, default=str), encoding="utf-8"
    )
