"""Shared pytest fixtures: a small, hand-made raw dataset with known issues."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import config  # noqa: E402


def _row(track_id, playlist_id, genre, subgenre="sub", artist="Artist A", name=None,
         popularity=50, date="2019-01-01", **features):
    base = {
        "track_id": track_id, "track_name": name if name is not None else f"Song {track_id}",
        "track_artist": artist, "track_popularity": popularity,
        "track_album_id": f"alb_{track_id}", "track_album_name": f"Album {track_id}",
        "track_album_release_date": date, "playlist_name": f"Playlist {playlist_id}",
        "playlist_id": playlist_id, "playlist_genre": genre, "playlist_subgenre": subgenre,
        "danceability": 0.5, "energy": 0.6, "key": 1, "loudness": -6.0, "mode": 1,
        "speechiness": 0.05, "acousticness": 0.1, "instrumentalness": 0.0,
        "liveness": 0.1, "valence": 0.5, "tempo": 120.0, "duration_ms": 180_000,
    }
    base.update(features)
    return base


@pytest.fixture
def raw_df() -> pd.DataFrame:
    rows = [
        _row("t1", "p1", "pop", artist="Artist A", popularity=80, date="2019-06-14",
             danceability=0.8),
        _row("t1", "p2", "pop", artist="Artist A", popularity=80, date="2019-06-14",
             danceability=0.8),                                   # same track, 2nd playlist
        _row("t1", "p3", "rock", artist="Artist A", popularity=80, date="2019-06-14",
             danceability=0.8),                                   # same track, other genre
        _row("t2", "p1", "pop", artist="Artist A", popularity=20, date="2015"),  # year only
        _row("t3", "p3", "rock", artist="Artist B", popularity=0, date="1999-07",
             tempo=0.0),                                          # month precision, bad tempo
        _row("t4", "p4", "edm", artist="Artist B", popularity=65, date="2010-02-02",
             energy=1.5),                                         # energy out of range
        _row("t5", "p4", "edm", artist=None, name=None, popularity=40),  # missing ids
    ]
    rows.append(dict(rows[0]))                                    # exact duplicate row
    df = pd.DataFrame(rows)[config.EXPECTED_COLUMNS]
    df.loc[df["track_id"] == "t5", ["track_name", "track_artist", "track_album_name"]] = None
    for col in config.TEXT_COLUMNS:
        df[col] = df[col].astype("string")
    return df


@pytest.fixture
def cleaned(raw_df):
    from src.data_cleaning import clean_dataset

    return clean_dataset(raw_df)
