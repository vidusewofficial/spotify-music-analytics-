import sqlite3

import pytest

from src import config, database


@pytest.fixture
def db_path(cleaned, tmp_path):
    tracks, memberships, _ = cleaned
    return database.create_database(tracks, memberships, tmp_path / "test.db")


def test_tables_and_counts(db_path):
    counts = database.table_counts(db_path)
    assert counts == {"tracks": 4, "playlist_tracks": 6, "artists": 2}


def test_every_catalogue_query_runs(db_path):
    for name in database.QUERIES:
        result = database.run_named_query(name, db_path=db_path)
        assert result.shape[1] > 0, name


def test_top_artists_query(db_path):
    out = database.run_named_query("top_artists_by_tracks", db_path=db_path)
    assert out.iloc[0]["artist"] == "Artist A"
    assert out.iloc[0]["n_tracks"] == 2


def test_parameters_are_bound_not_formatted(db_path):
    # A malicious-looking value is treated as plain data.
    out = database.run_named_query("artist_tracks", db_path=db_path,
                                   artist="x'; DROP TABLE tracks; --")
    assert out.empty
    assert database.table_counts(db_path)["tracks"] == 4


def test_genre_summary_matches_pandas(db_path, cleaned):
    from src.analysis import genre_distribution

    tracks, memberships, _ = cleaned
    sql = database.run_named_query("genre_summary", db_path=db_path).set_index("genre")
    pdf = genre_distribution(memberships, tracks).set_index("playlist_genre")
    for genre in pdf.index:
        assert sql.loc[genre, "n_tracks"] == pdf.loc[genre, "n_tracks"]


def test_connection_is_read_only(db_path):
    conn = database.get_connection(db_path)
    with pytest.raises(sqlite3.OperationalError):
        conn.execute("DELETE FROM tracks")
    conn.close()


def test_unknown_query_and_missing_db(tmp_path):
    with pytest.raises(KeyError):
        database.run_named_query("nope")
    with pytest.raises(FileNotFoundError):
        database.get_connection(tmp_path / "missing.db")


def test_popularity_constraint(db_path):
    conn = sqlite3.connect(db_path)
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute("INSERT INTO tracks (track_id, track_name, track_artist, track_popularity)"
                     " VALUES ('z', 'n', 'a', 101)")
    conn.close()


@pytest.mark.skipif(not config.DATABASE_PATH.exists(), reason="pipeline not run")
def test_real_database_matches_processed_csv():
    import pandas as pd

    tracks = pd.read_csv(config.TRACKS_CSV, usecols=["track_id"])
    assert database.table_counts()["tracks"] == len(tracks)
