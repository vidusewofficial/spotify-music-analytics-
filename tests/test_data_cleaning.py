import pandas as pd
import pytest

from src import config
from src.data_cleaning import (
    clean_dataset, convert_types, parse_release_date,
    remove_duplicates, standardize_text,
)
from src.data_loader import DataValidationError, validate_raw_data


def test_validation_reports_known_issues(raw_df):
    report = validate_raw_data(raw_df)
    assert report.is_valid
    assert report.exact_duplicate_rows == 1
    assert report.missing_values["track_artist"] == 1
    assert report.out_of_range == {"energy": 1, "tempo": 1}


def test_validation_strict_raises_on_missing_columns(raw_df):
    with pytest.raises(DataValidationError):
        validate_raw_data(raw_df.drop(columns=["track_popularity"]), strict=True)


@pytest.mark.parametrize(
    ("value", "expected_date", "precision"),
    [("2019-06-14", "2019-06-14", "day"), ("1999-07", "1999-07-01", "month"),
     ("2015", "2015-01-01", "year"), ("not a date", None, None)],
)
def test_parse_release_date_precisions(value, expected_date, precision):
    out = parse_release_date(pd.Series([value], dtype="string"))
    if expected_date is None:
        assert pd.isna(out.loc[0, "release_date"])
        assert pd.isna(out.loc[0, "release_date_precision"])
    else:
        assert out.loc[0, "release_date"] == pd.Timestamp(expected_date)
        assert out.loc[0, "release_year"] == int(expected_date[:4])
        assert out.loc[0, "release_date_precision"] == precision


def test_standardize_text_strips_and_lowercases():
    df = pd.DataFrame({"track_id": ["  a "], "playlist_genre": ["POP "],
                       "playlist_subgenre": [" Dance Pop"], "track_name": [""]})
    out = standardize_text(df)
    assert out.loc[0, "track_id"] == "a"
    assert out.loc[0, "playlist_genre"] == "pop"
    assert out.loc[0, "playlist_subgenre"] == "dance pop"
    assert pd.isna(out.loc[0, "track_name"])


def test_convert_types_coerces_bad_numbers():
    df = pd.DataFrame({"track_popularity": ["10", "x"], "tempo": ["120.5", "?"]})
    out = convert_types(df)
    assert out["track_popularity"].tolist()[0] == 10
    assert pd.isna(out["track_popularity"].iloc[1])
    assert pd.isna(out["tempo"].iloc[1])


def test_remove_duplicates_keeps_multi_genre_labels(raw_df):
    df = convert_types(standardize_text(raw_df))
    extra = df.iloc[[0]].assign(playlist_subgenre="other")  # same track+playlist, new label
    out, info = remove_duplicates(pd.concat([df, extra], ignore_index=True))
    assert info["exact_duplicate_rows_removed"] == 1
    assert info["track_playlist_pairs_with_multiple_genre_labels"] == 1
    assert len(out) == len(df)  # one exact dup removed, one new label kept


def test_clean_dataset_end_to_end(cleaned):
    tracks, memberships, report = cleaned
    assert report["rows_dropped_missing_identifiers"] == 1          # t5
    assert set(tracks["track_id"]) == {"t1", "t2", "t3", "t4"}
    assert tracks["track_id"].is_unique
    assert len(memberships) == 6                                    # t1 x3, t2, t3, t4
    assert report["invalid_values_set_to_nan"] == {"energy": 1, "tempo": 1}
    t3 = tracks.set_index("track_id").loc["t3"]
    assert pd.isna(t3["tempo"]) and t3["release_date_precision"] == "month"


def test_clean_dataset_does_not_mutate_input(raw_df):
    before = raw_df.copy()
    clean_dataset(raw_df)
    pd.testing.assert_frame_equal(raw_df, before)


def test_build_tracks_genre_summary(cleaned):
    tracks, _, _ = cleaned
    t1 = tracks.set_index("track_id").loc["t1"]
    assert t1["primary_genre"] == "pop"        # appears in 2 pop playlists vs 1 rock
    assert t1["genres"] == "pop|rock"
    assert t1["n_playlists"] == 3 and t1["n_genres"] == 2


def test_add_features_tiers_and_duration(cleaned):
    tracks, _, _ = cleaned
    t = tracks.set_index("track_id")
    assert t.loc["t1", "popularity_tier"] == config.POPULARITY_TIER_LABELS[2]
    assert t.loc["t2", "popularity_tier"] == config.POPULARITY_TIER_LABELS[0]
    assert t.loc["t4", "popularity_tier"] == config.POPULARITY_TIER_LABELS[2]
    assert t.loc["t1", "duration_min"] == pytest.approx(3.0)
    assert t.loc["t3", "release_decade"] == 1990
    assert t.loc["t1", "mode_label"] == "Major"

