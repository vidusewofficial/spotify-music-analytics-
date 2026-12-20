"""Analytical functions shared by the notebooks, the dashboard and the tests.

Every function takes cleaned dataframes and returns a new dataframe/dict, so
results are always computed from the data rather than hard-coded.
"""

from __future__ import annotations

import pandas as pd

from src import config


# --------------------------------------------------------------------------- #
# Filtering
# --------------------------------------------------------------------------- #
def filter_tracks(
    tracks: pd.DataFrame,
    memberships: pd.DataFrame | None = None,
    genres: list[str] | None = None,
    year_range: tuple[int, int] | None = None,
    popularity_range: tuple[int, int] | None = None,
) -> pd.DataFrame:
    """Filter tracks by genre membership, release year and popularity.

    A track matches a genre filter if it appears in *any* playlist of that
    genre (``memberships`` is required when ``genres`` is given).
    """
    out = tracks
    if genres:
        if memberships is None:
            raise ValueError("memberships is required to filter by genre")
        ids = memberships.loc[memberships["playlist_genre"].isin(genres), "track_id"].unique()
        out = out[out["track_id"].isin(ids)]
    if year_range is not None:
        lo, hi = year_range
        out = out[out["release_year"].between(lo, hi)]
    if popularity_range is not None:
        lo, hi = popularity_range
        out = out[out["track_popularity"].between(lo, hi)]
    return out


def filter_memberships(memberships: pd.DataFrame, tracks: pd.DataFrame,
                       genres: list[str] | None = None) -> pd.DataFrame:
    """Keep membership rows whose track is in ``tracks`` (and genre in ``genres``)."""
    out = memberships[memberships["track_id"].isin(tracks["track_id"])]
    if genres:
        out = out[out["playlist_genre"].isin(genres)]
    return out


# --------------------------------------------------------------------------- #
# Overview
# --------------------------------------------------------------------------- #
def dataset_summary(tracks: pd.DataFrame, memberships: pd.DataFrame | None = None) -> dict:
    """Headline numbers for KPI cards."""
    summary = {
        "n_tracks": int(tracks["track_id"].nunique()),
        "n_artists": int(tracks["track_artist"].nunique()),
        "n_albums": int(tracks["track_album_id"].nunique()),
        "avg_popularity": float(tracks["track_popularity"].mean()) if len(tracks) else float("nan"),
        "median_popularity": float(tracks["track_popularity"].median()) if len(tracks) else float("nan"),
        "min_year": int(tracks["release_year"].min()) if tracks["release_year"].notna().any() else None,
        "max_year": int(tracks["release_year"].max()) if tracks["release_year"].notna().any() else None,
    }
    if memberships is not None:
        m = memberships[memberships["track_id"].isin(tracks["track_id"])]
        summary["n_genres"] = int(m["playlist_genre"].nunique())
        summary["n_subgenres"] = int(m["playlist_subgenre"].nunique())
        summary["n_playlists"] = int(m["playlist_id"].nunique())
    return summary


# --------------------------------------------------------------------------- #
# Artists
# --------------------------------------------------------------------------- #
def top_artists_by_count(tracks: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    """Artists with the most distinct tracks in the dataset."""
    out = (
        tracks.groupby("track_artist")
        .agg(n_tracks=("track_id", "nunique"), avg_popularity=("track_popularity", "mean"))
        .sort_values(["n_tracks", "avg_popularity"], ascending=[False, False])
        .head(n)
        .reset_index()
    )
    out["avg_popularity"] = out["avg_popularity"].astype(float).round(1)
    return out


def top_artists_by_popularity(tracks: pd.DataFrame, n: int = 10, min_tracks: int = 5) -> pd.DataFrame:
    """Artists with the highest mean popularity among those with at least
    ``min_tracks`` tracks (avoids one-hit artists dominating the ranking)."""
    grouped = tracks.groupby("track_artist").agg(
        n_tracks=("track_id", "nunique"),
        avg_popularity=("track_popularity", "mean"),
        max_popularity=("track_popularity", "max"),
    )
    grouped = grouped[grouped["n_tracks"] >= min_tracks]
    out = grouped.sort_values(["avg_popularity", "n_tracks"], ascending=[False, False]).head(n)
    out = out.reset_index()
    out["avg_popularity"] = out["avg_popularity"].astype(float).round(1)
    return out


def artist_profile(tracks: pd.DataFrame, artist: str) -> dict:
    """Summary statistics and audio profile for one artist."""
    sub = tracks[tracks["track_artist"] == artist]
    if sub.empty:
        return {}
    profile = {
        "artist": artist,
        "n_tracks": int(len(sub)),
        "n_albums": int(sub["track_album_id"].nunique()),
        "avg_popularity": float(sub["track_popularity"].mean()),
        "max_popularity": int(sub["track_popularity"].max()),
        "first_year": int(sub["release_year"].min()),
        "last_year": int(sub["release_year"].max()),
        "main_genre": str(sub["primary_genre"].mode().iat[0]),
    }
    for feat in config.UNIT_FEATURES:
        profile[feat] = float(sub[feat].mean())
    return profile


# --------------------------------------------------------------------------- #
# Genres
# --------------------------------------------------------------------------- #
def genre_distribution(memberships: pd.DataFrame, tracks: pd.DataFrame) -> pd.DataFrame:
    """Distinct tracks per genre, share of genre memberships and mean popularity.

    A track listed in two genres counts once in each, so ``share`` is the share
    of (track, genre) pairs and sums to 100%.
    """
    pairs = memberships[["track_id", "playlist_genre"]].drop_duplicates()
    pairs = pairs.merge(tracks[["track_id", "track_popularity"]], on="track_id", how="inner")
    out = (
        pairs.groupby("playlist_genre")
        .agg(n_tracks=("track_id", "nunique"), avg_popularity=("track_popularity", "mean"))
        .sort_values("n_tracks", ascending=False)
        .reset_index()
    )
    out["share"] = (out["n_tracks"] / out["n_tracks"].sum() * 100).round(2)
    out["avg_popularity"] = out["avg_popularity"].astype(float).round(1)
    out["genre_label"] = out["playlist_genre"].map(config.GENRE_LABELS).fillna(out["playlist_genre"])
    return out


def subgenre_distribution(memberships: pd.DataFrame, tracks: pd.DataFrame, n: int | None = None) -> pd.DataFrame:
    """Distinct tracks and mean popularity per (genre, sub-genre)."""
    pairs = memberships[["track_id", "playlist_genre", "playlist_subgenre"]].drop_duplicates()
    pairs = pairs.merge(tracks[["track_id", "track_popularity"]], on="track_id", how="inner")
    out = (
        pairs.groupby(["playlist_genre", "playlist_subgenre"])
        .agg(n_tracks=("track_id", "nunique"), avg_popularity=("track_popularity", "mean"))
        .sort_values("n_tracks", ascending=False)
        .reset_index()
    )
    out["avg_popularity"] = out["avg_popularity"].astype(float).round(1)
    return out.head(n) if n else out


def genre_feature_profile(memberships: pd.DataFrame, tracks: pd.DataFrame,
                          features: list[str] | None = None) -> pd.DataFrame:
    """Mean audio features per genre (rows = genres)."""
    features = features or config.UNIT_FEATURES
    pairs = memberships[["track_id", "playlist_genre"]].drop_duplicates()
    merged = pairs.merge(tracks[["track_id", *features]], on="track_id", how="inner")
    return merged.groupby("playlist_genre")[features].mean().round(3)


# --------------------------------------------------------------------------- #
# Time trends
# --------------------------------------------------------------------------- #
def releases_by_year(tracks: pd.DataFrame) -> pd.DataFrame:
    """Number of tracks per album release year, with a partial-year flag."""
    out = (
        tracks.dropna(subset=["release_year"])
        .groupby("release_year")
        .agg(n_tracks=("track_id", "nunique"), avg_popularity=("track_popularity", "mean"))
        .reset_index()
        .sort_values("release_year")
    )
    out["release_year"] = out["release_year"].astype(int)
    out["avg_popularity"] = out["avg_popularity"].astype(float).round(1)
    out["partial_year"] = out["release_year"] > config.LAST_COMPLETE_YEAR
    return out


def releases_by_decade(tracks: pd.DataFrame) -> pd.DataFrame:
    out = (
        tracks.dropna(subset=["release_decade"])
        .groupby("release_decade")
        .agg(n_tracks=("track_id", "nunique"), avg_popularity=("track_popularity", "mean"))
        .reset_index()
    )
    out["release_decade"] = out["release_decade"].astype(int)
    out["avg_popularity"] = out["avg_popularity"].astype(float).round(1)
    return out


def feature_trends_by_year(tracks: pd.DataFrame, features: list[str] | None = None,
                           min_tracks: int = 30) -> pd.DataFrame:
    """Mean audio features per release year, keeping years with at least
    ``min_tracks`` tracks so averages are not driven by a handful of songs."""
    features = features or ["danceability", "energy", "valence", "acousticness"]
    grouped = tracks.dropna(subset=["release_year"]).groupby("release_year")
    out = grouped[features].mean()
    out["n_tracks"] = grouped.size()
    out = out[out["n_tracks"] >= min_tracks].reset_index()
    out["release_year"] = out["release_year"].astype(int)
    return out


def genre_share_by_decade(memberships: pd.DataFrame, tracks: pd.DataFrame) -> pd.DataFrame:
    """Share of each genre among (track, genre) pairs per release decade."""
    pairs = memberships[["track_id", "playlist_genre"]].drop_duplicates()
    merged = pairs.merge(tracks[["track_id", "release_decade"]], on="track_id").dropna()
    counts = merged.groupby(["release_decade", "playlist_genre"]).size().rename("n").reset_index()
    counts["share"] = counts["n"] / counts.groupby("release_decade")["n"].transform("sum") * 100
    counts["release_decade"] = counts["release_decade"].astype(int)
    return counts


# --------------------------------------------------------------------------- #
# Popularity and audio features
# --------------------------------------------------------------------------- #
def popularity_distribution(tracks: pd.DataFrame, bin_width: int = 10) -> pd.DataFrame:
    """Histogram table of popularity in fixed-width bins (0-9, 10-19, ..., 90-100)."""
    edges = list(range(0, 100, bin_width)) + [101]
    labels = [f"{lo}-{min(hi - 1, 100)}" for lo, hi in zip(edges[:-1], edges[1:])]
    cats = pd.cut(tracks["track_popularity"].astype(float), bins=edges, right=False, labels=labels)
    out = cats.value_counts(sort=False).rename_axis("popularity_bin").reset_index(name="n_tracks")
    out["popularity_bin"] = out["popularity_bin"].astype(str)
    return out


def popularity_tier_counts(tracks: pd.DataFrame) -> pd.DataFrame:
    out = (
        tracks["popularity_tier"].value_counts()
        .reindex(config.POPULARITY_TIER_LABELS, fill_value=0)
        .rename_axis("popularity_tier").reset_index(name="n_tracks")
    )
    out["share"] = (out["n_tracks"] / out["n_tracks"].sum() * 100).round(2)
    return out


def feature_summary(tracks: pd.DataFrame, features: list[str] | None = None) -> pd.DataFrame:
    """Descriptive statistics for audio features (rows = features)."""
    features = features or config.AUDIO_FEATURES
    return tracks[features].astype(float).describe().T.round(3)


def correlation_matrix(tracks: pd.DataFrame, columns: list[str] | None = None,
                       method: str = "pearson") -> pd.DataFrame:
    columns = columns or [*config.AUDIO_FEATURES, "track_popularity"]
    return tracks[columns].astype(float).corr(method=method).round(3)


def popularity_correlations(tracks: pd.DataFrame, features: list[str] | None = None) -> pd.DataFrame:
    """Pearson and Spearman correlation of each feature with popularity,
    sorted by absolute Spearman correlation."""
    features = features or config.AUDIO_FEATURES
    data = tracks[[*features, "track_popularity"]].astype(float)
    pearson = data.corr(method="pearson")["track_popularity"].drop("track_popularity")
    spearman = data.corr(method="spearman")["track_popularity"].drop("track_popularity")
    out = pd.DataFrame({"pearson": pearson, "spearman": spearman}).round(3)
    out = out.reindex(out["spearman"].abs().sort_values(ascending=False).index)
    return out.rename_axis("feature").reset_index()


def features_by_popularity_tier(tracks: pd.DataFrame, features: list[str] | None = None) -> pd.DataFrame:
    """Mean of each feature per popularity tier (rows = tiers in order)."""
    features = features or config.AUDIO_FEATURES
    out = tracks.groupby("popularity_tier")[features].mean().reindex(config.POPULARITY_TIER_LABELS)
    return out.astype(float).round(3)


def popularity_by_category(tracks: pd.DataFrame, column: str) -> pd.DataFrame:
    """Mean/median popularity and count per value of a categorical column."""
    out = (
        tracks.groupby(column)["track_popularity"]
        .agg(n_tracks="count", avg_popularity="mean", median_popularity="median")
        .reset_index()
    )
    out["avg_popularity"] = out["avg_popularity"].astype(float).round(1)
    return out


def top_tracks(tracks: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    cols = ["track_name", "track_artist", "track_album_name", "release_year",
            "primary_genre", "track_popularity"]
    return (
        tracks.sort_values(["track_popularity", "track_name"], ascending=[False, True])
        [cols].head(n).reset_index(drop=True)
    )


# --------------------------------------------------------------------------- #
# Narrative insights (all numbers computed from the data passed in)
# --------------------------------------------------------------------------- #
def generate_insights(tracks: pd.DataFrame, memberships: pd.DataFrame) -> list[str]:
    """Plain-language findings for the dashboard and report."""
    if tracks.empty:
        return ["No tracks match the current filters."]
    insights: list[str] = []
    m = memberships[memberships["track_id"].isin(tracks["track_id"])]

    genres = genre_distribution(m, tracks)
    if not genres.empty:
        top = genres.iloc[0]
        insights.append(
            f"{top['genre_label']} is the most represented genre with "
            f"{int(top['n_tracks']):,} tracks ({top['share']:.1f}% of track-genre pairs)."
        )
        best = genres.sort_values("avg_popularity", ascending=False).iloc[0]
        insights.append(
            f"{best['genre_label']} tracks have the highest mean popularity "
            f"({best['avg_popularity']:.1f} / 100)."
        )

    artists = top_artists_by_count(tracks, 1)
    if not artists.empty:
        a = artists.iloc[0]
        insights.append(
            f"{a['track_artist']} has the most tracks in the selection ({int(a['n_tracks'])})."
        )

    years = releases_by_year(tracks)
    full = years[~years["partial_year"]]
    if len(full):
        peak = full.loc[full["n_tracks"].idxmax()]
        recent_share = tracks["release_year"].ge(2010).mean() * 100
        insights.append(
            f"{int(peak['release_year'])} is the peak release year ({int(peak['n_tracks']):,} tracks); "
            f"{recent_share:.0f}% of tracks were released in 2010 or later."
        )

    corr = popularity_correlations(tracks)
    if not corr.empty and corr["spearman"].notna().any():
        c = corr.iloc[0]
        direction = "higher" if c["spearman"] > 0 else "lower"
        insights.append(
            f"{c['feature'].replace('_', ' ').capitalize()} has the strongest monotonic link with "
            f"popularity (Spearman {c['spearman']:+.2f}): {direction} values go with slightly "
            "higher popularity, but every correlation is weak (|rho| < 0.3)."
            if abs(c["spearman"]) < 0.3 else
            f"{c['feature']} correlates with popularity (Spearman {c['spearman']:+.2f})."
        )

    zero_share = (tracks["track_popularity"] == 0).mean() * 100
    insights.append(f"{zero_share:.1f}% of tracks have a popularity score of 0.")
    return insights
