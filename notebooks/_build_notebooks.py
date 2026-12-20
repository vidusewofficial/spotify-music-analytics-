"""Generate the project notebooks from source (keeps them reviewable in Git).

    python notebooks/_build_notebooks.py          # write the .ipynb files
    jupyter nbconvert --to notebook --execute --inplace notebooks/0*.ipynb

The notebooks import the same `src` modules as the dashboard, so every number
shown is computed by the tested project code.
"""

from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).resolve().parent

SETUP = """\
import sys
from pathlib import Path

# Make the project root importable regardless of where Jupyter was started.
ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "src" / "config.py").exists())
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from src import config
pd.set_option("display.max_columns", 40)
pd.set_option("display.width", 140)
%matplotlib inline"""


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip())


def code(text: str):
    return nbf.v4.new_code_cell(text.strip())


def write(name: str, cells: list) -> None:
    nb = nbf.v4.new_notebook()
    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    }
    nbf.write(nb, HERE / name)
    print("wrote", name)


# --------------------------------------------------------------------------- #
write("01_data_understanding.ipynb", [
    md("""
# 01 · Data understanding

**Goal:** understand the structure, content and quality of the raw dataset before cleaning it.

**Dataset:** *TidyTuesday 2020-01-21 — Spotify Songs*: about 32k rows of tracks sampled from
Spotify playlists in six genres, collected with the `spotifyr` R package from the Spotify Web API.
The TidyTuesday repository is released under CC0 1.0. The file is downloaded automatically
on first use. It is not committed to Git.
"""),
    code(SETUP),
    code("""
from src.data_loader import load_raw_data, validate_raw_data

raw = load_raw_data(download_if_missing=True)
print(f"Source: {config.DATASET_URL}")
print(f"Shape: {raw.shape[0]:,} rows x {raw.shape[1]} columns")
raw.head()
"""),
    md("## Columns and data types"),
    code("""
info = pd.DataFrame({
    "dtype": raw.dtypes.astype(str),
    "non_null": raw.notna().sum(),
    "missing": raw.isna().sum(),
    "unique": raw.nunique(),
    "example": raw.iloc[0],
})
info
"""),
    md("""
The 23 columns fall into four groups:

| Group | Columns |
|---|---|
| Track identity | `track_id`, `track_name`, `track_artist`, `track_popularity` |
| Album | `track_album_id`, `track_album_name`, `track_album_release_date` |
| Playlist (where the track was found) | `playlist_name`, `playlist_id`, `playlist_genre`, `playlist_subgenre` |
| Audio features (Spotify API) | `danceability`, `energy`, `key`, `loudness`, `mode`, `speechiness`, `acousticness`, `instrumentalness`, `liveness`, `valence`, `tempo`, `duration_ms` |
"""),
    md("## Automated validation"),
    code("""
report = validate_raw_data(raw)
report.to_dict()
"""),
    md("## Granularity: one row per track *per playlist*"),
    code("""
n_rows, n_ids = len(raw), raw["track_id"].nunique()
print(f"Rows: {n_rows:,} | distinct track IDs: {n_ids:,} | repeated IDs: {n_rows - n_ids:,}")

per_track = raw.groupby("track_id").agg(playlists=("playlist_id", "nunique"),
                                        genres=("playlist_genre", "nunique"))
print("\\nTracks by number of genres they appear in:")
print(per_track["genres"].value_counts().sort_index())
"""),
    md("""
A track that sits in several playlists appears several times, possibly with different genres.
Popularity and audio features stay the same across those rows. So the cleaning step builds:

* a **track-level table** (one row per `track_id`) for artist, popularity and audio analysis;
* a **membership table** (track × playlist × genre) for genre analysis.
"""),
    md("## Missing values"),
    code("""
raw[raw[["track_name", "track_artist", "track_album_name"]].isna().any(axis=1)]
"""),
    md("Only 5 rows (4 tracks) are missing, and they lack name, artist and album together. They cannot be attributed to an artist, so they are dropped during cleaning."),
    md("## Release dates come in three precisions"),
    code("""
lengths = raw["track_album_release_date"].str.len().value_counts()
examples = raw.groupby(raw["track_album_release_date"].str.len())["track_album_release_date"].first()
pd.DataFrame({"rows": lengths, "example": examples})
"""),
    md("## Value ranges of numeric columns"),
    code("""
raw.describe().T.round(3)
"""),
    code("""
print("Tracks with tempo = 0:", (raw["tempo"] == 0).sum())
print("Tracks with popularity = 0:", (raw["track_popularity"] == 0).sum())
print("Release years:", raw["track_album_release_date"].str[:4].astype(int).agg(["min", "max"]).tolist())
"""),
    md("## Categorical overview"),
    code("""
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
raw["playlist_genre"].value_counts().plot.bar(ax=axes[0], color="#2BD574", title="Rows per playlist genre")
raw["playlist_subgenre"].value_counts().head(12).plot.barh(ax=axes[1], color="#338CED",
                                                         title="Top 12 sub-genres (rows)")
axes[1].invert_yaxis()
plt.tight_layout()
"""),
    md("""
## Findings

1. 32,833 rows describe 28,356 distinct tracks, because tracks repeat across playlists and genres.
2. Missing data is minimal: 5 rows with no name, artist or album.
3. One track has `tempo = 0`, which is impossible. It will be set to missing.
4. Release dates mix day, month and year precision and must be parsed with care.
5. Popularity is on a 0–100 scale, and about 8% of rows have popularity 0.
6. Data was collected in January 2020, so 2020 is a partial year.
"""),
])

# --------------------------------------------------------------------------- #
write("02_data_cleaning.ipynb", [
    md("""
# 02 · Data cleaning

This notebook runs and explains the cleaning functions in `src/data_cleaning.py`.
The functions are unit-tested in `tests/test_data_cleaning.py`.
"""),
    code(SETUP),
    code("""
from src.data_loader import load_raw_data
from src import data_cleaning as dc

raw = load_raw_data()
raw.shape
"""),
    md("## Step 1 · Standardise text and convert types"),
    code("""
df = dc.convert_types(dc.standardize_text(raw))
df.dtypes.value_counts()
"""),
    md("## Step 2 · Handle missing values"),
    code("""
df, info = dc.handle_missing_values(df)
info
"""),
    md("""
## Step 3 · Duplicates

* exact duplicate rows are removed;
* repeated (track, playlist, genre, sub-genre) records are removed;
* the same (track, playlist) pair with *different* genre labels is **kept**, because some playlists carry more than one genre label in the source.
"""),
    code("""
df, info = dc.remove_duplicates(df)
info
"""),
    md("## Step 4 · Impossible values become missing (not deleted)"),
    code("""
df, info = dc.fix_invalid_values(df)
info
"""),
    md("## Step 5 · Parse release dates of mixed precision"),
    code("""
dates = dc.parse_release_date(df["track_album_release_date"])
dates["release_date_precision"].value_counts()
"""),
    code("""
pd.concat([df["track_album_release_date"], dates], axis=1).drop_duplicates("release_date_precision")
"""),
    md("## Step 6 · Full pipeline: `clean_dataset`"),
    code("""
tracks, memberships, report = dc.clean_dataset(raw)
print(f"tracks: {tracks.shape}, memberships: {memberships.shape}")
{k: v for k, v in report.items() if k != "track_ids_dropped_missing_identifiers"}
"""),
    code("""
tracks[["track_id", "track_name", "track_artist", "track_popularity", "release_date",
        "release_year", "primary_genre", "genres", "n_genres", "duration_min", "popularity_tier"]].head()
"""),
    md("## Checks on the cleaned data"),
    code("""
assert tracks["track_id"].is_unique
assert tracks["track_popularity"].between(0, 100).all()
assert tracks[config.UNIT_FEATURES].stack().between(0, 1).all()
assert memberships.merge(tracks[["track_id"]], on="track_id").shape[0] == len(memberships)
print("All checks passed")
print("Remaining missing values:", report["remaining_missing_values"])
"""),
    md("""
### Same title, different ID

Spotify gives singles, album versions and re-releases separate IDs, and each has its own popularity.
These rows are **kept** but reported:
"""),
    code("""
dupes = tracks[tracks.duplicated(["track_name", "track_artist"], keep=False)]
dupes.sort_values(["track_artist", "track_name"])[["track_name", "track_artist", "track_album_name",
                                                   "release_year", "track_popularity"]].head(8)
"""),
    md("## Save processed data and build the SQLite database"),
    code("""
from src.database import create_database, table_counts

dc.save_processed(tracks, memberships, report)
create_database(tracks, memberships)
print(sorted(p.name for p in config.PROCESSED_DIR.iterdir()))
table_counts()
"""),
])

# --------------------------------------------------------------------------- #
write("03_exploratory_analysis.ipynb", [
    md("""
# 03 · Exploratory analysis

The questions below are answered with the functions in `src/analysis.py` and with SQL
queries against the SQLite database (`src/database.py`).
"""),
    code(SETUP),
    code("""
from src import analysis, database
from src.data_loader import load_processed_data

tracks, memberships = load_processed_data()
analysis.dataset_summary(tracks, memberships)
"""),
    md("## 1 · Most represented artists"),
    code("analysis.top_artists_by_count(tracks, 10)"),
    md("## 2 · Most popular artists (at least 5 tracks)"),
    code("analysis.top_artists_by_popularity(tracks, 10, min_tracks=5)"),
    md("Ranking by mean popularity without a minimum track count would favour artists with one hit. The 5-track minimum keeps the ranking meaningful."),
    md("## 3 · Genre distribution"),
    code("analysis.genre_distribution(memberships, tracks)"),
    code("analysis.subgenre_distribution(memberships, tracks, n=10)"),
    md("## 4 · Releases by year and decade"),
    code("""
years = analysis.releases_by_year(tracks)
years.tail(12)
"""),
    code("analysis.releases_by_decade(tracks)"),
    md("## 5 · Popularity distribution"),
    code("""
display(analysis.popularity_distribution(tracks))
analysis.popularity_tier_counts(tracks)
"""),
    md("## 6 · Song characteristics"),
    code("analysis.feature_summary(tracks)"),
    code("analysis.genre_feature_profile(memberships, tracks)"),
    md("## 7 · Correlation between features"),
    code("""
corr = analysis.correlation_matrix(tracks)
pairs = (corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1)).stack()
             .rename("r").reset_index().assign(abs_r=lambda d: d["r"].abs())
             .sort_values("abs_r", ascending=False))
pairs.head(8)
"""),
    md("## 8 · Popularity vs audio features"),
    code("analysis.popularity_correlations(tracks)"),
    code("analysis.features_by_popularity_tier(tracks, config.UNIT_FEATURES)"),
    code("""
analysis.popularity_by_category(tracks, "mode_label")
"""),
    md("## 9 · SQL analytics"),
    code("""
for name in ["genre_summary", "popularity_by_decade", "cross_genre_tracks"]:
    desc, sql, _ = database.QUERIES[name]
    print(f"-- {desc}")
    display(database.run_named_query(name))
"""),
    md("## Generated insights"),
    code("""
for line in analysis.generate_insights(tracks, memberships):
    print("•", line)
"""),
    md("""
## Conclusions

* Genres are roughly balanced (15–18% each), because the source sampled about 5,000 tracks per genre.
* Most tracks are recent. The release distribution reflects how the playlists were sampled, not the history of music.
* Energy and loudness are strongly correlated (r ≈ 0.68), and energy and acousticness are negatively correlated (r ≈ −0.55).
* **Popularity is only weakly related to any single audio feature** (all |Spearman ρ| < 0.2). Genre and release year differ more clearly between popular and less popular tracks.
"""),
])

# --------------------------------------------------------------------------- #
write("04_data_visualization.ipynb", [
    md("""
# 04 · Data visualisation

Static figures (Matplotlib/Seaborn) are exported to `reports/figures/`. Interactive versions
(Plotly) are the same functions the Streamlit dashboard uses.
"""),
    code(SETUP),
    code("""
import plotly.io as pio
from IPython.display import Image, display

from src import analysis
from src import visualizations as viz
from src.data_loader import load_processed_data

pio.renderers.default = "notebook_connected"   # small notebook files; loads plotly.js from CDN
tracks, memberships = load_processed_data()
"""),
    md("## Export all static report figures"),
    code("""
paths = viz.save_static_figures(tracks, memberships)
[p.name for p in paths]
"""),
    md("### Top artists"),
    code('display(Image(filename=str(config.FIGURES_DIR / "01_top_artists.png"), width=700))'),
    md("### Top genres"),
    code('display(Image(filename=str(config.FIGURES_DIR / "02_genre_distribution.png"), width=650))'),
    md("### Release trend"),
    code('display(Image(filename=str(config.FIGURES_DIR / "03_release_trend.png"), width=800))'),
    md("### Popularity distribution"),
    code('display(Image(filename=str(config.FIGURES_DIR / "04_popularity_distribution.png"), width=650))'),
    md("### Energy, danceability and tempo distributions"),
    code("""
for name in ["05_energy_distribution.png", "06_danceability_distribution.png", "07_tempo_distribution.png"]:
    display(Image(filename=str(config.FIGURES_DIR / name), width=600))
"""),
    md("### Correlation heatmap"),
    code('display(Image(filename=str(config.FIGURES_DIR / "08_correlation_heatmap.png"), width=750))'),
    md("### Popularity comparisons"),
    code("""
display(Image(filename=str(config.FIGURES_DIR / "09_popularity_by_genre.png"), width=700))
display(Image(filename=str(config.FIGURES_DIR / "10_features_by_popularity_tier.png"), width=800))
"""),
    md("## Interactive Plotly figures (as used in the dashboard)"),
    code("""
viz.releases_line(analysis.releases_by_year(tracks), title="Tracks by album release year").show()
"""),
    code("""
viz.genre_donut(analysis.genre_distribution(memberships, tracks), title="Genre distribution").show()
"""),
    code("""
viz.popularity_correlation_bar(analysis.popularity_correlations(tracks)).show()
"""),
    md("""
> GitHub does not render interactive Plotly output. Run the notebook locally, or open the
> Streamlit dashboard, to use these charts. The PNG figures above are always visible.
"""),
])
