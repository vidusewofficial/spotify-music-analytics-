import pandas as pd
import streamlit as st

import common
from src import config

common.page_header("About", "Project, dataset, methodology and limitations")

st.markdown("""
**Spotify Music Analytics** is an end-to-end data science portfolio project: a reproducible
pipeline downloads a public music dataset, validates and cleans it, stores it in SQLite,
analyses artists, genres, trends, audio features and popularity, trains a popularity
classifier and presents everything in this dashboard. Every number on every page is computed
from the data at run time.
""")

a, b = st.columns(2)
with a.container(border=True, height="stretch"):
    st.subheader(":material/dataset: Dataset", anchor=False)
    st.markdown(f"""
- **Name:** {config.DATASET_NAME}
- **Source page:** [TidyTuesday readme]({config.DATASET_PAGE})
- **Download:** [spotify_songs.csv]({config.DATASET_URL})
- **Collected with:** the [spotifyr](https://www.rcharlie.com/spotifyr/) R package
  (Charlie Thompson, Josiah Parry, Donal Phipps and Tom Wolff) from the Spotify Web API;
  playlist sampling approach by Kaylin Pavlik.
- **Licence:** the TidyTuesday repository is released under **CC0 1.0 Universal**.
  The underlying metadata originates from Spotify; this project uses it for
  non-commercial, educational analysis and does not call the Spotify API.
- **Snapshot:** collected January 2020 (2020 is a partial year).
""")
with b.container(border=True, height="stretch"):
    st.subheader(":material/account_tree: Pipeline", anchor=False)
    st.markdown("""
1. **Acquire:** download the CSV from GitHub (automatic on first run).
2. **Validate:** schema, missing values, duplicates, value ranges.
3. **Clean:** standardise text, convert types, parse dates of mixed precision, drop
   unattributable rows, set impossible values to missing.
4. **Model the data:** one row per track plus a track-playlist-genre table.
5. **Store:** SQLite database with indexes and an `artists` view.
6. **Analyse and visualise:** `src/analysis.py` and `src/visualizations.py`.
7. **Predict:** artist-grouped train/test split, baseline, logistic regression, random forest.
""")

st.subheader(":material/cleaning_services: Cleaning report", anchor=False)
try:
    report = common.load_cleaning_report()
    rows = [
        ("Raw rows (track-playlist records)", report["raw_rows"]),
        ("Raw distinct track IDs", report["raw_unique_tracks"]),
        ("Rows dropped: missing name/artist/album", report["rows_dropped_missing_identifiers"]),
        ("Exact duplicate rows removed", report["exact_duplicate_rows_removed"]),
        ("Duplicate track-playlist-genre records removed",
         report["duplicate_track_playlist_genre_records_removed"]),
        ("Track-playlist pairs with several genre labels (kept)",
         report["track_playlist_pairs_with_multiple_genre_labels"]),
        ("Invalid values set to missing", sum(report["invalid_values_set_to_nan"].values())),
        ("Release dates with year-only precision",
         report["release_date_precision_counts"].get("year", 0)),
        ("Same title and artist under different IDs (kept)",
         report["same_name_and_artist_different_id"]),
        ("Clean track-playlist-genre records", report["clean_membership_rows"]),
        ("Clean distinct tracks", report["clean_unique_tracks"]),
    ]
    st.dataframe(pd.DataFrame(rows, columns=["Step", "Count"]), hide_index=True,
                 alt="Counts of rows affected by each cleaning step",
                 column_config={"Count": st.column_config.NumberColumn(format="%d")})
    st.caption("Same-title duplicates are kept on purpose: Spotify gives singles, album versions "
               "and re-releases separate IDs and separate popularity scores.")
except Exception as exc:  # noqa: BLE001
    st.warning(f"Cleaning report unavailable: {exc}")

st.subheader(":material/warning: Limitations", anchor=False)
st.markdown("""
- Tracks were sampled from genre playlists, so the data over-represents recent, playlist-friendly
  music and six broad genres; it is not a random sample of all music.
- Popularity is a snapshot from January 2020 and depends on recent plays.
- Genre labels belong to playlists, not tracks; one track can carry several genres.
- `track_artist` holds a single artist string, so featured artists are not credited separately.
""")

st.subheader(":material/person: Author", anchor=False)
st.markdown("""
**Vidushi Sewnika**, Data Science Student.

Built with Python, pandas, NumPy, Matplotlib, Seaborn, Plotly, SQLite, scikit-learn and
Streamlit. This project is not affiliated with, sponsored or endorsed by Spotify.
""")
