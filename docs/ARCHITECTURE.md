# Project architecture

## Data flow

```
 TidyTuesday CSV (GitHub, CC0)
          │  src/data_loader.py   download_dataset / load_raw_data / validate_raw_data
          ▼
 data/raw/spotify_songs.csv
          │  src/data_cleaning.py clean_dataset → tracks + memberships + report
          ▼
 data/processed/*.csv + cleaning_report.json
          │  src/database.py      create_database
          ▼
 data/processed/spotify_music.db (SQLite)
          │
          ├── src/analysis.py        pure pandas analytics (tested)
          ├── src/visualizations.py  Plotly figures + static PNG export
          ├── src/modeling.py        features, grouped split, models, metrics
          │        └── models/train_model.py → models/artifacts/{metrics.json, *.joblib}
          │
          ├── notebooks/01-04        narrative analysis using the same modules
          └── dashboard/app.py       Streamlit multipage app (8 pages)
```

`src/pipeline.py` chains acquisition, validation, cleaning, export and the database
build. It is idempotent: run it again at any time to rebuild everything from the source CSV.

## Design decisions

| Decision | Reason |
|---|---|
| Two tables: `tracks` (one row per track) and `memberships` (track × playlist × genre) | A track appears in several playlists and genres. Counting raw rows would double-count tracks in artist and popularity statistics. |
| All paths come from `src/config.py` (`Path(__file__)`) | No machine-specific paths, so the same code runs locally, in CI and on Streamlit Cloud. |
| Raw and processed data are not committed | They are rebuilt automatically from the public source on first run, which keeps the repository small. |
| `metrics.json` is committed and the `.joblib` model is not | The metrics are small and fixed for the dashboard. The 18 MB model is rebuilt with the same seed when it is missing or was built with another scikit-learn version. |
| Pure functions in `src/` and thin dashboard pages | The logic is unit-tested without Streamlit, and the notebooks and dashboard can't drift apart. |
| Read-only, parameterised SQL | Queries come from a fixed catalogue and user values are bound as parameters, never formatted into SQL. |
| Artist-grouped train/test split | Prevents the same artist (or a re-release of the same song) from being in both train and test. |
| `dashboard/app_pages/` instead of `dashboard/pages/` | Streamlit treats a `pages/` folder as the legacy auto-discovered multipage API, which conflicts with `st.navigation`. |

## Directory map

```
music-data-analysis/
├── .github/workflows/tests.yml     CI: build data, run pytest
├── .streamlit/config.toml          dark theme, green accent
├── dashboard/
│   ├── app.py                      entry point (navigation, sidebar filters)
│   ├── common.py                   cached loaders, filters, UI helpers
│   └── app_pages/                  overview, artists, genres, trends,
│                                   characteristics, popularity,
│                                   machine_learning, about
├── data/raw/ , data/processed/     generated (git-ignored)
├── docs/                           DATASET.md, ARCHITECTURE.md, screenshots/
├── models/
│   ├── train_model.py              trains baseline, logistic regression, random forest
│   ├── evaluate_model.py           re-evaluates the saved model, writes figures
│   └── artifacts/metrics.json
├── notebooks/                      01-04 + _build_notebooks.py (generator)
├── reports/figures/                exported PNG charts
├── src/
│   ├── config.py  data_loader.py  data_cleaning.py  pipeline.py
│   ├── analysis.py  database.py  visualizations.py  modeling.py
├── tests/                          pytest: cleaning, analysis, database, modeling, dashboard
├── requirements.txt / requirements-dev.txt
└── README.md, LICENSE
```

## SQLite schema

```sql
tracks(track_id PK, track_name, track_artist, track_popularity CHECK 0-100,
       track_album_id, track_album_name, release_date, release_year, release_decade,
       primary_genre, genres, n_playlists, n_genres, <audio features>, popularity_tier, ...)
playlist_tracks(track_id FK, playlist_id, playlist_name, playlist_genre, playlist_subgenre,
                PK(track_id, playlist_id, playlist_genre, playlist_subgenre))
VIEW artists(artist, n_tracks, n_albums, avg_popularity, max_popularity, first_year, last_year)
```

Indexes: `tracks(track_artist)`, `tracks(release_year)`, `tracks(track_popularity)`,
`playlist_tracks(playlist_genre)`.
