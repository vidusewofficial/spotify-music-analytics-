# 🎧 Spotify Music Analytics

**An end-to-end data science project: from a public music dataset to cleaning, SQL,
exploratory analysis, a popularity classifier and an interactive Streamlit dashboard.**

[![tests](https://github.com/<your-username>/<your-repo>/actions/workflows/tests.yml/badge.svg)](https://github.com/<your-username>/<your-repo>/actions)
![Python](https://img.shields.io/badge/python-3.13-blue)
![Streamlit](https://img.shields.io/badge/streamlit-1.68-ff4b4b)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

| | |
|---|---|
| **GitHub repository** | `https://github.com/<your-username>/<your-repo>` *(add after creating the repository)* |
| **Live dashboard** | `https://<your-app-name>.streamlit.app` *(add after deploying)* |
| **Author** | Vidushi Sewnika, Data Science Student |

> Not affiliated with, sponsored or endorsed by Spotify. "Spotify" is used only to
> describe the data source.

![Dashboard overview](docs/screenshots/01_overview.png)

---

## Contents

1. [Highlights](#highlights)
2. [Dataset](#dataset)
3. [Project structure](#project-structure)
4. [Installation](#installation)
5. [Usage](#usage)
6. [Results](#results)
7. [Machine learning](#machine-learning)
8. [Dashboard](#dashboard)
9. [Testing](#testing)
10. [Deployment on Streamlit Community Cloud](#deployment-on-streamlit-community-cloud)
11. [Limitations](#limitations)
12. [License and attribution](#license-and-attribution)

## Highlights

- **Reproducible pipeline:** downloads the public dataset, validates the schema, cleans it, exports CSVs and builds a SQLite database with one command.
- **Careful data modelling:** handles tracks that appear in several playlists and genres, release dates of mixed precision and impossible values, and logs every decision in a cleaning report.
- **Analysis:** artists, genres, sub-genres, release trends, audio features, correlations and popularity.
- **SQL:** a normalised SQLite schema with indexes, an `artists` view and 10 parameterised analytical queries.
- **Machine learning:** a popularity classifier with leakage controls (artist-grouped split, threshold computed on the training set only), a baseline, logistic regression and a random forest, plus a confusion matrix, ROC curves and permutation importance.
- **Dashboard:** 8-page dark-theme Streamlit app with KPI cards, global filters, Plotly charts, data tables and a what-if predictor.
- **Tests:** 49 pytest tests covering cleaning, analysis, SQL, modelling and every dashboard page, run in CI with GitHub Actions.

## Dataset

**TidyTuesday 2020-01-21, *Spotify Songs*.** About 32,800 rows (28,356 tracks) sampled from
playlists in six genres, collected in January 2020 with the
[`spotifyr`](https://www.rcharlie.com/spotifyr/) R package from the Spotify Web API.

- Source: <https://github.com/rfordatascience/tidytuesday/blob/main/data/2020/2020-01-21/readme.md>
- Licence: the TidyTuesday repository is **CC0 1.0 Universal**. The underlying metadata comes from Spotify, and this project uses it for non-commercial, educational analysis.
- The CSV is **not stored in this repository**. It is downloaded automatically on first run.
- The project does **not** call the Spotify API, and it uses no credentials or personal listening data.

Full schema, quality findings and cleaning decisions: [`docs/DATASET.md`](docs/DATASET.md).

## Project structure

```
music-data-analysis/
├── data/                      raw/ and processed/ (generated, git-ignored)
├── notebooks/                 01 understanding · 02 cleaning · 03 EDA · 04 visualisation
├── src/                       config, data_loader, data_cleaning, pipeline,
│                              analysis, database, visualizations, modeling
├── dashboard/                 app.py (entry point), common.py, app_pages/ (8 pages)
├── models/                    train_model.py, evaluate_model.py, artifacts/metrics.json
├── reports/figures/           exported PNG charts
├── tests/                     pytest suite
├── docs/                      DATASET.md, ARCHITECTURE.md, screenshots/
├── .streamlit/config.toml     theme
├── .github/workflows/         CI
├── requirements.txt           runtime dependencies (used by Streamlit Cloud)
└── requirements-dev.txt       + pytest, Jupyter, python-docx
```

Design decisions and data flow: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## Installation

Requires **Python 3.13** (3.11+ should work) and Git.

```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>

python -m venv .venv
# Windows:  .venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate

pip install -r requirements-dev.txt
```

## Usage

Run all commands from the project root.

```bash
# 1. Download, validate, clean, export and build SQLite (+ PNG figures)
python -m src.pipeline --figures

# 2. Train and evaluate the popularity models
python -m models.train_model
python -m models.evaluate_model

# 3. Launch the dashboard (opens http://localhost:8501)
streamlit run dashboard/app.py

# 4. Explore the notebooks
jupyter lab notebooks/

# 5. Run the tests
python -m pytest
```

Steps 1 and 2 are optional before step 3. The dashboard builds the data automatically on
first start and refits the model if it is missing.

## Results

All figures are computed from the cleaned data (28,352 tracks).

| Metric | Value |
|---|---|
| Distinct tracks / artists / albums | 28,352 / 10,692 / 22,543 |
| Genres / sub-genres / playlists | 6 / 24 / 471 |
| Mean popularity (0-100) | 39.3 |
| Release years | 1957 – 2020 (72% released 2010 or later) |

**Key findings**

- **Genres are balanced by design** (15–18% each). EDM has the most tracks (5,537). **Pop has the highest mean popularity (45.9)** and EDM the lowest (34.1).
- **Queen** is the most represented artist (130 tracks). Among artists with at least 5 tracks, **DaBaby** (83.7) and **Roddy Ricch** (83.4) have the highest mean popularity.
- **Releases peak in 2019** (7,406 tracks), which reflects how the playlists were sampled.
- **Energy and loudness** are strongly correlated (r = 0.68), and **energy and acousticness** negatively (r = −0.55).
- **No single audio feature predicts popularity well.** All |Spearman ρ| are below 0.2. The strongest is instrumentalness (ρ = −0.17): instrumental tracks tend to be less popular.
- 9.2% of tracks have a popularity of 0.

| | |
|---|---|
| ![Genres](reports/figures/02_genre_distribution.png) | ![Correlation](reports/figures/08_correlation_heatmap.png) |
| ![Popularity by genre](reports/figures/09_popularity_by_genre.png) | ![Features by tier](reports/figures/10_features_by_popularity_tier.png) |

## Machine learning

**Task:** classify whether a track is *popular*, meaning `track_popularity ≥ 58` (the top quartile of the training set).

**Features:** 7 audio features, loudness, tempo, duration, release year, primary genre, key and mode.

**Leakage controls**
- Train/test split **grouped by artist** (80/20, `GroupShuffleSplit`), so no artist appears in both sets.
- The popularity threshold is computed on the **training split only**.
- Excluded: popularity-derived columns, IDs, names, artist, album and playlist counts.
- All preprocessing (imputation, scaling, one-hot encoding) runs inside a scikit-learn `Pipeline`.

**Test-set results (5,727 tracks by unseen artists)**

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | CV ROC-AUC (5-fold, grouped) |
|---|---|---|---|---|---|---|
| Baseline (majority class) | 0.737 | 0.000 | 0.000 | 0.000 | 0.500 | – |
| Logistic regression | 0.596 | 0.365 | 0.721 | 0.484 | 0.692 | 0.674 ± 0.014 |
| **Random forest** | 0.716 | 0.467 | 0.575 | **0.515** | **0.748** | 0.725 ± 0.015 |

Accuracy is misleading here: the majority-class baseline already scores 0.737. The random
forest is clearly better at **ranking** tracks (ROC-AUC 0.748 vs 0.5), but performance is
moderate. Popularity depends on things this dataset does not contain, such as marketing,
artist fame and playlist placement. Permutation importance ranks **primary genre**,
**release year**, **loudness** and **instrumentalness** highest.

| | |
|---|---|
| ![Confusion matrix](reports/figures/11_confusion_matrix.png) | ![Feature importance](reports/figures/12_feature_importance.png) |

## Dashboard

| Page | What it shows |
|---|---|
| Overview | KPI cards, release trend, top 10 artists, genre donut, feature means, popularity histogram, correlation heatmap, generated insights, ML summary, SQL explorer |
| Artist analytics | Ranking by track count or mean popularity (with minimum tracks), artist profile with radar chart and track list |
| Genre analytics | Genre shares, popularity by genre (bar and box), sub-genre treemap and table, genre audio heatmap |
| Music trends | Releases by year and decade, genre mix by decade, audio features over time |
| Song characteristics | Energy, danceability and tempo distributions, any-feature explorer (optionally split by genre), correlation matrix, summary statistics |
| Popularity analysis | Distribution, tiers, correlations with popularity, popularity across feature deciles, comparisons by genre, decade, mode and key, top tracks |
| Machine learning | Metrics vs baseline, model comparison, confusion matrix, ROC curves, feature importance, what-if predictor, limitations |
| About | Source, licence, pipeline, cleaning report, limitations, author |

The sidebar filters (genres, release year, popularity) apply to the analytics pages and
keep their values when you switch pages.

### Screenshots

Captured from the running app and stored in [`docs/screenshots/`](docs/screenshots):

| | |
|---|---|
| ![Artists](docs/screenshots/02_artists.png) | ![Genres](docs/screenshots/03_genres.png) |
| ![Trends](docs/screenshots/04_trends.png) | ![Popularity](docs/screenshots/06_popularity.png) |
| ![Characteristics](docs/screenshots/05_characteristics.png) | ![Machine learning](docs/screenshots/07_machine_learning.png) |

To refresh them, run the app, open each page in your browser and save a full-page
screenshot with the same file name (for example with the browser's *Capture full size
screenshot* command in the developer tools).

## Testing

```bash
python -m pytest            # 49 tests
```

| File | Covers |
|---|---|
| `tests/test_data_cleaning.py` | validation, date parsing, type coercion, duplicates, missing and invalid values, track/genre aggregation |
| `tests/test_analysis.py` | summaries, artist and genre rankings, filters, distributions, correlations, insights |
| `tests/test_database.py` | schema, every catalogue query, parameter binding (SQL injection), read-only connection, constraints |
| `tests/test_modeling.py` | artist-grouped split, train-only threshold, models beat baseline, feature importance |
| `tests/test_dashboard.py` | every page renders (Streamlit `AppTest`), filters work, empty-filter warning |

The data-dependent tests are skipped until `python -m src.pipeline` has been run.

## Deployment on Streamlit Community Cloud

1. Push this project to a **public GitHub repository** (see the Word guide or the commands below).
2. Sign in at <https://share.streamlit.io> with GitHub and click **Create app → Deploy a public app from GitHub**.
3. Fill in:
   - **Repository:** `<your-username>/<your-repo>`
   - **Branch:** `main`
   - **Main file path:** `dashboard/app.py`
   - **Advanced settings → Python version:** `3.13`
4. Click **Deploy**. On the first start the app downloads the dataset (about 8 MB), cleans it and builds SQLite. This takes a few seconds and is then cached.
5. Copy the app URL into the *Live dashboard* row at the top of this README.

The app needs **no secrets**. The ML page reads the committed `models/artifacts/metrics.json`
and refits the seeded random forest (about 10–20 s) the first time someone uses the predictor.

Updating: every `git push` to `main` redeploys the app automatically.

```bash
git add .
git commit -m "Describe the change"
git push
```

## Limitations

- The tracks were sampled from genre playlists, which favours recent, playlist-friendly music. Results don't generalise to all music.
- Popularity is a January 2020 snapshot, and 2020 is a partial year.
- Genre labels belong to playlists, not songs.
- The model shows association, not causation. Audio features explain only part of popularity.

## License and attribution

- Code: [MIT](LICENSE) © 2026 Vidushi Sewnika.
- Data: TidyTuesday (R4DS Online Learning Community), 2020-01-21 *Spotify Songs*, CC0 1.0, collected with spotifyr (Charlie Thompson, Josiah Parry, Donal Phipps, Tom Wolff) from the Spotify Web API.
- Built with Python, pandas, NumPy, Matplotlib, Seaborn, Plotly, SQLite, scikit-learn and Streamlit.
