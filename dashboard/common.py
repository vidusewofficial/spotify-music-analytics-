"""Shared helpers for the dashboard pages: cached data access, global filters
and small UI building blocks."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import analysis, config  # noqa: E402
from src.data_loader import load_processed_data  # noqa: E402

PLOTLY_CONFIG = {"displaylogo": False, "responsive": True,
                 "modeBarButtonsToRemove": ["lasso2d", "select2d"]}

FILTER_KEYS = ("f_genres", "f_years", "f_popularity")


# --------------------------------------------------------------------------- #
# Cached data
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner="Preparing the dataset (first run downloads and cleans it)...")
def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Cleaned ``(tracks, memberships)``; builds them on first run if needed."""
    return load_processed_data(build_if_missing=True)


@st.cache_data(show_spinner=False)
def load_cleaning_report() -> dict:
    load_data()  # make sure the pipeline has run
    return json.loads(config.CLEANING_REPORT_JSON.read_text(encoding="utf-8"))


@st.cache_data(show_spinner="Loading model metrics...")
def load_metrics() -> dict:
    """Saved metrics; trains the models once if the file is missing."""
    if not config.METRICS_JSON.exists():
        from models.train_model import train

        train(save=True, run_cv=False, verbose=False)
    return json.loads(config.METRICS_JSON.read_text(encoding="utf-8"))


@st.cache_resource(show_spinner="Loading the popularity model...")
def load_model():
    """The fitted Random Forest pipeline.

    Uses the saved joblib file when it was produced by the installed
    scikit-learn version; otherwise refits the identical, seeded pipeline on
    the same artist-grouped training split (about 10-20 seconds).
    """
    import sklearn

    from src import modeling

    if config.MODEL_PATH.exists():
        try:
            import joblib

            bundle = joblib.load(config.MODEL_PATH)
            if bundle.get("sklearn_version") == sklearn.__version__:
                return bundle["model"], bundle["threshold"]
        except Exception:  # noqa: BLE001 - fall through to retraining
            pass
    tracks, _ = load_data()
    split = modeling.split_data(tracks)
    model = modeling.build_models()["Random forest"]
    model.fit(split.X_train, split.y_train)
    return model, split.threshold


# --------------------------------------------------------------------------- #
# Global filters (rendered in the sidebar by app.py, read by every page)
# --------------------------------------------------------------------------- #
def init_filter_state(tracks: pd.DataFrame, memberships: pd.DataFrame) -> None:
    years = tracks["release_year"].dropna()
    defaults = {
        "f_genres": [],
        "f_years": (int(years.min()), int(years.max())),
        "f_popularity": (0, 100),
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def render_sidebar_filters(tracks: pd.DataFrame, memberships: pd.DataFrame) -> None:
    years = tracks["release_year"].dropna()
    genres = sorted(memberships["playlist_genre"].dropna().unique())
    with st.sidebar:
        st.subheader("Filters", anchor=False)
        st.multiselect(
            "Genres", genres, key="f_genres",
            format_func=lambda g: config.GENRE_LABELS.get(g, g),
            placeholder="All genres", persist_state="session",
            help="A track matches if it appears in a playlist of any selected genre.",
        )
        st.slider("Release year", int(years.min()), int(years.max()), key="f_years",
                  persist_state="session")
        st.slider("Popularity", 0, 100, key="f_popularity", persist_state="session",
                  help="Spotify popularity score (0-100) at the time of collection.")
        st.button("Reset filters", icon=":material/restart_alt:", on_click=reset_filters,
                  width="stretch")


def reset_filters() -> None:
    for key in FILTER_KEYS:
        st.session_state.pop(key, None)


def filtered_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Tracks and memberships after the sidebar filters are applied."""
    tracks, memberships = load_data()
    genres = st.session_state.get("f_genres") or None
    f_tracks = analysis.filter_tracks(
        tracks, memberships, genres=genres,
        year_range=st.session_state.get("f_years"),
        popularity_range=st.session_state.get("f_popularity"),
    )
    f_members = analysis.filter_memberships(memberships, f_tracks, genres=genres)
    return f_tracks, f_members


def filters_caption(n_tracks: int) -> str:
    tracks, _ = load_data()
    genres = st.session_state.get("f_genres") or []
    g = ", ".join(config.GENRE_LABELS.get(x, x) for x in genres) or "all genres"
    y0, y1 = st.session_state.get("f_years", (None, None))
    p0, p1 = st.session_state.get("f_popularity", (0, 100))
    return (f"{n_tracks:,} of {len(tracks):,} tracks · {g} · released {y0}-{y1} · "
            f"popularity {p0}-{p1}")


def require_rows(df: pd.DataFrame) -> None:
    """Stop the page with a friendly message when filters leave no data."""
    if df.empty:
        st.warning("No tracks match the current filters. Widen the filters in the sidebar.",
                   icon=":material/filter_alt_off:")
        st.stop()


# --------------------------------------------------------------------------- #
# UI helpers
# --------------------------------------------------------------------------- #
def page_header(title: str, subtitle: str, n_tracks: int | None = None) -> None:
    st.title(title, anchor=False)
    st.caption(subtitle)
    if n_tracks is not None:
        st.caption(f":material/filter_alt: {filters_caption(n_tracks)}")


def chart(fig, alt: str, key: str) -> None:
    st.plotly_chart(fig, theme=None, config=PLOTLY_CONFIG, alt=alt, key=key)


def fmt_int(x) -> str:
    return f"{int(x):,}"
