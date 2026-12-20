"""Spotify Music Analytics - Streamlit entry point.

Run locally from the project root:

    streamlit run dashboard/app.py

On Streamlit Community Cloud set the main file path to ``dashboard/app.py``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
APP_DIR = Path(__file__).resolve().parent
for p in (ROOT, APP_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

st.set_page_config(page_title="Spotify Music Analytics", page_icon=":material/graphic_eq:",
                   layout="wide", initial_sidebar_state="expanded")

import common  # noqa: E402  (needs sys.path set above)

PAGES = APP_DIR / "app_pages"

pages = [
    st.Page(PAGES / "overview.py", title="Overview", icon=":material/home:", default=True,
            help="Headline KPIs, release trend, top artists, genre mix and key insights."),
    st.Page(PAGES / "artists.py", title="Artist analytics", icon=":material/person:",
            help="Most represented and most popular artists, plus a profile for any artist."),
    st.Page(PAGES / "genres.py", title="Genre analytics", icon=":material/category:",
            help="Genre and sub-genre sizes, popularity by genre and genre audio profiles."),
    st.Page(PAGES / "trends.py", title="Music trends", icon=":material/trending_up:",
            help="Releases by year and decade and how audio features change over time."),
    st.Page(PAGES / "characteristics.py", title="Song characteristics",
            icon=":material/music_note:",
            help="Distributions of energy, danceability, tempo and other audio features."),
    st.Page(PAGES / "popularity.py", title="Popularity analysis", icon=":material/star:",
            help="Popularity distribution and how it relates to audio features."),
    st.Page(PAGES / "machine_learning.py", title="Machine learning", icon=":material/psychology:",
            help="Popularity classifier: metrics, confusion matrix, feature importance, "
                 "and a what-if predictor."),
    st.Page(PAGES / "about.py", title="About", icon=":material/info:",
            help="Dataset source and licence, methodology, cleaning report and limitations."),
]

page = st.navigation(pages, position="sidebar")

with st.sidebar:
    st.markdown("### :green[:material/graphic_eq:] Music analytics")
    st.caption("Discover · Analyze · Explore")

try:
    tracks, memberships = common.load_data()
except Exception as exc:  # noqa: BLE001 - show a readable error instead of a traceback
    st.error(
        "The dataset could not be loaded. If this is the first run, the app downloads it "
        "from the TidyTuesday GitHub repository; check the internet connection and reload.",
        title="Data unavailable", icon=":material/error:",
    )
    st.exception(exc)
    st.stop()

common.init_filter_state(tracks, memberships)
if page.title not in ("Machine learning", "About"):
    common.render_sidebar_filters(tracks, memberships)

with st.sidebar:
    st.divider()
    st.caption("Built by **Vidushi Sewnika** · Data Science Student")
    st.caption("Data: TidyTuesday / spotifyr (Spotify Web API). "
               "Not affiliated with or endorsed by Spotify.")

page.run()
