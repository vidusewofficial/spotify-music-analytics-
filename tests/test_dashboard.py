"""Smoke tests: every dashboard page renders without an exception.

Uses the real processed data, so it is skipped until the pipeline has run
(`python -m src.pipeline`) to keep the suite offline-friendly.
"""

from pathlib import Path

import pytest

from src import config

APP = Path(__file__).resolve().parents[1] / "dashboard" / "app.py"
PAGES = ["overview", "artists", "genres", "trends", "characteristics", "popularity",
         "machine_learning", "about"]

pytestmark = pytest.mark.skipif(
    not (config.TRACKS_CSV.exists() and config.METRICS_JSON.exists()),
    reason="processed data / model metrics not built",
)


@pytest.fixture
def app():
    from streamlit.testing.v1 import AppTest

    return AppTest.from_file(str(APP), default_timeout=120)


@pytest.mark.parametrize("page", PAGES)
def test_page_renders(app, page):
    app.run()
    if page != "overview":
        app.switch_page(f"app_pages/{page}.py").run()
    assert not app.exception, app.exception


def test_genre_filter_reduces_tracks(app):
    app.run()
    total = app.metric[0].value
    app.multiselect(key="f_genres").select("rock").run()
    assert not app.exception
    assert app.metric[0].value != total


def test_empty_filter_shows_warning(app):
    app.run()
    app.slider(key="f_popularity").set_range(100, 100)
    app.slider(key="f_years").set_range(1957, 1958).run()
    assert not app.exception
    assert app.warning
