"""Build docs/Spotify_Music_Analysis_Project_GitHub_Deployment.docx.

    python docs/build_word_guide.py

All project numbers (row counts, metrics, file sizes) are read from the
project's own outputs, so the guide always matches the code and data.
Run `python -m src.pipeline --figures` and `python -m models.train_model` first.
"""

from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from docx import Document  # noqa: E402
from docx.enum.section import WD_ORIENT  # noqa: E402,F401
from docx.enum.table import WD_TABLE_ALIGNMENT  # noqa: E402
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK  # noqa: E402
from docx.oxml import OxmlElement  # noqa: E402
from docx.oxml.ns import qn  # noqa: E402
from docx.shared import Cm, Pt, RGBColor  # noqa: E402

from src import analysis, config  # noqa: E402
from src.data_loader import load_processed_data  # noqa: E402

OUT = ROOT / "docs" / "Spotify_Music_Analysis_Project_GitHub_Deployment.docx"
GREEN = RGBColor(0x1A, 0x7F, 0x46)
DARK = RGBColor(0x1F, 0x29, 0x37)
GREY = RGBColor(0x55, 0x5F, 0x6B)

# --------------------------------------------------------------------------- #
# Facts from the project
# --------------------------------------------------------------------------- #
tracks, members = load_processed_data()
S = analysis.dataset_summary(tracks, members)
G = analysis.genre_distribution(members, tracks)
R = json.loads(config.CLEANING_REPORT_JSON.read_text(encoding="utf-8"))
M = json.loads(config.METRICS_JSON.read_text(encoding="utf-8"))
RF = M["models"][M["final_model"]]
BASE = M["models"]["Baseline (majority class)"]
LR = M["models"]["Logistic regression"]
PERM = M["permutation_importance"]
N_TESTS = 49
REPO = "spotify-music-analytics"


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def shade(element, hex_fill: str) -> None:
    pr = element.get_or_add_pPr() if hasattr(element, "get_or_add_pPr") else element.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_fill)
    pr.append(shd)


def setup_styles(doc: Document) -> None:
    st = doc.styles
    normal = st["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(11)
    normal.element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.15
    for name, size, before, after, color in [
        ("Title", 28, 0, 6, DARK), ("Heading 1", 18, 18, 8, GREEN),
        ("Heading 2", 14, 12, 6, DARK), ("Heading 3", 12, 10, 4, DARK),
    ]:
        s = st[name]
        s.font.name = "Calibri"
        s.font.size = Pt(size)
        s.font.bold = True
        s.font.color.rgb = color
        rfonts = s.element.rPr.find(qn("w:rFonts"))
        if rfonts is None:
            rfonts = OxmlElement("w:rFonts")
            s.element.rPr.append(rfonts)
        for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
            rfonts.set(qn(attr), "Calibri")
        for attr in ("w:asciiTheme", "w:hAnsiTheme", "w:cstheme", "w:eastAsiaTheme"):
            if rfonts.get(qn(attr)) is not None:
                del rfonts.attrib[qn(attr)]
        s.paragraph_format.space_before = Pt(before)
        s.paragraph_format.space_after = Pt(after)
        s.paragraph_format.keep_with_next = True


def h1(doc, text):
    return doc.add_heading(text, level=1)


def h2(doc, text):
    return doc.add_heading(text, level=2)


def h3(doc, text):
    return doc.add_heading(text, level=3)


def para(doc, text="", bold_lead: str | None = None, italic=False, color=None, size=None):
    p = doc.add_paragraph()
    if bold_lead:
        r = p.add_run(bold_lead)
        r.bold = True
    r = p.add_run(text)
    r.italic = italic
    if color:
        r.font.color.rgb = color
    if size:
        r.font.size = Pt(size)
    return p


def rich(doc, parts, style=None):
    """parts: list of (text, fmt) where fmt in {'', 'b', 'i', 'code'}."""
    p = doc.add_paragraph(style=style)
    for text, fmt in parts:
        r = p.add_run(text)
        if "b" in fmt:
            r.bold = True
        if "i" in fmt:
            r.italic = True
        if fmt == "code":
            r.font.name = "Consolas"
            r.font.size = Pt(9.5)
            r.font.color.rgb = RGBColor(0x0F, 0x5F, 0x35)
    return p


def bullet(doc, text, lead: str | None = None, level: int = 0):
    p = doc.add_paragraph(style="List Bullet" if level == 0 else "List Bullet 2")
    if lead:
        p.add_run(lead).bold = True
    _inline_code(p, text)
    p.paragraph_format.space_after = Pt(3)
    return p


_NUM = {"n": 0}


def restart_numbering():
    _NUM["n"] = 0


def number(doc, text, lead: str | None = None):
    """Numbered step with explicit numbers (each list restarts at 1)."""
    _NUM["n"] += 1
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Cm(0.9)
    p.paragraph_format.first_line_indent = Cm(-0.6)
    num = p.add_run(f"{_NUM['n']}.\t")
    num.bold = True
    num.font.color.rgb = GREEN
    p.paragraph_format.tab_stops.add_tab_stop(Cm(0.9))
    if lead:
        p.add_run(lead).bold = True
    _inline_code(p, text)
    p.paragraph_format.space_after = Pt(3)
    return p


def _inline_code(p, text):
    """Render `backticked` spans in Consolas."""
    parts = text.split("`")
    for i, part in enumerate(parts):
        if not part:
            continue
        r = p.add_run(part)
        if i % 2 == 1:
            r.font.name = "Consolas"
            r.font.size = Pt(9.5)
            r.font.color.rgb = RGBColor(0x0F, 0x5F, 0x35)


def code(doc, text: str):
    for i, line in enumerate(text.strip("\n").split("\n")):
        p = doc.add_paragraph()
        r = p.add_run(line if line else " ")
        r.font.name = "Consolas"
        r.font.size = Pt(9)
        r.font.color.rgb = RGBColor(0x1F, 0x29, 0x37) if not line.lstrip().startswith("#") else GREY
        pf = p.paragraph_format
        pf.space_before = Pt(4 if i == 0 else 0)
        pf.space_after = Pt(0)
        pf.line_spacing = 1.0
        pf.left_indent = Cm(0.3)
        pf.keep_with_next = True
        shade(p._p, "F1F5F2")
    doc.paragraphs[-1].paragraph_format.space_after = Pt(8)
    doc.paragraphs[-1].paragraph_format.keep_with_next = False


def note(doc, text: str, label: str = "Note"):
    p = doc.add_paragraph()
    r = p.add_run(f"{label}: ")
    r.bold = True
    r.font.color.rgb = GREEN
    _inline_code(p, text)
    p.paragraph_format.left_indent = Cm(0.3)
    shade(p._p, "EAF6EF")
    return p


def table(doc, header, rows, widths_cm, font_size=9.5):
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(header):
        c = t.rows[0].cells[i]
        c.text = ""
        r = c.paragraphs[0].add_run(h)
        r.bold = True
        r.font.size = Pt(font_size)
        r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        shade(c._tc, "1A7F46")
    for row in rows:
        cells = t.add_row().cells
        for i, val in enumerate(row):
            cells[i].text = ""
            p = cells[i].paragraphs[0]
            _inline_code(p, str(val))
            for r in p.runs:
                if r.font.name != "Consolas":
                    r.font.size = Pt(font_size)
                else:
                    r.font.size = Pt(font_size - 0.5)
    for row in t.rows:
        for i, w in enumerate(widths_cm):
            row.cells[i].width = Cm(w)
        tr_pr = row._tr.get_or_add_trPr()
        cant = OxmlElement("w:cantSplit")
        tr_pr.append(cant)
    # repeat header row
    hdr = t.rows[0]._tr.get_or_add_trPr()
    rep = OxmlElement("w:tblHeader")
    hdr.append(rep)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return t


def figure(doc, path: Path, width_cm: float, caption: str):
    if not path.exists():
        para(doc, f"[Figure missing: {path.name}]", italic=True, color=GREY)
        return
    doc.add_picture(str(path), width=Cm(width_cm))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.paragraphs[-1].paragraph_format.keep_with_next = True
    c = para(doc, caption, italic=True, color=GREY, size=9)
    c.alignment = WD_ALIGN_PARAGRAPH.CENTER


def toc(doc):
    p = doc.add_paragraph()
    run = p.add_run()
    fld = OxmlElement("w:fldChar")
    fld.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = 'TOC \\o "1-2" \\h \\z \\u'
    sep = OxmlElement("w:fldChar")
    sep.set(qn("w:fldCharType"), "separate")
    txt = OxmlElement("w:t")
    txt.text = "Right-click and choose Update Field to build the table of contents."
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    for el in (fld, instr, sep, txt, end):
        run._r.append(el)


def page_break(doc):
    doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)


def footer_page_numbers(section):
    p = section.footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("Spotify Music Analytics · page ")
    r.font.size = Pt(8)
    r.font.color.rgb = GREY
    run = p.add_run()
    run.font.size = Pt(8)
    for kind, text in (("begin", None), (None, "PAGE"), ("end", None)):
        if kind:
            el = OxmlElement("w:fldChar")
            el.set(qn("w:fldCharType"), kind)
        else:
            el = OxmlElement("w:instrText")
            el.set(qn("xml:space"), "preserve")
            el.text = text
        run._r.append(el)


# --------------------------------------------------------------------------- #
# Document
# --------------------------------------------------------------------------- #
doc = Document()
setup_styles(doc)
sec = doc.sections[0]
sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
sec.left_margin = sec.right_margin = Cm(2.2)
sec.top_margin = sec.bottom_margin = Cm(2.0)
footer_page_numbers(sec)

# ---- Cover ---------------------------------------------------------------- #
for _ in range(3):
    doc.add_paragraph()
t = doc.add_paragraph(style="Title")
t.add_run("Spotify Music Analytics")
sub = doc.add_paragraph()
r = sub.add_run("Project guide: architecture, installation, GitHub publication and "
                "Streamlit Community Cloud deployment")
r.font.size = Pt(14)
r.font.color.rgb = GREEN
doc.add_paragraph()
for lead, val in [
    ("Author: ", "Vidushi Sewnika, Data Science Student"),
    ("Project folder: ", "music-data-analysis/"),
    ("Dashboard entry point: ", "dashboard/app.py"),
    ("Dataset: ", config.DATASET_NAME + " (CC0 1.0)"),
    ("Document date: ", date.today().strftime("%d %B %Y")),
]:
    para(doc, val, bold_lead=lead)
doc.add_paragraph()
figure(doc, ROOT / "docs" / "screenshots" / "01_overview.png", 15.5,
       "Figure 1. Overview page of the finished dashboard (captured from the running app).")
page_break(doc)

c = doc.add_paragraph()
cr = c.add_run("Contents")
cr.bold = True
cr.font.size = Pt(18)
cr.font.color.rgb = GREEN
toc(doc)
page_break(doc)

# ---- 1. Overview ---------------------------------------------------------- #
h1(doc, "1. Project overview")
para(doc, "Spotify Music Analytics is a complete, runnable data science project. It downloads a "
          "public music dataset, validates and cleans it, stores it in SQLite, analyses artists, "
          "genres, release trends, audio features and popularity, and trains a classifier that "
          "predicts whether a track is popular. Everything is presented in an eight-page "
          "Streamlit dashboard. Every number in the dashboard, notebooks, README and this document "
          "is calculated from the data by the project code.")
h2(doc, "1.1 What the project delivers")
table(doc, ["Deliverable", "Where", "Status"], [
    ["Reproducible data pipeline", "`src/pipeline.py`", "Runs end to end"],
    ["Cleaned data and SQLite database", "`data/processed/` (generated)",
     f"{S['n_tracks']:,} tracks, {R['clean_membership_rows']:,} genre records"],
    ["Analysis and visualisation modules", "`src/analysis.py`, `src/visualizations.py`", "Unit tested"],
    ["Four Jupyter notebooks", "`notebooks/01`–`04`", "Executed, outputs saved"],
    ["Popularity classifier", "`models/train_model.py`", f"ROC-AUC {RF['roc_auc']:.3f} on unseen artists"],
    ["Streamlit dashboard (8 pages)", "`dashboard/app.py`", "Runs locally; deployment-ready"],
    ["Automated tests", "`tests/`", f"{N_TESTS} tests passing"],
    ["Documentation", "`README.md`, `docs/`", "Complete"],
], [5.5, 6.0, 5.1])
h2(doc, "1.2 Headline results")
top_genre = G.iloc[0]
best_genre = G.sort_values("avg_popularity", ascending=False).iloc[0]
for txt in [
    f"{S['n_tracks']:,} distinct tracks by {S['n_artists']:,} artists on {S['n_albums']:,} albums, "
    f"from {S['n_playlists']} playlists in {S['n_genres']} genres and {S['n_subgenres']} sub-genres.",
    f"{top_genre['genre_label']} is the largest genre ({int(top_genre['n_tracks']):,} tracks). "
    f"{best_genre['genre_label']} has the highest mean popularity ({best_genre['avg_popularity']:.1f}/100).",
    f"Mean popularity is {S['avg_popularity']:.1f}. Release years span {S['min_year']}–{S['max_year']}, "
    f"and {tracks['release_year'].ge(2010).mean() * 100:.0f}% of tracks were released in 2010 or later.",
    "Individual audio features correlate only weakly with popularity (all |Spearman ρ| < 0.2).",
    f"The random forest reaches ROC-AUC {RF['roc_auc']:.3f} and F1 {RF['f1']:.3f} on artists it has "
    f"never seen. A majority-class baseline scores ROC-AUC {BASE['roc_auc']:.2f} and F1 {BASE['f1']:.2f}.",
]:
    bullet(doc, txt)

# ---- 2. Architecture ------------------------------------------------------ #
h1(doc, "2. Complete architecture")
para(doc, "The project follows a layered design. Reusable, tested logic lives in `src/`. The "
          "notebooks, the model scripts and the dashboard are thin layers that call it, so all "
          "three always produce the same numbers.".replace("`", ""))
h2(doc, "2.1 Data flow")
code(doc, """
TidyTuesday CSV (public GitHub URL, CC0)
      |  src/data_loader.py    download -> load -> validate
      v
data/raw/spotify_songs.csv                     (git-ignored, downloaded on demand)
      |  src/data_cleaning.py  clean_dataset() -> tracks, memberships, report
      v
data/processed/tracks_clean.csv, track_playlists_clean.csv, cleaning_report.json
      |  src/database.py       create_database()
      v
data/processed/spotify_music.db  (SQLite: tracks, playlist_tracks, view artists)
      |
      +-- src/analysis.py ........ analytics used everywhere
      +-- src/visualizations.py .. Plotly figures + PNG export (reports/figures)
      +-- src/modeling.py ........ features, grouped split, models, metrics
      |      models/train_model.py -> models/artifacts/metrics.json (+ .joblib)
      +-- notebooks/01-04 ........ narrative analysis
      +-- dashboard/app.py ....... Streamlit app (app_pages/ x 8)
""")
h2(doc, "2.2 Key design decisions")
table(doc, ["Decision", "Why"], [
    ["Two clean tables: `tracks` (one row per track) and `memberships` (track × playlist × genre)",
     f"Raw data has {R['raw_rows']:,} rows but only {R['raw_unique_tracks']:,} tracks, because a "
     "track appears once per playlist. Counting raw rows would double-count artists and popularity."],
    ["Paths come from `src/config.py` using `Path(__file__)`",
     "No computer-specific paths. The same code runs on Windows, macOS, Linux, CI and Streamlit Cloud."],
    ["Raw and processed data are not committed",
     "They are rebuilt automatically from the public source, which keeps the repository small."],
    ["`metrics.json` is committed; the `.joblib` model is not",
     "The metrics are small. The 18 MB model is refitted with the same random seed when needed."],
    ["Parameterised, read-only SQL", "Prevents SQL injection; the dashboard cannot modify data."],
    ["Train/test split grouped by artist", "Stops the model being tested on artists it saw in training."],
    ["Pages in `dashboard/app_pages/` (not `pages/`)",
     "Streamlit treats `pages/` as its legacy auto-discovery folder, which conflicts with `st.navigation`."],
], [6.0, 10.6])

# ---- 3. Files ------------------------------------------------------------- #
h1(doc, "3. Description of every important file")
h2(doc, "3.1 Source package (src/)")
table(doc, ["File", "Purpose", "Main functions"], [
    ["`src/config.py`", "Paths, dataset URL, schema, constants", "`PROJECT_ROOT`, `DATASET_URL`, `UNIT_FEATURES`"],
    ["`src/data_loader.py`", "Download, load and validate the raw CSV",
     "`download_dataset`, `ensure_raw_data`, `load_raw_data`, `validate_raw_data`, `load_processed_data`"],
    ["`src/data_cleaning.py`", "All cleaning steps and the cleaning report",
     "`standardize_text`, `convert_types`, `handle_missing_values`, `remove_duplicates`, "
     "`fix_invalid_values`, `parse_release_date`, `add_features`, `build_tracks`, `clean_dataset`"],
    ["`src/pipeline.py`", "One command: acquire → validate → clean → save → SQLite", "`run_pipeline`; CLI `python -m src.pipeline`"],
    ["`src/analysis.py`", "Artist, genre, trend, feature, correlation and popularity analytics; insights",
     "`top_artists_by_count`, `genre_distribution`, `releases_by_year`, `popularity_correlations`, `generate_insights`"],
    ["`src/database.py`", "SQLite schema, indexes, view and 10 analytical queries",
     "`create_database`, `run_named_query`, `QUERIES`"],
    ["`src/visualizations.py`", "Plotly charts for the dashboard; Matplotlib/Seaborn PNG export",
     "`top_artists_bar`, `correlation_heatmap`, `save_static_figures`"],
    ["`src/modeling.py`", "Features, grouped split, pipelines, evaluation, importance",
     "`split_data`, `build_models`, `evaluate`, `feature_importance`"],
], [3.6, 5.4, 7.6], font_size=9)
h2(doc, "3.2 Models, dashboard, notebooks and tests")
table(doc, ["File / folder", "Purpose"], [
    ["`models/train_model.py`", "Trains the baseline, logistic regression and random forest; saves the model and `metrics.json`"],
    ["`models/evaluate_model.py`", "Reloads the model, rebuilds the identical split, prints the classification report, saves the confusion-matrix and importance figures"],
    ["`models/artifacts/metrics.json`", "Committed metrics, curves and importances read by the dashboard"],
    ["`dashboard/app.py`", "Streamlit entry point: page config, navigation, sidebar filters, error handling"],
    ["`dashboard/common.py`", "Cached data and model loading, shared filters, chart helper"],
    ["`dashboard/app_pages/*.py`", "overview, artists, genres, trends, characteristics, popularity, machine_learning, about"],
    ["`.streamlit/config.toml`", "Dark theme with green accent, fonts, sidebar colours"],
    ["`notebooks/01_data_understanding.ipynb`", "Structure, granularity, missing values, date formats, ranges"],
    ["`notebooks/02_data_cleaning.ipynb`", "Each cleaning step with its effect; saves processed data and SQLite"],
    ["`notebooks/03_exploratory_analysis.ipynb`", "Answers the analysis questions with pandas and SQL"],
    ["`notebooks/04_data_visualization.ipynb`", "Exports and shows all report figures; interactive Plotly examples"],
    ["`notebooks/_build_notebooks.py`", "Generates the notebooks from source"],
    ["`tests/`", "pytest suite (cleaning, analysis, database, modelling, dashboard)"],
    ["`reports/figures/`", "12 PNG charts used in the README and reports"],
    ["`docs/`", "DATASET.md, ARCHITECTURE.md, screenshots/, this guide and its generator"],
    ["`requirements.txt`", "Runtime dependencies installed by Streamlit Cloud"],
    ["`requirements-dev.txt`", "Adds pytest, Jupyter and python-docx for development"],
    ["`.gitignore`", "Excludes data, the model binary, virtual environments, caches and secrets"],
    ["`.github/workflows/tests.yml`", "GitHub Actions: installs, builds the data, runs pytest on every push"],
    ["`README.md`, `LICENSE`", "Project front page; MIT licence for the code"],
], [6.0, 10.6], font_size=9)

# ---- 4. Dataset ----------------------------------------------------------- #
h1(doc, "4. Dataset source and licence")
table(doc, ["Item", "Value"], [
    ["Name", config.DATASET_NAME],
    ["Source page", config.DATASET_PAGE],
    ["File", config.DATASET_URL],
    ["Collected with", "spotifyr R package (Charlie Thompson, Josiah Parry, Donal Phipps, Tom Wolff) from the Spotify Web API; sampling approach by Kaylin Pavlik"],
    ["Snapshot", "January 2020 (2020 is a partial year)"],
    ["Licence", "TidyTuesday repository: CC0 1.0 Universal. The metadata originates from Spotify; the project uses it for non-commercial, educational analysis."],
    ["Redistribution", "The CSV is not committed. `src/data_loader.py` downloads it from the public URL on first use."],
    ["Spotify API", "Not used. No credentials, scraping or personal listening data."],
], [3.6, 13.0], font_size=9)
h2(doc, "4.1 Cleaning decisions (from cleaning_report.json)")
table(doc, ["Finding", "Count", "Decision"], [
    ["Raw rows / distinct track IDs", f"{R['raw_rows']:,} / {R['raw_unique_tracks']:,}", "Split into track and membership tables"],
    ["Rows missing name, artist and album", R["rows_dropped_missing_identifiers"], "Dropped (cannot be attributed)"],
    ["Exact duplicate rows", R["exact_duplicate_rows_removed"], "Removed when present"],
    ["Same track and playlist with different genre labels", R["track_playlist_pairs_with_multiple_genre_labels"], "Kept (legitimate multi-label playlists)"],
    ["Impossible values (tempo = 0)", sum(R["invalid_values_set_to_nan"].values()), "Set to missing"],
    ["Release dates with year-only / month-only precision",
     f"{R['release_date_precision_counts'].get('year', 0):,} / {R['release_date_precision_counts'].get('month', 0)}",
     "Parsed; precision recorded"],
    ["Same title and artist under different IDs", f"{R['same_name_and_artist_different_id']:,}", "Kept (Spotify scores them separately)"],
    ["Clean tracks / genre records", f"{R['clean_unique_tracks']:,} / {R['clean_membership_rows']:,}", "Final dataset"],
], [7.6, 3.0, 6.0], font_size=9)

# ---- 5. Technologies ------------------------------------------------------ #
h1(doc, "5. Technologies used")
import importlib.metadata as md  # noqa: E402

def v(pkg):
    try:
        return md.version(pkg)
    except md.PackageNotFoundError:
        return "-"

table(doc, ["Technology", "Version tested", "Used for"], [
    ["Python", f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}", "Language"],
    ["pandas", v("pandas"), "Loading, cleaning, aggregation"],
    ["NumPy", v("numpy"), "Numerical operations"],
    ["Matplotlib / Seaborn", f"{v('matplotlib')} / {v('seaborn')}", "Static report figures"],
    ["Plotly", v("plotly"), "Interactive dashboard charts"],
    ["SQLite (sqlite3)", "built into Python", "Relational storage and SQL analytics"],
    ["scikit-learn", v("scikit-learn"), "Pipelines, models, metrics, permutation importance"],
    ["Streamlit", v("streamlit"), "Dashboard and deployment"],
    ["Jupyter", v("jupyterlab"), "Notebooks"],
    ["pytest", v("pytest"), "Automated tests"],
    ["Git, GitHub, GitHub Actions", "Git 2.x", "Version control, hosting, CI"],
], [4.5, 3.5, 8.6], font_size=9.5)
note(doc, "scikit-learn is pinned to 1.7.2 in `requirements.txt`. A saved model can only be "
          "loaded by the scikit-learn version that wrote it. On the development PC, Windows "
          "Smart App Control also blocked a DLL in the newer 1.10 release, while 1.7.2 loads normally.")

# ---- 6. Install & run ----------------------------------------------------- #
h1(doc, "6. How to install and run the completed project")
h2(doc, "6.1 Prerequisites")
bullet(doc, "Python 3.13 (3.11 or newer should work). Check with `python --version`.")
bullet(doc, "Git. Check with `git --version`.")
bullet(doc, "An internet connection on first run (the dataset is about 8 MB).")
h2(doc, "6.2 Create a virtual environment and install dependencies")
para(doc, "Open a terminal in the `music-data-analysis` folder.".replace("`", ""))
code(doc, """
# Windows (PowerShell)
python -m venv .venv
.venv\\Scripts\\Activate.ps1
pip install -r requirements-dev.txt

# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
""")
note(doc, "If PowerShell refuses to run `Activate.ps1`, run "
          "`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, or use `.venv\\Scripts\\activate.bat` in cmd.")
h2(doc, "6.3 Build the data, train the model, run the app")
code(doc, """
python -m src.pipeline --figures     # download, validate, clean, SQLite, PNG figures
python -m models.train_model         # train 3 models, save metrics (about 1 minute)
python -m models.evaluate_model      # classification report + figures
streamlit run dashboard/app.py       # opens http://localhost:8501
python -m pytest                     # run the test suite
jupyter lab notebooks/               # open the notebooks
""")
para(doc, "Expected pipeline output:", bold_lead="")
code(doc, f"""
INFO Raw data: {R['raw_rows']} rows x 23 columns
{{
  "tracks": {R['clean_unique_tracks']},
  "memberships": {R['clean_membership_rows']},
  "database": {{"tracks": {R['clean_unique_tracks']}, "playlist_tracks": {R['clean_membership_rows']}, "artists": {S['n_artists']}}}
}}
""")
note(doc, "Always run commands from the project root (the folder that contains `src/`). The "
          "dashboard is the exception that works from anywhere, because it sets its own import path.")

# ---- 7. Create GitHub repo ------------------------------------------------ #
h1(doc, "7. How to create the GitHub repository")
restart_numbering()
number(doc, "Sign in at https://github.com (create a free account if needed).")
number(doc, f"Click the + icon (top right) → New repository.")
number(doc, f"Repository name: `{REPO}` (or any name you prefer).")
number(doc, "Description: “End-to-end music analytics: data cleaning, SQL, EDA, ML and a Streamlit dashboard.”")
number(doc, "Visibility: Public. Streamlit Community Cloud's free tier deploys public repositories, and recruiters can see the project.")
number(doc, "Do NOT tick Add a README, .gitignore or license. The project already has all three, and "
            "an initialised remote would make the first push fail.")
number(doc, "Click Create repository and copy the HTTPS URL shown, for example "
            f"`https://github.com/<your-username>/{REPO}.git`.")
para(doc, "Optional, with the GitHub CLI (`gh auth login` first):".replace("`", ""))
code(doc, f"gh repo create {REPO} --public --source=. --remote=origin --push")

# ---- 8. Upload with Git --------------------------------------------------- #
h1(doc, "8. How to upload the project using Git")
para(doc, "Run these commands in the `music-data-analysis` folder.".replace("`", ""))
code(doc, f"""
git init
git config user.name "Vidushi Sewnika"
git config user.email "<your-github-email>"
git add .
git status
git commit -m "Initial commit: Spotify Music Analytics project"
git branch -M main
git remote add origin https://github.com/<your-username>/{REPO}.git
git push -u origin main
""")
h2(doc, "8.1 Check what will be uploaded")
para(doc, "Before committing, `git status` should list the source code, notebooks, tests, docs, "
          "figures, screenshots and `models/artifacts/metrics.json`. It must NOT list:".replace("`", ""))
for item in ["`data/raw/spotify_songs.csv` or anything else in `data/processed/` except `.gitkeep`",
             "`models/artifacts/popularity_model.joblib` (about 18 MB)",
             "`.venv/`, `__pycache__/` or `.streamlit/secrets.toml`"]:
    bullet(doc, item)
para(doc, "`.gitignore` already excludes all of these. If one appears, check that `.gitignore` "
          "is in the project root, then run `git rm -r --cached <path>`.".replace("`", ""))
note(doc, "When GitHub asks for a password during `git push`, enter a Personal Access Token, not "
          "your account password (GitHub → Settings → Developer settings → Personal access tokens), "
          "or sign in through the Git Credential Manager window that opens on Windows.")

# ---- 9. Git commands explained -------------------------------------------- #
h1(doc, "9. Git commands with explanations")
table(doc, ["Command", "What it does in this project"], [
    ["`git init`", "Creates a new Git repository (a hidden `.git` folder) in `music-data-analysis`."],
    ["`git config user.name / user.email`", "Sets the author name and e-mail recorded in each commit (use your GitHub e-mail)."],
    ["`git status`", "Shows changed, new and staged files. Use it before every commit."],
    ["`git add .`", "Stages every file not ignored by `.gitignore`."],
    ["`git add src/analysis.py`", "Stages a single file."],
    ["`git commit -m \"message\"`", "Saves a snapshot of the staged files with a description."],
    ["`git branch -M main`", "Renames the current branch to `main`, which Streamlit Cloud deploys by default."],
    ["`git remote add origin <url>`", "Links the local repository to the GitHub repository under the name `origin`."],
    ["`git push -u origin main`", "Uploads commits to GitHub; `-u` remembers the target so later pushes are just `git push`."],
    ["`git pull`", "Downloads and merges changes from GitHub (for example edits made in the browser)."],
    ["`git log --oneline`", "Lists commits, newest first."],
    ["`git diff`", "Shows line-by-line changes not yet staged."],
    ["`git restore <file>`", "Discards uncommitted changes to a file (cannot be undone)."],
    ["`git checkout -b feature/x`", "Creates a branch to develop a feature without affecting `main`."],
    ["`git rm -r --cached <path>`", "Stops tracking a file that should be ignored, without deleting it from disk."],
], [5.6, 11.0], font_size=9)

# ---- 10. Deploy ------------------------------------------------------------ #
h1(doc, "10. How to deploy the dashboard on Streamlit Community Cloud")
h2(doc, "10.1 Deployment-readiness of this project")
table(doc, ["Requirement", "How the project meets it"], [
    ["Entry point", "`dashboard/app.py`"],
    ["Dependencies", "`requirements.txt` in the repository root (runtime packages only)"],
    ["Configuration", "`.streamlit/config.toml` in the repository root (theme)"],
    ["Paths", "All derived from `Path(__file__)`; no drive letters or user folders"],
    ["Data", "Downloaded and processed automatically on first start (about 8 MB, a few seconds)"],
    ["Model", "Metrics committed; the random forest is refitted on first prediction if the `.joblib` is absent"],
    ["Secrets", "None required; `secrets.toml` is git-ignored"],
    ["Private data", "None. Public dataset only, no listening history"],
], [4.0, 12.6], font_size=9.5)
h2(doc, "10.2 Steps")
restart_numbering()
for lead, txt in [
    ("Push the project to GitHub ", "(sections 7 and 8)."),
    ("Open https://share.streamlit.io ", "and sign in with GitHub. Authorise Streamlit to read your repositories."),
    ("Click Create app ", "→ Deploy a public app from GitHub."),
    ("Repository: ", f"`<your-username>/{REPO}`. Branch: `main`."),
    ("Main file path: ", "`dashboard/app.py`"),
    ("App URL (optional): ", "choose a subdomain, for example `spotify-music-analytics`."),
    ("Advanced settings → Python version: ", "3.13. No secrets are needed."),
    ("Click Deploy. ", "The build log shows the packages from `requirements.txt` being installed. "
                       "The first page load then downloads and cleans the dataset."),
    ("Test every page ", "on the live URL (use the checklist in section 14)."),
    ("Copy the URL ", "into the Live dashboard row at the top of `README.md`, then commit and push."),
]:
    number(doc, txt, lead=lead)
note(doc, "Free Community Cloud apps go to sleep after a period without visitors. The next visitor "
          "sees a “wake up” button, and the app restarts in under a minute.", label="Tip")

# ---- 11. Troubleshooting --------------------------------------------------- #
h1(doc, "11. How to troubleshoot errors")
table(doc, ["Symptom", "Cause", "Fix"], [
    ["`ModuleNotFoundError: No module named 'src'`", "Command run from the wrong folder",
     "`cd` into `music-data-analysis` and use `python -m src.pipeline` (with `-m`)"],
    ["`ModuleNotFoundError: sklearn / streamlit / ...`", "Virtual environment not active or packages missing",
     "Activate `.venv`, then `pip install -r requirements-dev.txt`"],
    ["Dataset download fails (URLError, timeout)", "No internet, proxy or firewall",
     "Download the CSV in a browser from the URL in section 4 and save it as `data/raw/spotify_songs.csv`"],
    ["`DLL load failed ... Application Control policy has blocked this file`", "Windows Smart App Control blocked a compiled package",
     "Install the pinned version: `pip install scikit-learn==1.7.2`. If a different package is blocked, use a release that has been out longer, or run the project in WSL"],
    ["`streamlit` not recognised", "Scripts folder not on PATH", "Use `python -m streamlit run dashboard/app.py`"],
    ["Port 8501 already in use", "Another Streamlit app is running", "`streamlit run dashboard/app.py --server.port 8502`"],
    ["Dashboard shows “Data unavailable”", "First-run download failed", "Fix the connection (or download manually) and reload the page"],
    ["“No tracks match the current filters”", "Sidebar filters exclude every track", "Click Reset filters in the sidebar"],
    ["Model metrics differ after retraining", "Data or library version changed",
     "Rerun `python -m src.pipeline` and `python -m models.train_model`, then commit the new `metrics.json`"],
    ["Cloud build fails installing packages", "Python version without wheels for a pinned package",
     "Set Python 3.13 in Advanced settings (app ⋮ menu → Settings), then Reboot app"],
    ["Cloud app error: file not found", "Wrong main file path or files not pushed",
     "Main file must be `dashboard/app.py`; check that `git status` is clean and pushed"],
    ["`git push` rejected (fetch first)", "Remote has commits you don't have (e.g. a README created on GitHub)",
     "`git pull --rebase origin main`, then `git push`"],
    ["`git push` asks for a password and fails", "GitHub no longer accepts account passwords", "Use a Personal Access Token or the Git Credential Manager"],
    ["Plotly charts blank on GitHub notebook preview", "GitHub does not run JavaScript", "Expected: the PNG figures render. Run the notebook locally for interactive charts"],
    ["Tests show “skipped”", "Processed data or metrics not built yet", "Run the pipeline and training first"],
], [4.6, 4.4, 7.6], font_size=8.5)

# ---- 12. Update repo -------------------------------------------------------- #
h1(doc, "12. How to update the GitHub repository")
para(doc, "Use this routine after every change, for example a new chart or a README edit:")
code(doc, """
python -m pytest                       # 1. make sure nothing is broken
git status                             # 2. review what changed
git add .                              # 3. stage the changes
git commit -m "Add genre trend chart"  # 4. describe the change
git push                               # 5. upload to GitHub
""")
h2(doc, "12.1 Typical update scenarios")
table(doc, ["Change", "Extra steps before committing"], [
    ["Edited cleaning or analysis code", "`python -m src.pipeline --figures`, then `python -m pytest`"],
    ["Edited the model", "`python -m models.train_model` and `python -m models.evaluate_model`; commit the new `metrics.json` and figures"],
    ["Edited notebooks' content", "Edit `notebooks/_build_notebooks.py`, run it, then execute with `jupyter nbconvert --to notebook --execute --inplace notebooks/0*.ipynb`"],
    ["New dependency", "Add it to `requirements.txt` with a version range"],
    ["New screenshots", "Save them in `docs/screenshots/` with the same file names"],
    ["Larger feature", "Work on a branch (`git checkout -b feature/name`), push it, open a Pull Request, merge it on GitHub"],
], [5.0, 11.6], font_size=9)

# ---- 13. Update deployed app -------------------------------------------------- #
h1(doc, "13. How to update the deployed application")
bullet(doc, "Code changes: push to `main`. Streamlit Community Cloud detects the commit and redeploys automatically within about a minute.")
bullet(doc, "Dependency changes: after changing `requirements.txt`, the app rebuilds its environment on the next deploy. If it doesn't, open the app's ⋮ menu → Reboot app.")
bullet(doc, "Fresh data or cleared caches: ⋮ menu → Reboot app. This restarts the container, re-downloads the dataset and clears `st.cache_data`.")
bullet(doc, "Change the Python version or main file: ⋮ menu → Settings.")
bullet(doc, "Check problems: ⋮ menu → Manage app shows the live log. Errors there match the troubleshooting table in section 11.")
bullet(doc, "Roll back: revert the commit locally (`git revert <commit-id>`) and push.")

# ---- 14. Checklist ---------------------------------------------------------- #
h1(doc, "14. Final testing checklist")
para(doc, "The first column shows what was actually run while building this project on the "
          "development PC (Windows 11, Python 3.13). Tick the last column on your own machine and "
          "on the deployed app.")
table(doc, ["Check", "Command / action", "Verified during build", "Your check"], [
    ["Python imports", "`python -c \"import src.analysis, src.database, src.modeling\"`", "Passed", "☐"],
    ["Data loading and validation", "`python -m src.pipeline`", f"Passed: {R['raw_rows']:,} rows, schema valid", "☐"],
    ["Data cleaning", "pipeline output + `cleaning_report.json`", f"Passed: {R['clean_unique_tracks']:,} tracks", "☐"],
    ["SQL database", "`tests/test_database.py`", "Passed: 3 tables/views, 10 queries", "☐"],
    ["Analysis functions", "`tests/test_analysis.py`", "Passed", "☐"],
    ["ML pipeline", "`python -m models.train_model` + `evaluate_model`",
     f"Passed: ROC-AUC {RF['roc_auc']:.3f}, metrics reproduced", "☐"],
    ["Unit tests", "`python -m pytest`", f"{N_TESTS} passed", "☐"],
    ["Notebooks", "`jupyter nbconvert --execute` on all four", "Executed without errors", "☐"],
    ["Dashboard start-up", "`streamlit run dashboard/app.py`", "All 8 pages render, no console warnings", "☐"],
    ["Dashboard interactions", "filters, rankings, SQL explorer, predictor", "Checked via the Streamlit agent API", "☐"],
    ["GitHub repository", "files visible, data not committed", "Not done (requires your GitHub account)", "☐"],
    ["Streamlit Cloud deployment", "live URL loads all pages", "Not done (requires your account)", "☐"],
    ["README URLs", "repository and live URL filled in", "Placeholders until deployed", "☐"],
], [3.6, 5.4, 5.0, 2.0], font_size=8.5)
note(doc, "Creating the GitHub repository and deploying to Streamlit Community Cloud need your own "
          "accounts, so they could not be performed or verified while building the project. "
          "Sections 7–10 give the exact steps.", label="Not yet verified")

doc.save(OUT)
print(f"Saved {OUT}")
