import streamlit as st

import common
from src import analysis, config, database
from src import visualizations as viz

tracks, members = common.filtered_data()
common.page_header("Spotify Music Analytics",
                   "Music trends, artist insights and popularity analysis", len(tracks))
common.require_rows(tracks)

summary = analysis.dataset_summary(tracks, members)
years = analysis.releases_by_year(tracks)

with st.container(horizontal=True):
    st.metric("Total songs", common.fmt_int(summary["n_tracks"]), border=True,
              help="Distinct Spotify track IDs.")
    st.metric("Artists", common.fmt_int(summary["n_artists"]), border=True,
              help="Distinct values of track_artist (collaborations count as one artist string).")
    st.metric("Albums", common.fmt_int(summary["n_albums"]), border=True,
              help="Distinct album IDs.")
    st.metric("Average popularity", f"{summary['avg_popularity']:.1f}", border=True,
              help="Mean Spotify popularity score (0-100) of the selected tracks.")
    st.metric("Genres · sub-genres", f"{summary['n_genres']} · {summary['n_subgenres']}",
              border=True, help="Playlist genres and sub-genres the tracks were collected from.")

left, mid, right = st.columns([1.35, 1, 1])
with left.container(border=True):
    st.subheader(":material/bar_chart: Music releases over time", anchor=False)
    common.chart(viz.releases_line(years, height=330),
                 "Number of tracks per album release year",
                 "ov_releases")
with mid.container(border=True):
    st.subheader(":material/trophy: Top 10 artists", anchor=False)
    common.chart(viz.top_artists_bar(analysis.top_artists_by_count(tracks, 10), height=330),
                 "Artists with the most tracks in the selection", "ov_artists")
with right.container(border=True):
    st.subheader(":material/donut_large: Genre distribution", anchor=False)
    common.chart(viz.genre_donut(analysis.genre_distribution(members, tracks), height=330),
                 "Share of tracks per playlist genre", "ov_genres")

left, mid, right = st.columns(3)
with left.container(border=True):
    st.subheader(":material/music_note: Song characteristics", anchor=False)
    common.chart(viz.feature_means_bar(tracks, ["danceability", "energy", "valence",
                                                "acousticness", "speechiness"], height=320),
                 "Mean value of five audio features for the selected tracks",
                 "ov_features")
with mid.container(border=True):
    st.subheader(":material/star: Popularity distribution", anchor=False)
    common.chart(viz.popularity_histogram(tracks, height=320),
                 "Number of tracks per popularity band", "ov_popularity")
with right.container(border=True):
    st.subheader(":material/grid_on: Correlation heatmap", anchor=False)
    cols = ["danceability", "energy", "valence", "acousticness", "loudness", "track_popularity"]
    common.chart(viz.correlation_heatmap(analysis.correlation_matrix(tracks, cols), height=320),
                 "Pairwise correlations between audio features and popularity", "ov_corr")

ins, ml = st.columns([1.4, 1])
with ins.container(border=True, height="stretch"):
    st.subheader(":material/lightbulb: Key insights", anchor=False)
    for text in analysis.generate_insights(tracks, members):
        st.markdown(f":green[:material/check_circle:] {text}")
with ml.container(border=True, height="stretch"):
    st.subheader(":material/psychology: Popularity prediction", anchor=False)
    try:
        metrics = common.load_metrics()
        rf = metrics["models"][metrics["final_model"]]
        with st.container(horizontal=True):
            st.metric("ROC-AUC", f"{rf['roc_auc']:.3f}")
            st.metric("F1 (popular)", f"{rf['f1']:.3f}")
            st.metric("Recall", f"{rf['recall']:.3f}")
        st.caption(f"Random forest predicting {metrics['target']}, evaluated on artists "
                   "unseen during training. Full dataset; sidebar filters do not apply.")
        st.page_link("app_pages/machine_learning.py", label="Open the machine learning page",
                     icon=":material/arrow_forward:")
    except Exception as exc:  # noqa: BLE001
        st.info(f"Model metrics unavailable: {exc}", icon=":material/info:")

with st.expander("Explore the SQLite database", icon=":material/database:"):
    st.caption("Pre-written analytical queries against `spotify_music.db` "
               "(full cleaned dataset; sidebar filters do not apply).")
    name = st.selectbox("Query", list(database.QUERIES),
                        format_func=lambda q: database.QUERIES[q][0].replace(":min_tracks", "5")
                        .replace(":from_year", "2000"), key="ov_sql_query")
    desc, sql, params = database.QUERIES[name]
    if name == "artist_tracks":
        all_tracks, _ = common.load_data()
        artists = sorted(all_tracks["track_artist"].unique())
        params = {"artist": st.selectbox("Artist", artists, index=artists.index("Ed Sheeran")
                                         if "Ed Sheeran" in artists else 0, key="ov_sql_artist")}
    st.code(" ".join(sql.split()), language="sql", wrap_lines=True)
    try:
        result = database.run_named_query(name, **params)
        st.dataframe(result, hide_index=True, alt=f"Result of query: {desc}")
    except Exception as exc:  # noqa: BLE001
        st.error(f"Query failed: {exc}", icon=":material/error:")

st.caption(f"Source: {config.DATASET_NAME}. Data collected January 2020; "
           "2020 is a partial year.")
