import streamlit as st

import common
from src import analysis, config
from src import visualizations as viz

tracks, members = common.filtered_data()
common.page_header("Genre analytics",
                   "How the six playlist genres and 24 sub-genres compare", len(tracks))
common.require_rows(tracks)

genres = analysis.genre_distribution(members, tracks)
st.caption("A track that appears in playlists of several genres counts once in each genre, "
           "so genre totals add up to more than the number of distinct tracks.")

with st.container(horizontal=True):
    for _, row in genres.iterrows():
        st.metric(row["genre_label"], common.fmt_int(row["n_tracks"]), border=True,
                  help=f"{row['share']:.1f}% of track-genre pairs; "
                       f"mean popularity {row['avg_popularity']:.1f}")

a, b = st.columns(2)
with a.container(border=True):
    st.subheader("Share of tracks", anchor=False)
    common.chart(viz.genre_donut(genres), "Share of tracks in each genre",
                 "gen_donut")
with b.container(border=True):
    st.subheader("Mean popularity by genre", anchor=False)
    common.chart(viz.genre_bar(genres, value="avg_popularity"),
                 "Mean popularity per genre", "gen_pop")

with st.container(border=True):
    st.subheader("Popularity spread by genre", anchor=False)
    common.chart(viz.popularity_box_by_genre(tracks, members),
                 "Box plots of popularity per genre, ordered by median", "gen_box")

a, b = st.columns([1.2, 1])
sub = analysis.subgenre_distribution(members, tracks)
with a.container(border=True):
    st.subheader("Sub-genres", anchor=False)
    common.chart(viz.subgenre_treemap(sub), "Sub-genre sizes nested within genres", "gen_tree")
with b.container(border=True):
    st.subheader("Sub-genre table", anchor=False)
    st.dataframe(
        sub.assign(playlist_genre=sub["playlist_genre"].map(config.GENRE_LABELS)),
        hide_index=True, height=480, alt="Tracks and mean popularity per sub-genre",
        column_config={
            "playlist_genre": "Genre", "playlist_subgenre": "Sub-genre",
            "n_tracks": st.column_config.NumberColumn("Tracks"),
            "avg_popularity": st.column_config.ProgressColumn(
                "Mean popularity", min_value=0, max_value=100, format="%.1f"),
        },
    )

with st.container(border=True):
    st.subheader("Audio profile per genre", anchor=False)
    st.caption("Mean of each 0-1 audio feature. Darker cells are lower values.")
    common.chart(viz.genre_feature_heatmap(analysis.genre_feature_profile(members, tracks)),
                 "Mean of each audio feature per genre", "gen_heat")
