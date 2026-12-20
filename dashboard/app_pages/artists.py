import streamlit as st

import common
from src import analysis, config
from src import visualizations as viz

tracks, members = common.filtered_data()
common.page_header("Artist analytics",
                   "Which artists are most represented and which are most popular", len(tracks))
common.require_rows(tracks)

with st.container(horizontal=True, vertical_alignment="bottom"):
    rank_by = st.segmented_control("Rank artists by", ["Number of tracks", "Mean popularity"],
                                   default="Number of tracks", required=True, key="art_rank")
    top_n = st.slider("Artists shown", 5, 30, 15, key="art_n", width=260)
    min_tracks = st.slider("Minimum tracks (popularity ranking)", 1, 20, 5, key="art_min",
                           width=300, disabled=rank_by != "Mean popularity",
                           help="Excludes artists with very few tracks, whose mean is unreliable.")

if rank_by == "Number of tracks":
    ranked = analysis.top_artists_by_count(tracks, top_n)
    value, alt = "n_tracks", "Artists ranked by number of tracks"
else:
    ranked = analysis.top_artists_by_popularity(tracks, top_n, min_tracks)
    value, alt = "avg_popularity", "Artists ranked by mean track popularity"

chart_col, table_col = st.columns([1.5, 1])
with chart_col.container(border=True):
    st.subheader(f"Top {top_n} artists by {rank_by.lower()}", anchor=False)
    if ranked.empty:
        st.info("No artist meets the minimum track count under the current filters.")
    else:
        common.chart(viz.top_artists_bar(ranked, value=value, height=max(360, 26 * len(ranked))),
                     alt, "art_bar")
with table_col.container(border=True):
    st.subheader("Ranking table", anchor=False)
    st.dataframe(
        ranked, hide_index=True, alt=alt,
        column_config={
            "track_artist": "Artist",
            "n_tracks": st.column_config.NumberColumn("Tracks"),
            "avg_popularity": st.column_config.ProgressColumn(
                "Mean popularity", min_value=0, max_value=100, format="%.1f"),
            "max_popularity": st.column_config.NumberColumn("Max popularity"),
        },
    )

st.subheader("Artist profile", anchor=False)
counts = tracks["track_artist"].value_counts()
options = counts.index.tolist()
artist = st.selectbox("Artist", options, key="art_pick",
                      help="Sorted by number of tracks in the current selection.")
profile = analysis.artist_profile(tracks, artist)
overall = tracks[config.UNIT_FEATURES].astype(float).mean()

with st.container(horizontal=True):
    st.metric("Tracks", profile["n_tracks"], border=True)
    st.metric("Albums", profile["n_albums"], border=True)
    st.metric("Mean popularity", f"{profile['avg_popularity']:.1f}", border=True,
              delta=f"{profile['avg_popularity'] - tracks['track_popularity'].mean():+.1f} vs all",
              delta_color="normal")
    st.metric("Best track popularity", profile["max_popularity"], border=True)
    st.metric("Main genre", config.GENRE_LABELS.get(profile["main_genre"], profile["main_genre"]),
              border=True)
    st.metric("Active years", f"{profile['first_year']}-{profile['last_year']}", border=True)

radar_col, list_col = st.columns([1, 1.3])
with radar_col.container(border=True):
    st.subheader("Audio fingerprint", anchor=False)
    common.chart(viz.artist_radar(profile, overall),
                 f"Mean audio features of {artist} compared with all selected tracks", "art_radar")
with list_col.container(border=True):
    st.subheader("Tracks", anchor=False)
    art_tracks = tracks[tracks["track_artist"] == artist].sort_values(
        "track_popularity", ascending=False)
    st.dataframe(
        art_tracks[["track_name", "track_album_name", "release_year", "primary_genre",
                    "track_popularity", "danceability", "energy"]],
        hide_index=True, height=360, alt=f"Tracks by {artist}",
        column_config={
            "track_name": "Track", "track_album_name": "Album",
            "release_year": st.column_config.NumberColumn("Year", format="%d"),
            "primary_genre": "Genre",
            "track_popularity": st.column_config.ProgressColumn(
                "Popularity", min_value=0, max_value=100, format="%d"),
            "danceability": st.column_config.NumberColumn("Dance", format="%.2f"),
            "energy": st.column_config.NumberColumn("Energy", format="%.2f"),
        },
    )
