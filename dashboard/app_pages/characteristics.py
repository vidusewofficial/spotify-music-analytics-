import streamlit as st

import common
from src import analysis, config
from src import visualizations as viz

tracks, members = common.filtered_data()
common.page_header("Song characteristics",
                   "Distributions of Spotify audio features and how they relate", len(tracks))
common.require_rows(tracks)

means = tracks[["danceability", "energy", "valence", "tempo", "duration_min"]].astype(float)
with st.container(horizontal=True):
    st.metric("Mean danceability", f"{means['danceability'].mean():.2f}", border=True)
    st.metric("Mean energy", f"{means['energy'].mean():.2f}", border=True)
    st.metric("Mean valence", f"{means['valence'].mean():.2f}", border=True,
              help="Musical positiveness (0 = sad/angry, 1 = happy/cheerful).")
    st.metric("Median tempo", f"{means['tempo'].median():.0f} BPM", border=True)
    st.metric("Median duration", f"{means['duration_min'].median():.2f} min", border=True)

cols = st.columns(3)
for col, feat, desc in zip(
    cols, ["energy", "danceability", "tempo"],
    ["Distribution of track energy", "Distribution of track danceability",
     "Distribution of track tempo in BPM"],
):
    with col.container(border=True):
        st.subheader(f"{viz.pretty(feat)} distribution", anchor=False)
        common.chart(viz.feature_histogram(tracks, feat, height=300), desc, f"ch_{feat}")

with st.container(border=True):
    st.subheader("Explore any feature", anchor=False)
    c1, c2 = st.columns([1, 2.5])
    feature = c1.selectbox("Feature", config.AUDIO_FEATURES, index=4, format_func=viz.pretty,
                           key="ch_feature")
    bins = c1.slider("Bins", 10, 80, 40, key="ch_bins")
    by_genre = c1.toggle("Split by genre", key="ch_split")
    with c2:
        if by_genre:
            import plotly.express as px

            pairs = members[["track_id", "playlist_genre"]].drop_duplicates().merge(
                tracks[["track_id", feature]], on="track_id")
            pairs["Genre"] = pairs["playlist_genre"].map(config.GENRE_LABELS)
            fig = px.histogram(pairs, x=feature, color="Genre", nbins=bins,
                               color_discrete_map=viz.GENRE_COLORS_LABELLED,
                               barmode="overlay", opacity=0.6,
                               labels={feature: viz.pretty(feature)})
            common.chart(viz.style(fig, height=380), f"{viz.pretty(feature)} by genre",
                         "ch_explore_genre")
        else:
            common.chart(viz.feature_histogram(tracks, feature, bins=bins, height=380),
                         f"Distribution of {viz.pretty(feature)}", "ch_explore")

a, b = st.columns([1.2, 1])
with a.container(border=True):
    st.subheader("Correlation heatmap", anchor=False)
    method = st.segmented_control("Method", ["pearson", "spearman"], default="pearson",
                                  required=True, format_func=str.capitalize, key="ch_corr")
    common.chart(viz.correlation_heatmap(analysis.correlation_matrix(tracks, method=method)),
                 "Correlation matrix of audio features and popularity", "ch_heat")
with b.container(border=True):
    st.subheader("Summary statistics", anchor=False)
    st.dataframe(analysis.feature_summary(tracks).rename(index=viz.pretty), height=420,
                 alt="Count, mean, standard deviation and quartiles of each audio feature")
    st.subheader("Major vs minor key", anchor=False)
    st.dataframe(analysis.popularity_by_category(tracks, "mode_label"), hide_index=True,
                 alt="Track count and popularity for major and minor keys",
                 column_config={"mode_label": "Mode", "n_tracks": "Tracks",
                                "avg_popularity": "Mean popularity",
                                "median_popularity": "Median popularity"})
