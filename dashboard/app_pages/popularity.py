import streamlit as st

import common
from src import analysis, config
from src import visualizations as viz

tracks, members = common.filtered_data()
common.page_header("Popularity analysis",
                   "What separates popular tracks from the rest", len(tracks))
common.require_rows(tracks)

pop = tracks["track_popularity"].astype(float)
tiers = analysis.popularity_tier_counts(tracks)
with st.container(horizontal=True):
    st.metric("Mean popularity", f"{pop.mean():.1f}", border=True)
    st.metric("Median popularity", f"{pop.median():.0f}", border=True)
    for _, row in tiers.iterrows():
        st.metric(row["popularity_tier"], f"{row['share']:.1f}%", border=True,
                  help=f"{int(row['n_tracks']):,} tracks")
    st.metric("Popularity = 0", f"{(pop == 0).mean() * 100:.1f}%", border=True,
              help="Tracks with zero popularity (often re-uploads or rarely played versions).")

a, b = st.columns(2)
with a.container(border=True):
    st.subheader("Popularity distribution", anchor=False)
    common.chart(viz.popularity_histogram(tracks),
                 "Number of tracks per popularity band", "pop_hist")
with b.container(border=True):
    st.subheader("Correlation with popularity", anchor=False)
    st.caption("Spearman rank correlation (hover for Pearson). Bars right of zero mean the "
               "feature tends to rise with popularity.")
    common.chart(viz.popularity_correlation_bar(analysis.popularity_correlations(tracks)),
                 "Spearman correlation of each audio feature with popularity",
                 "pop_corr")

a, b = st.columns(2)
with a.container(border=True):
    st.subheader("Popularity across a feature's range", anchor=False)
    feat = st.selectbox("Feature", config.AUDIO_FEATURES, format_func=viz.pretty, key="pop_feat")
    common.chart(viz.binned_feature_vs_popularity(tracks, feat),
                 f"Mean popularity across deciles of {viz.pretty(feat)}", "pop_binned")
with b.container(border=True):
    st.subheader("Audio features by popularity tier", anchor=False)
    feats = ["danceability", "energy", "valence", "acousticness", "instrumentalness",
             "speechiness", "liveness"]
    common.chart(viz.tier_feature_bar(analysis.features_by_popularity_tier(tracks, feats), feats,
                                      height=440),
                 "Mean audio features for low, medium and high popularity tiers", "pop_tier")

with st.container(border=True):
    st.subheader("Popularity comparisons", anchor=False)
    dim = st.segmented_control(
        "Compare by", ["Genre", "Release decade", "Mode", "Key"], default="Genre",
        required=True, key="pop_dim")
    if dim == "Genre":
        common.chart(viz.popularity_box_by_genre(tracks, members),
                     "Popularity distribution per genre", "pop_cmp_genre")
    else:
        col = {"Release decade": "release_decade", "Mode": "mode_label", "Key": "key"}[dim]
        table = analysis.popularity_by_category(tracks, col)
        if col == "key":
            names = ["C", "C♯/D♭", "D", "D♯/E♭", "E", "F", "F♯/G♭", "G", "G♯/A♭", "A", "A♯/B♭", "B"]
            table["key"] = table["key"].map(lambda k: names[int(k)] if 0 <= k < 12 else k)
        table[col] = table[col].astype(str)
        import plotly.graph_objects as go

        fig = go.Figure(go.Bar(
            x=table[col], y=table["avg_popularity"], marker=dict(color=viz.ACCENT, cornerradius=4),
            customdata=table["n_tracks"],
            hovertemplate="%{x}: mean %{y:.1f} (%{customdata:,} tracks)<extra></extra>",
        ))
        fig.update_yaxes(title="Mean popularity")
        fig.update_xaxes(title=dim, type="category")
        common.chart(viz.style(fig, height=360, legend=False),
                     f"Mean popularity by {dim.lower()}", "pop_cmp_bar")

with st.container(border=True):
    st.subheader("Most popular tracks", anchor=False)
    n = st.slider("Tracks shown", 5, 50, 15, key="pop_top_n")
    st.dataframe(
        analysis.top_tracks(tracks, n), hide_index=True, alt="Most popular tracks in the selection",
        column_config={
            "track_name": "Track", "track_artist": "Artist", "track_album_name": "Album",
            "release_year": st.column_config.NumberColumn("Year", format="%d"),
            "primary_genre": "Genre",
            "track_popularity": st.column_config.ProgressColumn(
                "Popularity", min_value=0, max_value=100, format="%d"),
        },
    )
