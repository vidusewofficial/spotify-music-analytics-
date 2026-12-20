import streamlit as st

import common
from src import analysis, config
from src import visualizations as viz

tracks, members = common.filtered_data()
common.page_header("Music trends", "How releases and sound change over time", len(tracks))
common.require_rows(tracks)

years = analysis.releases_by_year(tracks)
full = years[~years["partial_year"]]
decades = analysis.releases_by_decade(tracks)

with st.container(horizontal=True):
    if not full.empty:
        peak = full.loc[full["n_tracks"].idxmax()]
        st.metric("Peak release year", int(peak["release_year"]), border=True,
                  help=f"{int(peak['n_tracks']):,} tracks")
    st.metric("Released 2010 or later", f"{tracks['release_year'].ge(2010).mean() * 100:.1f}%",
              border=True)
    st.metric("Median release year", int(tracks["release_year"].median()), border=True)
    st.metric("Oldest release", int(tracks["release_year"].min()), border=True)

with st.container(border=True):
    st.subheader("Tracks by album release year", anchor=False)
    st.caption(f"Data was collected in January 2020, so {config.LAST_COMPLETE_YEAR + 1} is a "
               "partial year (shown as an open marker). The rise mostly reflects what the "
               "source playlists contain, which favours recent music.")
    common.chart(viz.releases_line(years, height=380),
                 "Number of tracks per album release year", "tr_years")

a, b = st.columns(2)
with a.container(border=True):
    st.subheader("Tracks and popularity by decade", anchor=False)
    st.dataframe(
        decades, hide_index=True, alt="Tracks and mean popularity per release decade",
        column_config={
            "release_decade": st.column_config.NumberColumn("Decade", format="%ds"),
            "n_tracks": st.column_config.ProgressColumn(
                "Tracks", min_value=0, max_value=int(decades["n_tracks"].max()), format="%d"),
            "avg_popularity": st.column_config.NumberColumn("Mean popularity", format="%.1f"),
        },
    )
with b.container(border=True):
    st.subheader("Genre mix by decade", anchor=False)
    common.chart(viz.genre_share_area(analysis.genre_share_by_decade(members, tracks)),
                 "Share of each genre among tracks released in each decade",
                 "tr_genre_decade")

with st.container(border=True):
    st.subheader("Audio features over time", anchor=False)
    min_n = st.slider("Minimum tracks per year", 10, 200, 30, key="tr_min",
                      help="Years with fewer tracks are hidden to avoid noisy averages.")
    feats = st.pills("Features", config.UNIT_FEATURES, selection_mode="multi",
                     default=["danceability", "energy", "acousticness", "valence"],
                     format_func=viz.pretty, key="tr_feats")
    if feats:
        trends = analysis.feature_trends_by_year(tracks, feats, min_tracks=min_n)
        if trends.empty:
            st.info("No year has enough tracks. Lower the minimum.")
        else:
            common.chart(viz.feature_trends_line(trends, feats),
                         "Yearly mean of selected audio features", "tr_feat_lines")
    else:
        st.info("Select at least one feature.")
