"""Chart builders.

* Plotly figures (interactive) are used by the dashboard and notebook 04.
* Matplotlib/Seaborn figures (static PNG) are exported to ``reports/figures``
  for the README and written reports.

Colour rules: one green accent for single-series charts; a fixed colour per
genre (colour follows the entity, never its rank); a blue-grey-red diverging
scale for correlations.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless backend: works on servers and in CI

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.express as px  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import seaborn as sns  # noqa: E402

from src import analysis, config  # noqa: E402

# --------------------------------------------------------------------------- #
# Palette
# --------------------------------------------------------------------------- #
ACCENT = "#2BD574"          # project green (deliberately not Spotify's brand hex)
ACCENT_DARK = "#1A8F4C"
SURFACE = "#0B0F14"
PANEL = "#151B23"
TEXT = "#E6EDF3"
TEXT_MUTED = "#9BA7B4"
GRID = "#253040"

# Fixed genre -> colour mapping (validated dark-mode categorical slots 1-6).
GENRE_COLORS = {
    "edm": "#338CED",
    "latin": "#E76624",
    "pop": "#00A888",
    "r&b": "#D28E05",
    "rap": "#E24D8B",
    "rock": "#0AAC23",
}
GENRE_COLORS_LABELLED = {config.GENRE_LABELS[k]: v for k, v in GENRE_COLORS.items()}

TIER_COLORS = {
    config.POPULARITY_TIER_LABELS[0]: "#5B6573",
    config.POPULARITY_TIER_LABELS[1]: "#1F8F55",
    config.POPULARITY_TIER_LABELS[2]: ACCENT,
}

DIVERGING = [[0.0, "#1757AC"], [0.25, "#519CED"], [0.5, "#383838"],
             [0.75, "#EB6263"], [1.0, "#B0282A"]]
# Capped at a mid green so white cell labels keep readable contrast.
SEQUENTIAL_GREEN = [[0.0, "#0F2419"], [0.5, "#155E37"], [1.0, "#1E8C50"]]

FONT = "Inter, Segoe UI, Helvetica, Arial, sans-serif"


def pretty(name: str) -> str:
    """'track_popularity' -> 'Track popularity'."""
    return name.replace("_", " ").capitalize()


def style(fig: go.Figure, height: int = 380, title: str | None = None,
          legend: bool = True) -> go.Figure:
    """Apply the dashboard's dark styling to a Plotly figure."""
    fig.update_layout(
        template="plotly_dark",
        height=height,
        title=dict(text=title, x=0, font=dict(size=16, color=TEXT)) if title else None,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT, color=TEXT, size=13),
        margin=dict(l=10, r=10, t=50 if title else 30, b=10),
        hoverlabel=dict(bgcolor=PANEL, bordercolor=GRID, font=dict(color=TEXT)),
        showlegend=legend,
        legend=dict(bgcolor="rgba(0,0,0,0)", orientation="h", yanchor="bottom", y=1.0,
                    x=0, xanchor="left"),
        bargap=0.25,
    )
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID, color=TEXT_MUTED)
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID, color=TEXT_MUTED)
    return fig


# --------------------------------------------------------------------------- #
# Plotly - artists and genres
# --------------------------------------------------------------------------- #
def top_artists_bar(df: pd.DataFrame, value: str = "n_tracks", title: str | None = None,
                    height: int = 420) -> go.Figure:
    """Horizontal bar chart of a ranked artist table (largest at the top)."""
    data = df.sort_values(value)
    label = "Tracks" if value == "n_tracks" else "Mean popularity"
    fig = go.Figure(
        go.Bar(
            x=data[value], y=data["track_artist"], orientation="h",
            marker=dict(color=ACCENT, cornerradius=4),
            text=data[value].round(1), textposition="outside",
            textfont=dict(color=TEXT),
            customdata=np.stack([data["n_tracks"], data["avg_popularity"]], axis=-1),
            hovertemplate="<b>%{y}</b><br>Tracks: %{customdata[0]}"
                          "<br>Mean popularity: %{customdata[1]:.1f}<extra></extra>",
        )
    )
    fig.update_traces(cliponaxis=False)
    fig.update_xaxes(title=label, range=[0, float(data[value].max()) * 1.15])
    fig.update_yaxes(title=None)
    return style(fig, height=height, title=title, legend=False)


def genre_donut(genres: pd.DataFrame, title: str | None = None, height: int = 380) -> go.Figure:
    fig = go.Figure(
        go.Pie(
            labels=genres["genre_label"], values=genres["n_tracks"], hole=0.55,
            marker=dict(colors=[GENRE_COLORS.get(g, TEXT_MUTED) for g in genres["playlist_genre"]],
                        line=dict(color=SURFACE, width=2)),
            sort=False, textinfo="percent", textfont=dict(color="#FFFFFF"),
            hovertemplate="<b>%{label}</b><br>%{value:,} tracks (%{percent})<extra></extra>",
        )
    )
    return style(fig, height=height, title=title)


def genre_bar(genres: pd.DataFrame, value: str = "n_tracks", title: str | None = None,
              height: int = 360) -> go.Figure:
    data = genres.sort_values(value, ascending=False)
    fig = go.Figure(
        go.Bar(
            x=data["genre_label"], y=data[value],
            marker=dict(color=[GENRE_COLORS.get(g, TEXT_MUTED) for g in data["playlist_genre"]],
                        cornerradius=4),
            text=data[value].round(1), textposition="outside", textfont=dict(color=TEXT),
            hovertemplate="<b>%{x}</b><br>" + pretty(value) + ": %{y:,.1f}<extra></extra>",
        )
    )
    fig.update_traces(cliponaxis=False)
    fig.update_yaxes(title={"n_tracks": "Tracks", "avg_popularity": "Mean popularity"}.get(
                         value, pretty(value)),
                     range=[0, float(data[value].max()) * 1.15])
    return style(fig, height=height, title=title, legend=False)


def subgenre_treemap(sub: pd.DataFrame, height: int = 480) -> go.Figure:
    data = sub.assign(genre=sub["playlist_genre"].map(config.GENRE_LABELS))
    fig = px.treemap(
        data, path=["genre", "playlist_subgenre"], values="n_tracks",
        color="genre", color_discrete_map=GENRE_COLORS_LABELLED,
        custom_data=["avg_popularity"],
    )
    fig.update_traces(
        hovertemplate="<b>%{label}</b><br>%{value:,} tracks<br>"
                      "Mean popularity: %{customdata[0]:.1f}<extra></extra>",
        marker=dict(line=dict(color=SURFACE, width=2)),
        textfont=dict(color="#FFFFFF"),
    )
    return style(fig, height=height, legend=False)


def genre_feature_heatmap(profile: pd.DataFrame, height: int = 360) -> go.Figure:
    labels = [config.GENRE_LABELS.get(g, g) for g in profile.index]
    fig = go.Figure(
        go.Heatmap(
            z=profile.values, x=[pretty(c) for c in profile.columns], y=labels,
            colorscale=SEQUENTIAL_GREEN, zmin=0, zmax=1,
            text=profile.values.round(2), texttemplate="%{text}",
            textfont=dict(color="#FFFFFF"),
            hovertemplate="%{y} · %{x}: %{z:.3f}<extra></extra>",
            colorbar=dict(title="Mean"),
        )
    )
    return style(fig, height=height, legend=False)


def popularity_box_by_genre(tracks: pd.DataFrame, memberships: pd.DataFrame,
                            height: int = 400) -> go.Figure:
    pairs = memberships[["track_id", "playlist_genre"]].drop_duplicates()
    data = pairs.merge(tracks[["track_id", "track_popularity"]], on="track_id")
    data["Genre"] = data["playlist_genre"].map(config.GENRE_LABELS)
    order = data.groupby("Genre")["track_popularity"].median().sort_values(ascending=False).index
    fig = px.box(
        data, x="Genre", y="track_popularity", color="Genre",
        color_discrete_map=GENRE_COLORS_LABELLED, category_orders={"Genre": list(order)},
        labels={"track_popularity": "Popularity"},
    )
    return style(fig, height=height, legend=False)


# --------------------------------------------------------------------------- #
# Plotly - time trends
# --------------------------------------------------------------------------- #
def releases_line(years: pd.DataFrame, title: str | None = None, height: int = 380) -> go.Figure:
    full = years[~years["partial_year"]]
    partial = years[years["partial_year"]]
    fig = go.Figure(
        go.Scatter(
            x=full["release_year"], y=full["n_tracks"], mode="lines",
            line=dict(color=ACCENT, width=2), fill="tozeroy",
            fillcolor="rgba(43,213,116,0.15)", name="Tracks released",
            hovertemplate="%{x}: %{y:,} tracks<extra></extra>",
        )
    )
    if not partial.empty:
        fig.add_trace(go.Scatter(
            x=partial["release_year"], y=partial["n_tracks"], mode="markers",
            marker=dict(color=TEXT_MUTED, size=9, symbol="circle-open", line=dict(width=2)),
            name="Partial year (data collected Jan 2020)",
            hovertemplate="%{x} (partial): %{y:,} tracks<extra></extra>",
        ))
    fig.update_xaxes(title="Album release year")
    fig.update_yaxes(title="Tracks")
    return style(fig, height=height, title=title)


def feature_trends_line(trends: pd.DataFrame, features: list[str], height: int = 400) -> go.Figure:
    palette = ["#338CED", "#E76624", "#00A888", "#D28E05", "#E24D8B", "#0AAC23", "#9887EF"]
    fig = go.Figure()
    for i, feat in enumerate(features):
        fig.add_trace(go.Scatter(
            x=trends["release_year"], y=trends[feat], mode="lines", name=pretty(feat),
            line=dict(width=2, color=palette[i % len(palette)]),
            hovertemplate=pretty(feat) + " %{x}: %{y:.3f}<extra></extra>",
        ))
    fig.update_xaxes(title="Album release year")
    fig.update_yaxes(title="Mean value")
    return style(fig, height=height)


def genre_share_area(shares: pd.DataFrame, height: int = 400) -> go.Figure:
    data = shares.assign(Genre=shares["playlist_genre"].map(config.GENRE_LABELS))
    fig = px.bar(
        data, x="release_decade", y="share", color="Genre",
        color_discrete_map=GENRE_COLORS_LABELLED,
        labels={"release_decade": "Release decade", "share": "Share of tracks (%)"},
        custom_data=["n"],
    )
    fig.update_traces(hovertemplate="%{x}s · %{fullData.name}: %{y:.1f}% "
                                    "(%{customdata[0]:,} tracks)<extra></extra>",
                      marker_line=dict(color=SURFACE, width=1))
    fig.update_layout(barmode="stack")
    return style(fig, height=height)


# --------------------------------------------------------------------------- #
# Plotly - distributions and relationships
# --------------------------------------------------------------------------- #
def feature_histogram(tracks: pd.DataFrame, feature: str, bins: int = 40,
                      color: str = ACCENT, height: int = 340) -> go.Figure:
    values = tracks[feature].astype(float).dropna()
    fig = go.Figure(
        go.Histogram(
            x=values, nbinsx=bins, marker=dict(color=color, line=dict(color=SURFACE, width=1)),
            hovertemplate=pretty(feature) + " %{x}: %{y:,} tracks<extra></extra>",
        )
    )
    if len(values):
        fig.add_vline(x=values.median(), line=dict(color=TEXT, dash="dot", width=1),
                      annotation_text=f"median {values.median():.2f}",
                      annotation_font_color=TEXT_MUTED)
    fig.update_xaxes(title=pretty(feature))
    fig.update_yaxes(title="Tracks")
    return style(fig, height=height, legend=False)


def popularity_histogram(tracks: pd.DataFrame, height: int = 360) -> go.Figure:
    dist = analysis.popularity_distribution(tracks)
    fig = go.Figure(
        go.Bar(
            x=dist["popularity_bin"], y=dist["n_tracks"],
            marker=dict(color="#7C5CFA", cornerradius=4),
            hovertemplate="Popularity %{x}: %{y:,} tracks<extra></extra>",
        )
    )
    fig.update_xaxes(title="Popularity score")
    fig.update_yaxes(title="Tracks")
    return style(fig, height=height, legend=False)


def feature_means_bar(tracks: pd.DataFrame, features: list[str] | None = None,
                      height: int = 340) -> go.Figure:
    features = features or config.UNIT_FEATURES
    means = tracks[features].astype(float).mean()
    fig = go.Figure(
        go.Bar(
            x=[pretty(f) for f in features], y=means.values,
            marker=dict(color=ACCENT, cornerradius=4),
            text=means.round(2).values, textposition="outside", textfont=dict(color=TEXT),
            hovertemplate="%{x}: %{y:.3f}<extra></extra>",
        )
    )
    fig.update_traces(cliponaxis=False)
    fig.update_yaxes(title="Mean (0-1 scale)", range=[0, 1])
    return style(fig, height=height, legend=False)


def correlation_heatmap(corr: pd.DataFrame, height: int = 560) -> go.Figure:
    labels = [pretty(c) for c in corr.columns]
    mask = np.triu(np.ones_like(corr, dtype=bool), k=0)  # hide diagonal + upper triangle
    # Lower triangle only: drop the (empty) first row and last column.
    z = corr.where(~mask).iloc[1:, :-1]
    fig = go.Figure(
        go.Heatmap(
            z=z.values, x=labels[:-1], y=labels[1:], zmin=-1, zmax=1, colorscale=DIVERGING,
            text=z.round(2).map(lambda v: "" if pd.isna(v) else f"{v:.2f}").values,
            texttemplate="%{text}", textfont=dict(size=11),
            hovertemplate="%{y} × %{x}: %{z:.2f}<extra></extra>",
            colorbar=dict(title="r"), hoverongaps=False,
        )
    )
    fig.update_yaxes(autorange="reversed")
    return style(fig, height=height, legend=False)


def popularity_correlation_bar(corr: pd.DataFrame, height: int = 380) -> go.Figure:
    data = corr.sort_values("spearman")
    colors = ["#EB6263" if v < 0 else "#519CED" for v in data["spearman"]]
    fig = go.Figure(
        go.Bar(
            x=data["spearman"], y=[pretty(f) for f in data["feature"]], orientation="h",
            marker=dict(color=colors, cornerradius=4),
            customdata=data["pearson"],
            hovertemplate="%{y}<br>Spearman: %{x:.3f}<br>Pearson: %{customdata:.3f}<extra></extra>",
        )
    )
    fig.update_xaxes(title="Spearman correlation with popularity", range=[-0.3, 0.3])
    return style(fig, height=height, legend=False)


def binned_feature_vs_popularity(tracks: pd.DataFrame, feature: str, bins: int = 10,
                                 height: int = 360) -> go.Figure:
    """Mean popularity per feature decile (clearer than a 28k-point scatter)."""
    data = tracks[[feature, "track_popularity"]].astype(float).dropna()
    data["bin"] = pd.qcut(data[feature], q=bins, duplicates="drop")
    grouped = data.groupby("bin", observed=True).agg(
        x=(feature, "mean"), popularity=("track_popularity", "mean"), n=("track_popularity", "size")
    ).reset_index()
    fig = go.Figure(
        go.Scatter(
            x=grouped["x"], y=grouped["popularity"], mode="lines+markers",
            line=dict(color=ACCENT, width=2), marker=dict(size=9, color=ACCENT,
                                                          line=dict(color=SURFACE, width=2)),
            customdata=grouped["n"],
            hovertemplate=pretty(feature) + " ≈ %{x:.3f}<br>Mean popularity: %{y:.1f}"
                                            "<br>%{customdata:,} tracks<extra></extra>",
        )
    )
    fig.update_xaxes(title=f"{pretty(feature)} (mean of each decile)")
    fig.update_yaxes(title="Mean popularity")
    return style(fig, height=height, legend=False)


def tier_feature_bar(tier_means: pd.DataFrame, features: list[str], height: int = 380) -> go.Figure:
    fig = go.Figure()
    for tier in tier_means.index:
        fig.add_trace(go.Bar(
            name=tier, x=[pretty(f) for f in features], y=tier_means.loc[tier, features],
            marker=dict(color=TIER_COLORS.get(tier, TEXT_MUTED), cornerradius=4),
            hovertemplate=tier + " · %{x}: %{y:.3f}<extra></extra>",
        ))
    fig.update_layout(barmode="group")
    fig.update_yaxes(title="Mean value")
    return style(fig, height=height)


def artist_radar(profile: dict, overall: pd.Series, height: int = 380) -> go.Figure:
    feats = config.UNIT_FEATURES
    theta = [pretty(f) for f in feats] + [pretty(feats[0])]
    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(
        r=[overall[f] for f in feats] + [overall[feats[0]]], theta=theta, name="All tracks",
        line=dict(color=TEXT_MUTED, width=2, dash="dot"),
    ))
    fig.add_trace(go.Scatterpolar(
        r=[profile[f] for f in feats] + [profile[feats[0]]], theta=theta, name=profile["artist"],
        fill="toself", fillcolor="rgba(43,213,116,0.2)", line=dict(color=ACCENT, width=2),
    ))
    fig.update_layout(polar=dict(bgcolor="rgba(0,0,0,0)",
                                 radialaxis=dict(range=[0, 1], gridcolor=GRID, color=TEXT_MUTED),
                                 angularaxis=dict(gridcolor=GRID, color=TEXT)))
    fig = style(fig, height=height)
    # Room for the angular labels; legend below the polar area.
    fig.update_layout(margin=dict(l=70, r=70, t=30, b=50),
                      legend=dict(orientation="h", yanchor="top", y=-0.05, x=0.5,
                                  xanchor="center"))
    return fig


# --------------------------------------------------------------------------- #
# Plotly - machine learning
# --------------------------------------------------------------------------- #
def confusion_matrix_heatmap(cm: list[list[int]], labels: list[str], height: int = 360) -> go.Figure:
    cm_arr = np.asarray(cm)
    pct = cm_arr / cm_arr.sum(axis=1, keepdims=True) * 100
    text = [[f"{cm_arr[i, j]:,}<br>({pct[i, j]:.0f}% of row)" for j in range(cm_arr.shape[1])]
            for i in range(cm_arr.shape[0])]
    fig = go.Figure(
        go.Heatmap(
            z=cm_arr, x=[f"Predicted {lab}" for lab in labels], y=[f"Actual {lab}" for lab in labels],
            colorscale=SEQUENTIAL_GREEN, text=text, texttemplate="%{text}",
            textfont=dict(color="#FFFFFF", size=14),
            hovertemplate="%{y} / %{x}: %{z:,}<extra></extra>", showscale=False,
        )
    )
    fig.update_yaxes(autorange="reversed")
    return style(fig, height=height, legend=False)


def feature_importance_bar(importances: pd.DataFrame, top: int = 15, height: int = 460) -> go.Figure:
    data = importances.head(top).iloc[::-1]
    error = data["std"] if "std" in data else None
    fig = go.Figure(
        go.Bar(
            x=data["importance"], y=[pretty(f) for f in data["feature"]], orientation="h",
            marker=dict(color=ACCENT, cornerradius=4),
            error_x=dict(type="data", array=error, color=TEXT_MUTED) if error is not None else None,
            hovertemplate="%{y}: %{x:.4f}<extra></extra>",
        )
    )
    fig.update_xaxes(title="Importance")
    return style(fig, height=height, legend=False)


def roc_curve_plot(curves: dict[str, dict], height: int = 380) -> go.Figure:
    colors = ["#338CED", "#E76624", ACCENT]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Chance",
                             line=dict(color=TEXT_MUTED, dash="dot", width=1)))
    for i, (name, c) in enumerate(curves.items()):
        fig.add_trace(go.Scatter(
            x=c["fpr"], y=c["tpr"], mode="lines", name=f"{name} (AUC {c['auc']:.3f})",
            line=dict(color=colors[i % len(colors)], width=2),
        ))
    fig.update_xaxes(title="False positive rate", range=[0, 1])
    fig.update_yaxes(title="True positive rate", range=[0, 1])
    return style(fig, height=height)


# --------------------------------------------------------------------------- #
# Static figures (Matplotlib / Seaborn) for reports/figures
# --------------------------------------------------------------------------- #
def _mpl_style() -> None:
    sns.set_theme(style="darkgrid", rc={
        "figure.facecolor": SURFACE, "axes.facecolor": PANEL, "axes.edgecolor": GRID,
        "grid.color": GRID, "text.color": TEXT, "axes.labelcolor": TEXT,
        "xtick.color": TEXT_MUTED, "ytick.color": TEXT_MUTED, "axes.titleweight": "bold",
        "savefig.facecolor": SURFACE, "font.size": 11,
    })


def save_static_figures(tracks: pd.DataFrame, memberships: pd.DataFrame,
                        out_dir: Path = config.FIGURES_DIR) -> list[Path]:
    """Render the core report figures as PNG files and return their paths."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    _mpl_style()
    saved: list[Path] = []

    def save(fig: plt.Figure, name: str) -> None:
        path = out_dir / name
        fig.tight_layout()
        fig.savefig(path, dpi=130)
        plt.close(fig)
        saved.append(path)

    # 1. Top artists
    top = analysis.top_artists_by_count(tracks, 15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(top["track_artist"], top["n_tracks"], color=ACCENT)
    ax.set(title="Top 15 artists by number of tracks", xlabel="Tracks", ylabel="")
    save(fig, "01_top_artists.png")

    # 2. Genres
    genres = analysis.genre_distribution(memberships, tracks)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(genres["genre_label"], genres["n_tracks"],
           color=[GENRE_COLORS[g] for g in genres["playlist_genre"]])
    for x, (n, s) in enumerate(zip(genres["n_tracks"], genres["share"])):
        ax.text(x, n, f"{n:,}\n({s:.1f}%)", ha="center", va="bottom", color=TEXT, fontsize=9)
    ax.set(title="Tracks per genre", ylabel="Distinct tracks")
    ax.margins(y=0.15)
    save(fig, "02_genre_distribution.png")

    # 3. Release trend
    years = analysis.releases_by_year(tracks)
    full = years[~years["partial_year"]]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(full["release_year"], full["n_tracks"], color=ACCENT, lw=2)
    ax.fill_between(full["release_year"], full["n_tracks"], color=ACCENT, alpha=0.15)
    ax.set(title=f"Tracks by album release year (to {config.LAST_COMPLETE_YEAR})",
           xlabel="Release year", ylabel="Tracks")
    save(fig, "03_release_trend.png")

    # 4. Popularity distribution
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(tracks["track_popularity"].astype(float), bins=50, color="#7C5CFA", edgecolor=SURFACE)
    ax.set(title="Popularity distribution", xlabel="Popularity (0-100)", ylabel="Tracks")
    save(fig, "04_popularity_distribution.png")

    # 5-7. Energy, danceability, tempo
    for i, feat in enumerate(["energy", "danceability", "tempo"], start=5):
        fig, ax = plt.subplots(figsize=(8, 4.5))
        sns.histplot(tracks[feat].astype(float).dropna(), bins=40, kde=True, color=ACCENT, ax=ax)
        ax.set(title=f"{pretty(feat)} distribution", xlabel=pretty(feat), ylabel="Tracks")
        save(fig, f"0{i}_{feat}_distribution.png")

    # 8. Correlation heatmap
    corr = analysis.correlation_matrix(tracks)
    fig, ax = plt.subplots(figsize=(10, 8))
    mask = np.triu(np.ones_like(corr, dtype=bool), k=0)  # hide diagonal + upper triangle
    lower = corr.iloc[1:, :-1]
    sns.heatmap(lower, mask=mask[1:, :-1], cmap="RdBu_r", vmin=-1, vmax=1, annot=True,
                fmt=".2f", annot_kws={"size": 8}, ax=ax, cbar_kws={"label": "Pearson r"},
                xticklabels=[pretty(c) for c in lower.columns],
                yticklabels=[pretty(c) for c in lower.index])
    ax.set_title("Correlation between audio features and popularity")
    save(fig, "08_correlation_heatmap.png")

    # 9. Popularity by genre
    pairs = memberships[["track_id", "playlist_genre"]].drop_duplicates().merge(
        tracks[["track_id", "track_popularity"]], on="track_id")
    pairs["genre"] = pairs["playlist_genre"].map(config.GENRE_LABELS)
    order = pairs.groupby("genre")["track_popularity"].median().sort_values(ascending=False).index
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.boxplot(data=pairs, x="genre", y="track_popularity", order=order, hue="genre",
                palette=GENRE_COLORS_LABELLED, legend=False, ax=ax,
                flierprops={"markerfacecolor": TEXT_MUTED, "markersize": 2})
    ax.set(title="Popularity by genre", xlabel="", ylabel="Popularity")
    save(fig, "09_popularity_by_genre.png")

    # 10. Feature means by popularity tier
    tier = analysis.features_by_popularity_tier(tracks, config.UNIT_FEATURES)
    fig, ax = plt.subplots(figsize=(10, 5))
    tier.T.plot(kind="bar", ax=ax, color=[TIER_COLORS[t] for t in tier.index], width=0.8)
    ax.set(title="Audio features by popularity tier", ylabel="Mean value", xlabel="")
    ax.set_xticklabels([pretty(f) for f in tier.columns], rotation=30, ha="right")
    ax.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT)
    save(fig, "10_features_by_popularity_tier.png")

    return saved
