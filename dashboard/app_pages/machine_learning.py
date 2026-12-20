import pandas as pd
import streamlit as st

import common
from src import config, modeling
from src import visualizations as viz

common.page_header(
    "Machine learning",
    "Can audio features, release year and genre predict whether a track is popular?")
st.caption(":material/info: This page uses the full cleaned dataset; sidebar filters do not apply.")

try:
    metrics = common.load_metrics()
except Exception as exc:  # noqa: BLE001
    st.error(f"Model metrics could not be loaded or trained: {exc}", icon=":material/error:")
    st.stop()

final_name = metrics["final_model"]
rf = metrics["models"][final_name]
base = metrics["models"]["Baseline (majority class)"]
split = metrics["split"]

st.info(
    f"**Target:** a track is *popular* when {metrics['target']}. "
    f"**Split:** {split['method']}: {split['n_train']:,} training and {split['n_test']:,} test "
    f"tracks, with no artist in both. Popular share in the test set: "
    f"{split['positive_rate_test'] * 100:.1f}%.",
    icon=":material/target:",
)

with st.container(horizontal=True):
    st.metric("ROC-AUC", f"{rf['roc_auc']:.3f}", f"{rf['roc_auc'] - base['roc_auc']:+.3f} vs baseline",
              border=True, help="Probability that a random popular track is ranked above a random "
                                "non-popular one. 0.5 = chance.")
    st.metric("F1 (popular class)", f"{rf['f1']:.3f}", f"{rf['f1'] - base['f1']:+.3f} vs baseline",
              border=True)
    st.metric("Precision", f"{rf['precision']:.3f}", border=True,
              help="Of tracks predicted popular, the share that really are.")
    st.metric("Recall", f"{rf['recall']:.3f}", border=True,
              help="Of truly popular tracks, the share the model finds.")
    st.metric("Accuracy", f"{rf['accuracy']:.3f}", f"{rf['accuracy'] - base['accuracy']:+.3f} vs baseline",
              border=True, help="Accuracy is misleading here: always predicting 'not popular' "
                                f"already scores {base['accuracy']:.3f}.")

st.subheader("Model comparison", anchor=False)
rows = []
for name, m in metrics["models"].items():
    rows.append({
        "Model": name, "Accuracy": m["accuracy"], "Balanced accuracy": m["balanced_accuracy"],
        "Precision": m["precision"], "Recall": m["recall"], "F1": m["f1"],
        "ROC-AUC": m["roc_auc"], "PR-AUC": m["average_precision"],
        "CV ROC-AUC (5-fold, grouped)": (f"{m['cv_roc_auc_mean']:.3f} ± {m['cv_roc_auc_std']:.3f}"
                                         if "cv_roc_auc_mean" in m else "-"),
    })
num_fmt = st.column_config.NumberColumn(format="%.3f")
st.dataframe(pd.DataFrame(rows), hide_index=True,
             alt="Test metrics for the baseline, logistic regression and random forest",
             column_config={c: num_fmt for c in ["Accuracy", "Balanced accuracy", "Precision",
                                                 "Recall", "F1", "ROC-AUC", "PR-AUC"]})

a, b = st.columns(2)
with a.container(border=True):
    st.subheader(f"Confusion matrix · {final_name.lower()}", anchor=False)
    common.chart(viz.confusion_matrix_heatmap(rf["confusion_matrix"], metrics["class_labels"]),
                 "Counts of correct and incorrect predictions on test artists", "ml_cm")
with b.container(border=True):
    st.subheader("ROC curves", anchor=False)
    curves = {n: {**m["roc_curve"], "auc": m["roc_auc"]} for n, m in metrics["models"].items()
              if not n.startswith("Baseline")}
    common.chart(viz.roc_curve_plot(curves),
                 "ROC curves of logistic regression and random forest on test artists", "ml_roc")

with st.container(border=True):
    st.subheader("Feature importance", anchor=False)
    kind = st.segmented_control(
        "Method", ["Permutation (test set)", "Impurity (random forest)"],
        default="Permutation (test set)", required=True, key="ml_imp_kind",
        help="Permutation importance = drop in test ROC-AUC when a feature is shuffled. "
             "Impurity importance is computed on training data and favours continuous features.")
    imp = pd.DataFrame(metrics["permutation_importance"] if kind.startswith("Permutation")
                       else metrics["impurity_importance"])
    common.chart(viz.feature_importance_bar(imp), "Features ranked by importance", "ml_imp")
    top3 = ", ".join(viz.pretty(f) for f in imp["feature"].head(3))
    st.caption(f"Most important features ({kind.split(' ')[0].lower()}): {top3}.")

st.subheader("What-if predictor", anchor=False)
st.caption("Set the characteristics of a hypothetical track. The model returns the estimated "
           "probability that it is in the popular class.")
tracks, _ = common.load_data()
med = tracks[modeling.NUMERIC_FEATURES].astype(float).median()
with st.form("ml_predict", border=True):
    c1, c2, c3 = st.columns(3)
    values: dict = {}
    sliders = {
        c1: ["danceability", "energy", "valence", "acousticness"],
        c2: ["speechiness", "instrumentalness", "liveness"],
    }
    for col, feats in sliders.items():
        for f in feats:
            values[f] = col.slider(viz.pretty(f), 0.0, 1.0, float(round(med[f], 2)), 0.01,
                                   key=f"ml_{f}")
    values["loudness"] = c2.slider("Loudness (dB)", -30.0, 0.0, float(round(med["loudness"], 1)),
                                   0.5, key="ml_loudness")
    values["tempo"] = c3.slider("Tempo (BPM)", 50, 220, int(med["tempo"]), key="ml_tempo")
    values["duration_min"] = c3.slider("Duration (min)", 1.0, 10.0,
                                       float(round(med["duration_min"], 1)), 0.1, key="ml_dur")
    values["release_year"] = c3.slider("Release year", int(tracks["release_year"].min()),
                                       int(tracks["release_year"].max()), 2018, key="ml_year")
    genre = c1.selectbox("Primary genre", list(config.GENRE_LABELS),
                         format_func=config.GENRE_LABELS.get, key="ml_genre")
    keys = ["C", "C♯/D♭", "D", "D♯/E♭", "E", "F", "F♯/G♭", "G", "G♯/A♭", "A", "A♯/B♭", "B"]
    key = c3.selectbox("Key", range(12), format_func=lambda k: keys[k], key="ml_key")
    mode = c2.segmented_control("Mode", [1, 0], default=1, required=True,
                                format_func=lambda m: "Major" if m == 1 else "Minor",
                                key="ml_mode")
    submitted = st.form_submit_button("Predict", icon=":material/play_arrow:", type="primary")

if submitted:
    try:
        model, threshold = common.load_model()
        row = pd.DataFrame([{**values, "primary_genre": genre, "key": key, "mode": mode}])
        proba = float(model.predict_proba(modeling.prepare_features(row))[:, 1][0])
        label = "Popular" if proba >= 0.5 else "Not popular"
        c1, c2 = st.columns(2)
        c1.metric("Predicted class", label, border=True)
        c2.metric("Probability of 'popular'", f"{proba * 100:.1f}%", border=True,
                  help=f"Popular means popularity >= {threshold:.0f}. The model was trained with "
                       "balanced class weights, so 50% is the decision point.")
    except Exception as exc:  # noqa: BLE001
        st.error(f"Prediction failed: {exc}", icon=":material/error:")

with st.expander("Methodology and limitations", icon=":material/rule:", expanded=True):
    st.markdown(f"""
- **Features:** {", ".join(viz.pretty(f) for f in metrics["features"])}.
- **Leakage controls:** the popularity threshold comes from the training split only; the split is
  grouped by artist; identifiers, names, playlist counts and anything derived from popularity are
  excluded; all preprocessing is fitted inside a scikit-learn pipeline on training data.
- **Baseline:** always predicting "not popular" gives {base['accuracy']:.1%} accuracy but finds no
  popular tracks (F1 = 0), so accuracy alone is not a useful metric here.
- **Performance is moderate** (ROC-AUC {rf['roc_auc']:.3f}). Popularity depends heavily on things
  this dataset does not contain (marketing, artist fame, playlist placement, release timing), so
  audio features explain only part of it.
- **Genre and release year are the strongest signals.** Both partly describe *how the playlists
  were assembled* (recent tracks are more popular at collection time) rather than the audio itself.
- **Snapshot data:** popularity was captured in January 2020 and changes over time.
- **Sample bias:** tracks come from playlists in six genres and are not a random sample of
  Spotify's catalogue, so results do not generalise to all music.
""")
