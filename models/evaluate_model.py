"""Evaluate the saved popularity model on the held-out test artists.

Usage (from the project root, after `python -m models.train_model`):

    python -m models.evaluate_model

Re-creates the identical artist-grouped split, prints a classification
report, compares against the saved metrics and writes evaluation figures to
``reports/figures``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import ConfusionMatrixDisplay, classification_report  # noqa: E402

from src import config, modeling  # noqa: E402
from src.data_loader import load_processed_data  # noqa: E402
from src.visualizations import ACCENT, _mpl_style, pretty  # noqa: E402


def load_model(path: Path = config.MODEL_PATH) -> dict:
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} not found - run `python -m models.train_model` first.")
    return joblib.load(path)


def evaluate_saved_model(save_figures: bool = True, verbose: bool = True) -> dict:
    bundle = load_model()
    model = bundle["model"]
    tracks, _ = load_processed_data()
    split = modeling.split_data(tracks)
    if abs(split.threshold - bundle["threshold"]) > 1e-9:
        raise RuntimeError("Split threshold differs from training - data or seed changed.")

    metrics = modeling.evaluate(model, split.X_test, split.y_test)
    pred = model.predict(split.X_test)
    report = classification_report(split.y_test, pred, target_names=modeling.CLASS_LABELS,
                                   digits=3)
    if verbose:
        print(f"Target: popularity >= {bundle['threshold']:.0f}")
        print(report)
        for k in ("accuracy", "balanced_accuracy", "precision", "recall", "f1", "roc_auc"):
            print(f"{k:18s} {metrics[k]:.3f}")

    if config.METRICS_JSON.exists():
        saved = json.loads(config.METRICS_JSON.read_text(encoding="utf-8"))
        saved_f1 = saved["models"][saved["final_model"]]["f1"]
        metrics["matches_saved_metrics"] = abs(saved_f1 - metrics["f1"]) < 1e-9
        if verbose:
            print("Matches metrics.json:", metrics["matches_saved_metrics"])

    if save_figures:
        _mpl_style()
        config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        fig, ax = plt.subplots(figsize=(6, 5))
        ConfusionMatrixDisplay.from_predictions(
            split.y_test, pred, display_labels=modeling.CLASS_LABELS, cmap="Greens", ax=ax,
            colorbar=False)
        ax.set_title("Random forest - confusion matrix (test artists)")
        fig.tight_layout()
        fig.savefig(config.FIGURES_DIR / "11_confusion_matrix.png", dpi=130)
        plt.close(fig)

        imp = pd.DataFrame(json.loads(config.METRICS_JSON.read_text())["permutation_importance"])
        imp = imp.iloc[::-1]
        fig, ax = plt.subplots(figsize=(8, 5.5))
        ax.barh([pretty(f) for f in imp["feature"]], imp["importance"], xerr=imp["std"],
                color=ACCENT)
        ax.set(title="Permutation importance (drop in test ROC-AUC)", xlabel="Importance")
        fig.tight_layout()
        fig.savefig(config.FIGURES_DIR / "12_feature_importance.png", dpi=130)
        plt.close(fig)

    metrics["classification_report"] = report
    return metrics


if __name__ == "__main__":
    evaluate_saved_model()
