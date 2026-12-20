"""Train the popularity classifiers and save the model + metrics.

Usage (from the project root):

    python -m models.train_model          # or: python models/train_model.py

Outputs
    models/artifacts/popularity_model.joblib  fitted Random Forest pipeline
    models/artifacts/metrics.json             metrics for every model, CV scores,
                                              confusion matrix, ROC curves and
                                              feature importances
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # allow `python models/train_model.py`
    sys.path.insert(0, str(ROOT))

import joblib  # noqa: E402
import sklearn  # noqa: E402

from src import config, modeling  # noqa: E402
from src.data_loader import load_processed_data  # noqa: E402

FINAL_MODEL = "Random forest"


def train(save: bool = True, run_cv: bool = True, verbose: bool = True) -> dict:
    """Train all models, evaluate on the held-out artists and optionally save."""
    start = time.perf_counter()
    tracks, _ = load_processed_data()
    split = modeling.split_data(tracks)
    log = print if verbose else (lambda *a, **k: None)
    log(f"Train: {len(split.X_train):,} tracks | Test: {len(split.X_test):,} tracks "
        f"| popular threshold (train 75th pct): popularity >= {split.threshold:.0f}")

    results: dict[str, dict] = {}
    fitted = {}
    for name, model in modeling.build_models().items():
        model.fit(split.X_train, split.y_train)
        fitted[name] = model
        metrics = modeling.evaluate(model, split.X_test, split.y_test)
        if run_cv and not name.startswith("Baseline"):
            metrics.update(modeling.cross_validate(modeling.build_models()[name], split))
        results[name] = metrics
        log(f"{name:28s} acc={metrics['accuracy']:.3f} f1={metrics['f1']:.3f} "
            f"roc_auc={metrics['roc_auc']:.3f}")

    final = fitted[FINAL_MODEL]
    perm = modeling.feature_importance(final, split.X_test, split.y_test)
    impurity = modeling.impurity_importance(final)

    payload = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sklearn_version": sklearn.__version__,
        "final_model": FINAL_MODEL,
        "target": f"track_popularity >= {split.threshold:.0f} (top quartile of training set)",
        "threshold": split.threshold,
        "class_labels": modeling.CLASS_LABELS,
        "features": modeling.FEATURES,
        "split": {
            "method": "GroupShuffleSplit by artist (80/20)",
            "n_train": int(len(split.X_train)),
            "n_test": int(len(split.X_test)),
            "positive_rate_train": float(split.y_train.mean()),
            "positive_rate_test": float(split.y_test.mean()),
        },
        "models": results,
        "permutation_importance": perm.to_dict(orient="records"),
        "impurity_importance": impurity.to_dict(orient="records"),
        "training_seconds": round(time.perf_counter() - start, 1),
    }

    if save:
        config.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump({"model": final, "threshold": split.threshold,
                     "features": modeling.FEATURES, "sklearn_version": sklearn.__version__},
                    config.MODEL_PATH, compress=3)
        config.METRICS_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        log(f"Saved model -> {config.MODEL_PATH.relative_to(config.PROJECT_ROOT)}")
        log(f"Saved metrics -> {config.METRICS_JSON.relative_to(config.PROJECT_ROOT)}")
    payload["_fitted_model"] = final
    return payload


if __name__ == "__main__":
    train()
