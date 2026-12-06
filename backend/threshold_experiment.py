"""Tune an accuracy threshold with training-only out-of-fold probabilities."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.train_model import DATA_PATH, FEATURES, TARGET, balance_dataset, clean_source


SEED = 83471


def main():
    frame = pd.read_csv(DATA_PATH, keep_default_na=False, dtype=str)
    usable, _ = clean_source(frame)
    balanced, _ = balance_dataset(usable)
    rng = np.random.default_rng(SEED)
    train_indices, test_indices = [], []
    for label in (0, 1):
        indices = balanced.index[balanced[TARGET].eq(label)].to_numpy()
        rng.shuffle(indices)
        test_indices.extend(indices[:200])
        train_indices.extend(indices[200:])
    X, y = balanced[FEATURES], balanced[TARGET]
    X_train, y_train = X.loc[train_indices], y.loc[train_indices]
    X_test, y_test = X.loc[test_indices], y.loc[test_indices]

    fitted = joblib.load(ROOT / "artifacts" / "water_potability_model.joblib")
    candidate = clone(fitted)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof_probabilities = cross_val_predict(
        candidate, X_train, y_train, cv=cv, method="predict_proba", n_jobs=1,
    )[:, 1]
    thresholds = np.arange(0.25, 0.751, 0.005)
    cv_scores = [accuracy_score(y_train, oof_probabilities >= threshold) for threshold in thresholds]
    best_index = int(np.argmax(cv_scores))
    threshold = float(thresholds[best_index])

    candidate.fit(X_train, y_train)
    probabilities = candidate.predict_proba(X_test)[:, 1]
    results = {}
    for name, predictions in {
        "default_0_5": probabilities >= 0.5,
        "cv_selected_threshold": probabilities >= threshold,
    }.items():
        results[name] = {
            "accuracy": float(accuracy_score(y_test, predictions)),
            "balanced_accuracy": float(balanced_accuracy_score(y_test, predictions)),
            "f1_potable": float(f1_score(y_test, predictions, zero_division=0)),
        }
    output = {
        "seed": SEED,
        "cv_optimal_threshold": threshold,
        "cv_accuracy_at_threshold": float(cv_scores[best_index]),
        "holdout_rows_per_class": 200,
        "holdout": results,
    }
    (ROOT / "artifacts" / "threshold_experiment.json").write_text(
        json.dumps(output, indent=2), encoding="utf-8",
    )
    pd.DataFrame({
        "actual": y_test.to_numpy(),
        "probability_potable": probabilities,
        "default_prediction": (probabilities >= 0.5).astype(int),
        "tuned_threshold_prediction": (probabilities >= threshold).astype(int),
    }).to_csv(ROOT / "exports" / "threshold_holdout_predictions.csv", index=False)
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
