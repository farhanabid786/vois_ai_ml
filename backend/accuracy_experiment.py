"""Search compact classifiers on a fresh stratified holdout split."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import randint, loguniform
from sklearn.ensemble import (
    AdaBoostClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, PowerTransformer, StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.train_model import (
    ARTIFACTS,
    DATA_PATH,
    EXPORTS,
    FEATURES,
    TARGET,
    balance_dataset,
    clean_source,
)
from backend.app.preprocessing import WaterQualityFeatureEngineer


SEED = 83471
N_ITER = 20


def candidates():
    spaces = {}

    spaces["Extra Trees"] = (
        Pipeline([
            ("imputer", SimpleImputer()),
            ("feature_engineer", WaterQualityFeatureEngineer()),
            ("classifier", ExtraTreesClassifier(random_state=SEED, n_jobs=1)),
        ]),
        {
            "imputer__strategy": ["mean", "median"],
            "classifier__n_estimators": randint(180, 501),
            "classifier__max_depth": [None, 8, 12, 16, 22],
            "classifier__max_features": ["sqrt", 0.5, 0.75, 1.0],
            "classifier__min_samples_leaf": randint(1, 13),
            "classifier__min_samples_split": randint(2, 16),
            "classifier__class_weight": [None, "balanced"],
        },
    )
    spaces["Random Forest"] = (
        Pipeline([
            ("imputer", SimpleImputer()),
            ("feature_engineer", WaterQualityFeatureEngineer()),
            ("classifier", RandomForestClassifier(random_state=SEED, n_jobs=1)),
        ]),
        {
            "imputer__strategy": ["mean", "median"],
            "classifier__n_estimators": randint(180, 501),
            "classifier__max_depth": [None, 8, 12, 16, 22],
            "classifier__max_features": ["sqrt", 0.5, 0.75, 1.0],
            "classifier__min_samples_leaf": randint(1, 13),
            "classifier__min_samples_split": randint(2, 16),
            "classifier__class_weight": [None, "balanced", "balanced_subsample"],
        },
    )
    spaces["HistGradientBoosting"] = (
        Pipeline([
            ("imputer", SimpleImputer()),
            ("feature_engineer", WaterQualityFeatureEngineer()),
            ("classifier", HistGradientBoostingClassifier(random_state=SEED)),
        ]),
        {
            "imputer__strategy": ["mean", "median"],
            "classifier__max_iter": randint(80, 401),
            "classifier__learning_rate": loguniform(0.015, 0.2),
            "classifier__max_leaf_nodes": randint(5, 32),
            "classifier__min_samples_leaf": randint(8, 61),
            "classifier__l2_regularization": loguniform(0.01, 30),
            "classifier__max_bins": [63, 127, 255],
        },
    )
    spaces["GradientBoosting"] = (
        Pipeline([
            ("imputer", SimpleImputer()),
            ("feature_engineer", WaterQualityFeatureEngineer()),
            ("classifier", GradientBoostingClassifier(random_state=SEED)),
        ]),
        {
            "imputer__strategy": ["mean", "median"],
            "classifier__n_estimators": randint(70, 351),
            "classifier__learning_rate": loguniform(0.015, 0.2),
            "classifier__max_depth": randint(1, 5),
            "classifier__min_samples_leaf": randint(4, 31),
            "classifier__subsample": [0.65, 0.8, 0.95, 1.0],
            "classifier__max_features": [None, "sqrt", 0.75],
        },
    )
    spaces["RBF or polynomial SVM"] = (
        Pipeline([
            ("imputer", SimpleImputer()),
            ("feature_engineer", WaterQualityFeatureEngineer()),
            ("power", "passthrough"),
            ("scaler", StandardScaler()),
            ("classifier", SVC(probability=True, random_state=SEED)),
        ]),
        {
            "imputer__strategy": ["mean", "median"],
            "power": ["passthrough", PowerTransformer(method="yeo-johnson")],
            "classifier__kernel": ["rbf", "poly"],
            "classifier__C": loguniform(0.03, 150),
            "classifier__gamma": ["scale", "auto", 0.0003, 0.003, 0.03, 0.3],
            "classifier__degree": [2, 3, 4],
            "classifier__class_weight": [None, "balanced"],
        },
    )
    spaces["MLP"] = (
        Pipeline([
            ("imputer", SimpleImputer()),
            ("feature_engineer", WaterQualityFeatureEngineer()),
            ("power", "passthrough"),
            ("scaler", StandardScaler()),
            ("classifier", MLPClassifier(
                random_state=SEED, early_stopping=True, max_iter=600,
                validation_fraction=0.15, n_iter_no_change=25,
            )),
        ]),
        {
            "imputer__strategy": ["mean", "median"],
            "power": ["passthrough", PowerTransformer(method="yeo-johnson")],
            "classifier__hidden_layer_sizes": [(32,), (64,), (64, 32), (96, 48), (128, 64)],
            "classifier__activation": ["relu", "tanh"],
            "classifier__alpha": loguniform(1e-5, 0.2),
            "classifier__learning_rate_init": loguniform(1e-4, 0.02),
        },
    )
    spaces["AdaBoost"] = (
        Pipeline([
            ("imputer", SimpleImputer()),
            ("feature_engineer", WaterQualityFeatureEngineer()),
            ("classifier", AdaBoostClassifier(random_state=SEED)),
        ]),
        {
            "imputer__strategy": ["mean", "median"],
            "classifier__n_estimators": randint(40, 401),
            "classifier__learning_rate": loguniform(0.02, 1.2),
        },
    )
    return spaces


def main():
    data = pd.read_csv(DATA_PATH, keep_default_na=False, dtype=str)
    usable, _ = clean_source(data)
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
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    rows, fitted = [], {}

    for name, (pipeline, params) in candidates().items():
        print(f"Searching {name} ({N_ITER} candidates x 5 folds)...", flush=True)
        search = RandomizedSearchCV(
            pipeline, params, n_iter=N_ITER, scoring="accuracy", cv=cv,
            random_state=SEED, n_jobs=2, refit=True, error_score="raise",
        )
        search.fit(X_train, y_train)
        pred = search.best_estimator_.predict(X_test)
        row = {
            "model": name,
            "cv_accuracy_mean": float(search.best_score_),
            "cv_accuracy_std": float(search.cv_results_["std_test_score"][search.best_index_]),
            "holdout_accuracy": float(accuracy_score(y_test, pred)),
            "holdout_balanced_accuracy": float(balanced_accuracy_score(y_test, pred)),
            "holdout_f1_potable": float(f1_score(y_test, pred, zero_division=0)),
            "best_params": {key: str(value) for key, value in search.best_params_.items()},
        }
        rows.append(row)
        fitted[name] = search.best_estimator_
        print(json.dumps(row, indent=2), flush=True)

    output = sorted(rows, key=lambda row: row["cv_accuracy_mean"], reverse=True)
    EXPORTS.mkdir(exist_ok=True)
    (ARTIFACTS / "accuracy_experiment.json").write_text(
        json.dumps({"seed": SEED, "test_rows_per_class": 200, "models": output}, indent=2),
        encoding="utf-8",
    )
    pd.DataFrame([{**row, "best_params": json.dumps(row["best_params"])} for row in output]).to_csv(
        EXPORTS / "accuracy_experiment.csv", index=False,
    )
    print("WINNER", json.dumps(output[0], indent=2), flush=True)


if __name__ == "__main__":
    main()
