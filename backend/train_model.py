"""Train and save a balanced water classifier."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from joblib import parallel_backend
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.inspection import permutation_importance
from sklearn.impute import SimpleImputer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.model_selection import cross_val_predict, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.base import clone

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.app.preprocessing import WaterQualityFeatureEngineer  # noqa: E402

DATA_PATH = ROOT / "water_potability.csv"
ARTIFACTS = ROOT / "artifacts"
EXPORTS = ROOT / "exports"
FEATURES = [
    "ph", "Hardness", "Solids", "Chloramines", "Sulfate",
    "Conductivity", "Organic_carbon", "Trihalomethanes", "Turbidity",
]
TARGET = "Potability"
SEED = 2026
SPLIT_SEED = 83471
TEST_ROWS_PER_CLASS = 200
SAMPLES_PER_CLASS = 1200
SEARCH_ITERATIONS = 10
OUTLIER_GAIN_REQUIRED = 0.01
ENGINEERED_FEATURES = ["ph_deviation_from_7", "ph_outside_6_5_to_8_5"]
MODEL_NAMES = [
    "Histogram Gradient Boosting", "Gradient Boosting", "Extra Trees",
    "Random Forest", "RBF SVM", "K-Nearest Neighbors",
]


def _tokens(series: pd.Series) -> pd.Series:
    return series.astype("string").str.strip().str.lower()


def clean_source(data: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Clean impossible values and retain rows with valid labels."""
    source = data.copy()
    tokens = {column: _tokens(source[column]) for column in FEATURES + [TARGET]}
    blank_counts = {column: int(tokens[column].eq("").sum()) for column in tokens}
    nan_counts = {
        column: int(source[column].isna().sum() + tokens[column].eq("nan").sum())
        for column in tokens
    }
    null_token_counts = {
        column: int(tokens[column].isin(["na", "n/a", "null", "none"]).sum())
        for column in tokens
    }
    numeric = source[FEATURES + [TARGET]].apply(pd.to_numeric, errors="coerce")
    source_target_counts = numeric[TARGET].value_counts().sort_index()
    duplicate_count = int(numeric.duplicated().sum())
    zero_counts = {column: int(numeric[column].eq(0).sum()) for column in FEATURES + [TARGET]}
    numeric = numeric.drop_duplicates().reset_index(drop=True)

    invalid_counts = {}
    for column in FEATURES:
        invalid = numeric[column].notna() & ~np.isfinite(numeric[column])
        if column == "ph":
            invalid |= numeric[column].notna() & ~numeric[column].between(0, 14)
        else:
            invalid |= numeric[column].notna() & (numeric[column] < 0)
        invalid_counts[column] = int(invalid.sum())
        numeric.loc[invalid, column] = np.nan

    invalid_target = numeric[TARGET].notna() & ~numeric[TARGET].isin([0, 1])
    numeric.loc[invalid_target, TARGET] = np.nan
    invalid_target_rows = int(numeric[TARGET].isna().sum())
    numeric = numeric.dropna(subset=[TARGET]).copy()
    numeric[TARGET] = numeric[TARGET].astype(int)

    complete = numeric.dropna(subset=FEATURES)
    complete_counts = complete[TARGET].value_counts().sort_index()
    missing_by_class = {
        str(label): int(group[FEATURES].isna().any(axis=1).sum())
        for label, group in numeric.groupby(TARGET)
    }
    usable = numeric.reset_index(drop=True)
    audit = {
        "source_rows": int(len(source)),
        "source_target_counts": {str(k): int(v) for k, v in source_target_counts.items()},
        "duplicate_rows_removed": duplicate_count,
        "blank_cells_by_column": blank_counts,
        "nan_values_or_tokens_by_column": nan_counts,
        "other_null_tokens_by_column": null_token_counts,
        "zero_values_by_column": zero_counts,
        "invalid_measurements_by_column": invalid_counts,
        "invalid_or_missing_target_rows_removed": invalid_target_rows,
        "incomplete_rows_by_class": missing_by_class,
        "complete_case_rows": int(len(complete)),
        "complete_case_class_counts": {str(k): int(v) for k, v in complete_counts.items()},
        "valid_labeled_rows": int(len(usable)),
        "missing_values_before_imputation": {
            str(k): int(v) for k, v in usable[FEATURES].isna().sum().items()
        },
    }
    return usable, audit


def balance_dataset(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Select a balanced sample without replacement."""
    counts = frame[TARGET].value_counts().sort_index()
    if set(counts.index) != {0, 1} or int(counts.min()) < SAMPLES_PER_CLASS:
        raise ValueError(f"Need at least {SAMPLES_PER_CLASS} labeled rows in each class.")
    per_class = SAMPLES_PER_CLASS
    balanced = pd.concat([
        frame.loc[frame[TARGET].eq(label)].sample(n=per_class, random_state=SEED)
        for label in (0, 1)
    ]).sample(frac=1, random_state=SEED).reset_index(drop=True)
    return balanced, {
        "available_complete_rows_by_class": {str(k): int(v) for k, v in counts.items()},
        "selected_rows_by_class": {"0": per_class, "1": per_class},
        "undersampled_rows_by_class": {str(k): int(counts[k] - per_class) for k in counts.index},
    }


def balanced_split(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    """Use a fresh reproducible balanced holdout."""
    rng = np.random.default_rng(SPLIT_SEED)
    train_indices, test_indices = [], []
    for label in (0, 1):
        indices = frame.index[frame[TARGET].eq(label)].to_numpy()
        rng.shuffle(indices)
        test_indices.extend(indices[:TEST_ROWS_PER_CLASS])
        train_indices.extend(indices[TEST_ROWS_PER_CLASS:])
    train = frame.loc[train_indices].sample(frac=1, random_state=SPLIT_SEED).reset_index(drop=True)
    test = frame.loc[test_indices].sample(frac=1, random_state=SPLIT_SEED + 1).reset_index(drop=True)
    return train[FEATURES], train[TARGET], test[FEATURES], test[TARGET]


def balance_training_rows(X: pd.DataFrame, y: pd.Series) -> tuple[pd.DataFrame, pd.Series]:
    counts = y.value_counts()
    size = int(counts.min())
    chosen = pd.concat([
        y.loc[y.eq(label)].sample(n=size, random_state=SEED + int(label))
        for label in sorted(counts.index)
    ])
    return X.loc[chosen.index], y.loc[chosen.index]


def outlier_mask(X: pd.DataFrame, multiplier: float) -> pd.Series:
    q1, q3 = X.quantile(0.25), X.quantile(0.75)
    fence = multiplier * (q3 - q1)
    return ((X.lt(q1 - fence)) | (X.gt(q3 + fence))).any(axis=1)


def base_classifier(name: str):
    if name == "Histogram Gradient Boosting":
        return HistGradientBoostingClassifier(
            max_iter=120, learning_rate=0.06, max_leaf_nodes=7,
            min_samples_leaf=25, l2_regularization=5, random_state=SEED,
        )
    if name == "Extra Trees":
        return ExtraTreesClassifier(
            n_estimators=160, max_depth=12, max_features=0.8,
            min_samples_leaf=5, random_state=SEED, n_jobs=1,
        )
    if name == "Gradient Boosting":
        return GradientBoostingClassifier(
            n_estimators=120, learning_rate=0.05, max_depth=2,
            min_samples_leaf=12, subsample=0.85, random_state=SEED,
        )
    if name == "RBF SVM":
        return SVC(C=1.0, gamma="scale", kernel="rbf", probability=True, random_state=SEED)
    if name == "K-Nearest Neighbors":
        return KNeighborsClassifier(n_neighbors=31, weights="distance", p=2, n_jobs=1)
    return RandomForestClassifier(
        n_estimators=160, max_depth=12, max_features="sqrt",
        min_samples_leaf=5, random_state=SEED, n_jobs=1,
    )


def build_pipeline(name: str, engineer: bool = True) -> Pipeline:
    steps = [
        ("imputer", SimpleImputer(strategy="mean")),
        ("feature_engineer", WaterQualityFeatureEngineer() if engineer else "passthrough"),
    ]
    if name in {"RBF SVM", "K-Nearest Neighbors"}:
        steps.append(("scaler", StandardScaler()))
    steps.append(("classifier", base_classifier(name)))
    return Pipeline(steps)


def strategy_benchmark(X: pd.DataFrame, y: pd.Series, cv) -> pd.DataFrame:
    """Compare three compact models, feature engineering, and IQR deletion."""
    rows = []
    for model_name in MODEL_NAMES:
        for engineer in (False, True):
            for multiplier in (None, 1.5, 3.0):
                folds = []
                deleted_per_fold = []
                for train_idx, valid_idx in cv.split(X, y):
                    X_fold, y_fold = X.iloc[train_idx].copy(), y.iloc[train_idx].copy()
                    deleted = 0
                    if multiplier is not None:
                        flags = outlier_mask(X_fold, multiplier)
                        deleted = int(flags.sum())
                        X_fold, y_fold = X_fold.loc[~flags], y_fold.loc[~flags]
                        X_fold, y_fold = balance_training_rows(X_fold, y_fold)
                    pipeline = build_pipeline(model_name, engineer)
                    pipeline.fit(X_fold, y_fold)
                    prediction = pipeline.predict(X.iloc[valid_idx])
                    actual = y.iloc[valid_idx]
                    folds.append({
                        "accuracy": accuracy_score(actual, prediction),
                        "balanced_accuracy": balanced_accuracy_score(actual, prediction),
                        "f1_potable": f1_score(actual, prediction, zero_division=0),
                    })
                    deleted_per_fold.append(deleted)
                rows.append({
                    "model": model_name,
                    "engineered_features": engineer,
                    "outlier_rule": "retain" if multiplier is None else f"remove_{multiplier:g}_IQR",
                    "mean_cv_accuracy": float(np.mean([fold["accuracy"] for fold in folds])),
                    "std_cv_accuracy": float(np.std([fold["accuracy"] for fold in folds])),
                    "mean_cv_balanced_accuracy": float(np.mean([fold["balanced_accuracy"] for fold in folds])),
                    "mean_cv_f1_potable": float(np.mean([fold["f1_potable"] for fold in folds])),
                    "mean_training_rows_removed": float(np.mean(deleted_per_fold)),
                })
    return pd.DataFrame(rows).sort_values("mean_cv_accuracy", ascending=False)


def model_space(name: str) -> dict:
    if name == "Histogram Gradient Boosting":
        return {
            "classifier__max_iter": [80, 110, 140, 170],
            "classifier__learning_rate": [0.04, 0.06, 0.08],
            "classifier__max_leaf_nodes": [5, 7, 11],
            "classifier__min_samples_leaf": [20, 30, 40],
            "classifier__l2_regularization": [1, 5, 10],
        }
    if name == "Extra Trees":
        return {
            "classifier__n_estimators": [120, 160, 220],
            "classifier__max_depth": [8, 12, 16],
            "classifier__max_features": ["sqrt", 0.7, 0.9],
            "classifier__min_samples_leaf": [4, 6, 10],
        }
    if name == "Gradient Boosting":
        return {
            "classifier__n_estimators": [80, 120, 160, 200],
            "classifier__learning_rate": [0.03, 0.05, 0.08],
            "classifier__max_depth": [1, 2, 3],
            "classifier__min_samples_leaf": [8, 12, 20],
            "classifier__subsample": [0.7, 0.85, 1.0],
        }
    if name == "RBF SVM":
        return {
            "classifier__C": [0.1, 0.5, 1, 2, 5, 10],
            "classifier__gamma": ["scale", 0.001, 0.01, 0.1],
        }
    if name == "K-Nearest Neighbors":
        return {
            "classifier__n_neighbors": [11, 21, 31, 41, 51],
            "classifier__weights": ["uniform", "distance"],
            "classifier__p": [1, 2],
        }
    return {
        "classifier__n_estimators": [120, 160, 220],
        "classifier__max_depth": [8, 12, 16],
        "classifier__max_features": ["sqrt", 0.7, 0.9],
        "classifier__min_samples_leaf": [4, 6, 10],
    }


def metric_record(y_true, predicted) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, predicted)),
        "precision_potable": float(precision_score(y_true, predicted, zero_division=0)),
        "recall_potable": float(recall_score(y_true, predicted, zero_division=0)),
        "f1_potable": float(f1_score(y_true, predicted, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, predicted, labels=[0, 1]).tolist(),
    }


def train() -> dict:
    EXPORTS.mkdir(exist_ok=True)
    ARTIFACTS.mkdir(exist_ok=True)
    raw = pd.read_csv(DATA_PATH, keep_default_na=False, dtype=str)
    usable, audit = clean_source(raw)
    balanced, balance_audit = balance_dataset(usable)
    X_train, y_train, X_test, y_test = balanced_split(balanced)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    strategies = strategy_benchmark(X_train, y_train, cv)
    strategies.to_csv(EXPORTS / "model_strategy_comparison.csv", index=False)

    eligible = []
    for model_name in MODEL_NAMES:
        for engineer in (False, True):
            subset = strategies.loc[
                strategies["model"].eq(model_name)
                & strategies["engineered_features"].eq(engineer)
            ]
            keep = subset.loc[subset["outlier_rule"].eq("retain")].iloc[0]
            best_filter = subset.loc[~subset["outlier_rule"].eq("retain")].sort_values(
                "mean_cv_accuracy", ascending=False
            ).iloc[0]
            use_filter = (
                best_filter["mean_cv_accuracy"] - keep["mean_cv_accuracy"]
                >= OUTLIER_GAIN_REQUIRED
            )
            chosen = best_filter if use_filter else keep
            eligible.append(chosen)
    original_train_counts = y_train.value_counts().sort_index()
    base_X_train, base_y_train = X_train.copy(), y_train.copy()
    candidates = [
        max((row for row in eligible if row["model"] == name), key=lambda row: row["mean_cv_accuracy"])
        for name in MODEL_NAMES
    ]
    tuned, search_exports = [], []
    with parallel_backend("threading", n_jobs=2):
        for candidate in candidates:
            candidate_name = str(candidate["model"])
            candidate_engineering = bool(candidate["engineered_features"])
            candidate_rule = str(candidate["outlier_rule"])
            candidate_multiplier = None if candidate_rule == "retain" else float(candidate_rule.split("_")[1])
            candidate_X, candidate_y = X_train.copy(), y_train.copy()
            removed = 0
            if candidate_multiplier is not None:
                flagged = outlier_mask(candidate_X, candidate_multiplier)
                removed = int(flagged.sum())
                candidate_X, candidate_y = candidate_X.loc[~flagged], candidate_y.loc[~flagged]
                candidate_X, candidate_y = balance_training_rows(candidate_X, candidate_y)
            candidate_search = RandomizedSearchCV(
                estimator=build_pipeline(candidate_name, candidate_engineering),
                param_distributions={
                    "imputer__strategy": ["mean", "median"],
                    **model_space(candidate_name),
                },
                n_iter=SEARCH_ITERATIONS,
                scoring="accuracy",
                cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED),
                random_state=SEED,
                n_jobs=2,
                refit=True,
                return_train_score=False,
            )
            candidate_search.fit(candidate_X, candidate_y)
            search_frame = pd.DataFrame(candidate_search.cv_results_)
            search_frame["model"] = candidate_name
            search_frame["engineered_features"] = candidate_engineering
            search_frame["outlier_rule"] = candidate_rule
            search_exports.append(search_frame)
            tuned.append({
                "name": candidate_name,
                "engineered": candidate_engineering,
                "rule": candidate_rule,
                "multiplier": candidate_multiplier,
                "removed": removed,
                "X_train": candidate_X,
                "y_train": candidate_y,
                "search": candidate_search,
            })
    pd.concat(search_exports, ignore_index=True).sort_values("rank_test_score").to_csv(
        EXPORTS / "hyperparameter_search.csv", index=False
    )
    winner = max(tuned, key=lambda item: item["search"].best_score_)
    selected_name = winner["name"]
    engineer_features = winner["engineered"]
    selected_rule = winner["rule"]
    selected_multiplier = winner["multiplier"]
    outlier_rows_removed = winner["removed"]
    X_train, y_train = winner["X_train"], winner["y_train"]
    search = winner["search"]
    model = search.best_estimator_
    ensemble_components = {
        item["name"]: item["search"].best_estimator_ for item in tuned
    }
    ensemble = VotingClassifier(
        estimators=[
            ("svm", ensemble_components["RBF SVM"]),
            ("rf", ensemble_components["Random Forest"]),
            ("et", ensemble_components["Extra Trees"]),
        ],
        voting="soft",
        weights=[2, 1, 1],
        n_jobs=1,
    )
    ensemble_scores = cross_val_score(
        ensemble, base_X_train, base_y_train,
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED),
        scoring="accuracy", n_jobs=1,
    )
    ensemble_cv_accuracy = float(ensemble_scores.mean())
    if ensemble_cv_accuracy > float(search.best_score_):
        selected_name = "Weighted Soft Voting"
        engineer_features = True
        selected_rule = "retain"
        selected_multiplier = None
        outlier_rows_removed = 0
        X_train, y_train = base_X_train, base_y_train
        model = ensemble.fit(X_train, y_train)
        selected_cv_accuracy = ensemble_cv_accuracy
        selected_cv_std = float(ensemble_scores.std())
    else:
        selected_cv_accuracy = float(search.best_score_)
        selected_cv_std = float(pd.DataFrame(search.cv_results_).sort_values("rank_test_score").iloc[0]["std_test_score"])

    test_probability = model.predict_proba(X_test)[:, 1]
    threshold_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SPLIT_SEED)
    oof_probability = cross_val_predict(
        clone(model), X_train, y_train, cv=threshold_cv,
        method="predict_proba", n_jobs=1,
    )[:, 1]
    thresholds = np.arange(0.25, 0.751, 0.005)
    threshold_scores = np.asarray([
        accuracy_score(y_train, oof_probability >= threshold)
        for threshold in thresholds
    ])
    best_threshold_indices = np.flatnonzero(
        np.isclose(threshold_scores, threshold_scores.max())
    )
    threshold_index = min(best_threshold_indices, key=lambda index: abs(thresholds[index] - 0.5))
    decision_threshold = float(thresholds[threshold_index])
    test_prediction = (test_probability >= decision_threshold).astype(int)
    other_models = {
        item["name"]: metric_record(y_test, item["search"].best_estimator_.predict(X_test))
        for item in tuned
    }
    if ensemble_cv_accuracy > float(search.best_score_):
        other_models["Weighted Soft Voting"] = metric_record(y_test, test_prediction)
    else:
        other_models[selected_name] = metric_record(y_test, test_prediction)
    other_models["Balanced random baseline"] = metric_record(
        y_test, np.random.default_rng(SEED).integers(0, 2, size=len(y_test))
    )

    feature_names = FEATURES + (ENGINEERED_FEATURES if engineer_features else [])
    classifier = model.named_steps["classifier"] if isinstance(model, Pipeline) else model
    if hasattr(classifier, "feature_importances_"):
        importance_values = classifier.feature_importances_
        importance_names = feature_names
    else:
        perm = permutation_importance(
            model, X_test, y_test, scoring="balanced_accuracy", n_repeats=5,
            random_state=SEED, n_jobs=1,
        )
        importance_values = perm.importances_mean
        importance_names = FEATURES
    importances = sorted(
        [{"feature": name, "importance": float(value)} for name, value in zip(importance_names, importance_values)],
        key=lambda item: item["importance"], reverse=True,
    )

    q1, q3 = balanced[FEATURES].quantile(0.25), balanced[FEATURES].quantile(0.75)
    spread = q3 - q1
    flags_15 = outlier_mask(balanced[FEATURES], 1.5)
    flags_3 = outlier_mask(balanced[FEATURES], 3.0)
    target_counts = balanced[TARGET].value_counts().sort_index()

    deployment_model = clone(model).fit(balanced[FEATURES], balanced[TARGET])
    if isinstance(deployment_model, Pipeline):
        imputer = deployment_model.named_steps["imputer"]
    else:
        imputer = deployment_model.named_estimators_["svm"].named_steps["imputer"]
    imputed_balanced = pd.DataFrame(
        imputer.transform(balanced[FEATURES]), columns=FEATURES, index=balanced.index
    )
    if imputed_balanced.isna().any().any():
        raise ValueError("Mean imputation must leave no missing model inputs.")

    balanced_export = imputed_balanced.assign(
        Potability=balanced[TARGET].to_numpy(),
        Potability_label=balanced[TARGET].map({0: "Non-potable", 1: "Potable"}).to_numpy(),
    )
    balanced_export.to_csv(EXPORTS / "balanced_training_data.csv", index=False)
    pd.DataFrame({
        "feature": FEATURES,
        "missing_before_imputation": [int(balanced[c].isna().sum()) for c in FEATURES],
        "training_fill_value": imputer.statistics_,
        "imputation_method": imputer.strategy,
        "iqr_lower_fence": (q1 - 1.5 * spread).to_numpy(),
        "iqr_flagged_rows": [int(((balanced[c] < q1[c] - 1.5 * spread[c]) | (balanced[c] > q3[c] + 1.5 * spread[c])).sum()) for c in FEATURES],
        "extreme_lower_fence_3_iqr": (q1 - 3 * spread).to_numpy(),
        "extreme_upper_fence_3_iqr": (q3 + 3 * spread).to_numpy(),
        "extreme_flagged_rows": [int(((balanced[c] < q1[c] - 3 * spread[c]) | (balanced[c] > q3[c] + 3 * spread[c])).sum()) for c in FEATURES],
    }).to_csv(EXPORTS / "data_quality_report.csv", index=False)
    pd.DataFrame(importances).to_csv(EXPORTS / "feature_importance.csv", index=False)
    pd.DataFrame({
        "actual": y_test.to_numpy(), "predicted": test_prediction,
        "default_prediction": (test_probability >= 0.5).astype(int),
        "probability_potable": test_probability,
    }).to_csv(EXPORTS / "held_out_predictions.csv", index=False)

    joblib.dump(deployment_model, ARTIFACTS / "water_potability_model.joblib", compress=3)
    model_bytes = (ARTIFACTS / "water_potability_model.joblib").stat().st_size
    confusion = confusion_matrix(y_test, test_prediction, labels=[0, 1]).tolist()
    summary = {
        "project": "Water Quality Prediction and Analysis",
        "selected_model": selected_name,
        "feature_engineering": (
            {item["name"]: item["engineered"] for item in tuned}
            if selected_name == "Weighted Soft Voting" else engineer_features
        ),
        "test_rows_per_class": test_rows_per_class(balanced),
        "random_seed": SEED,
        "split_seed": SPLIT_SEED,
        "dataset": {
            "features": len(FEATURES),
            "rows": int(len(balanced)),
            "target_counts": {str(k): int(v) for k, v in target_counts.items()},
            "target_percentages": {str(k): float(v / len(balanced) * 100) for k, v in target_counts.items()},
            "complete_case_counts_before_balance": audit["complete_case_class_counts"],
            "valid_labeled_counts_before_balance": audit["source_target_counts"],
            "rows_removed_to_balance": balance_audit["undersampled_rows_by_class"],
            "training_counts_before_outlier_filter": {str(k): int(v) for k, v in original_train_counts.items()},
            "evaluation_training_counts_after_outlier_filter": {str(k): int(v) for k, v in y_train.value_counts().sort_index().items()},
            "final_model_fit_counts_by_class": {str(k): int(v) for k, v in target_counts.items()},
            "held_out_counts": {str(k): int(v) for k, v in y_test.value_counts().sort_index().items()},
            "missing_values_before_imputation": {c: int(v) for c, v in balanced[FEATURES].isna().sum().items()},
            "missing_values_after_imputation": {c: int(v) for c, v in imputed_balanced.isna().sum().items()},
            "imputation_strategy": (
                {name: item["search"].best_params_["imputer__strategy"] for name, item in ((i["name"], i) for i in tuned)}
                if selected_name == "Weighted Soft Voting" else imputer.strategy
            ),
            "zero_values": {c: int(v) for c, v in audit["zero_values_by_column"].items() if v},
            "audit": audit,
        },
        "outliers": {
            "iqr_1_5_rows": int(flags_15.sum()),
            "iqr_3_rows": int(flags_3.sum()),
            "selected_rule": selected_rule,
            "cv_gain_required": OUTLIER_GAIN_REQUIRED,
            "rows_removed_from_training": outlier_rows_removed,
            "per_feature_1_5_counts": {
                c: int(((balanced[c] < q1[c] - 1.5 * spread[c]) | (balanced[c] > q3[c] + 1.5 * spread[c])).sum())
                for c in FEATURES
            },
            "per_feature_3_counts": {
                c: int(((balanced[c] < q1[c] - 3 * spread[c]) | (balanced[c] > q3[c] + 3 * spread[c])).sum())
                for c in FEATURES
            },
        },
        "cv": {
            "folds": 5,
            "selection_metric": "accuracy (balanced sample with fold-local imputation)",
            "best_mean_accuracy": selected_cv_accuracy,
            "best_std_accuracy": selected_cv_std,
            "tuned_winner_cv_accuracy": selected_cv_accuracy,
            "tuned_candidate_cv_accuracy": {
                **{item["name"]: float(item["search"].best_score_) for item in tuned},
                "Weighted Soft Voting": ensemble_cv_accuracy,
            },
            "decision_threshold": decision_threshold,
            "decision_threshold_accuracy": float(threshold_scores[threshold_index]),
        },
        "strategy_comparison": strategies.to_dict(orient="records"),
        "best_parameters": (
            {name: {k: str(v) for k, v in item["search"].best_params_.items()} for name, item in ((i["name"], i) for i in tuned)}
            if selected_name == "Weighted Soft Voting"
            else {k: str(v) for k, v in search.best_params_.items()}
        ),
        "models": other_models,
        "confusion_matrix": confusion,
        "feature_importance": importances,
        "model_artifact_bytes": int(model_bytes),
        "final_model_fit_rows": int(len(balanced)),
        "disclaimer": "Educational estimate only; not a laboratory result or safety determination.",
    }
    (ARTIFACTS / "model_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({
        "audit": audit,
        "balance": balance_audit,
        "split": {"train": y_train.value_counts().sort_index().to_dict(), "test": y_test.value_counts().sort_index().to_dict()},
        "outlier_strategy": {"selected": selected_rule, "removed_from_training": outlier_rows_removed},
        "selected_model": selected_name,
        "cv_accuracy": summary["cv"]["best_mean_accuracy"],
        "decision_threshold": decision_threshold,
        "cv_accuracy_at_decision_threshold": summary["cv"]["decision_threshold_accuracy"],
        "held_out_metrics": other_models[selected_name],
        "model_artifact_bytes": model_bytes,
        "parameters": summary["best_parameters"],
    }, indent=2))
    return summary


def test_rows_per_class(frame: pd.DataFrame) -> int:
    return TEST_ROWS_PER_CLASS


if __name__ == "__main__":
    train()
