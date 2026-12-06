"""Leakage-safe preprocessing for numeric water-quality measurements."""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_array, check_is_fitted


class WaterQualityFeatureEngineer(TransformerMixin, BaseEstimator):
    """Add two pH features while keeping the supplied numeric measurements."""

    def fit(self, X, y=None):
        values = check_array(X, ensure_2d=True, dtype=float)
        if values.shape[1] != 9:
            raise ValueError(f"Expected 9 source measurements, received {values.shape[1]}.")
        self.n_features_in_ = values.shape[1]
        self.feature_names_in_ = np.asarray(
            getattr(X, "columns", [f"x{i}" for i in range(values.shape[1])]),
            dtype=object,
        )
        return self

    def transform(self, X):
        check_is_fitted(self, ["n_features_in_", "feature_names_in_"])
        values = check_array(X, ensure_2d=True, dtype=float)
        if values.shape[1] != self.n_features_in_:
            raise ValueError(f"Expected 9 source measurements, received {values.shape[1]}.")
        ph = values[:, 0]
        ph_deviation = np.abs(ph - 7.0)
        ph_outside_range = ((ph < 6.5) | (ph > 8.5)).astype(float)
        return np.column_stack([values, ph_deviation, ph_outside_range])

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, ["feature_names_in_"])
        names = self.feature_names_in_ if input_features is None else np.asarray(input_features)
        return np.concatenate([
            names,
            np.asarray(["ph_deviation_from_7", "ph_outside_6_5_to_8_5"], dtype=object),
        ])


class QuantileClipper(TransformerMixin, BaseEstimator):
    """Clip numeric features to quantiles learned from the fit partition only."""

    def __init__(self, lower_quantile: float = 0.01, upper_quantile: float = 0.99):
        self.lower_quantile = lower_quantile
        self.upper_quantile = upper_quantile

    def fit(self, X, y=None):
        if not 0 <= self.lower_quantile < self.upper_quantile <= 1:
            raise ValueError("Quantiles must satisfy 0 <= lower < upper <= 1.")
        values = check_array(X, ensure_2d=True, dtype=float)
        self.lower_bounds_ = np.quantile(values, self.lower_quantile, axis=0)
        self.upper_bounds_ = np.quantile(values, self.upper_quantile, axis=0)
        self.n_features_in_ = values.shape[1]
        return self

    def transform(self, X):
        check_is_fitted(self, ["lower_bounds_", "upper_bounds_"])
        values = check_array(X, ensure_2d=True, dtype=float)
        if values.shape[1] != self.n_features_in_:
            raise ValueError(
                f"Expected {self.n_features_in_} features, received {values.shape[1]}."
            )
        return np.clip(values, self.lower_bounds_, self.upper_bounds_)

    def get_feature_names_out(self, input_features=None):
        if input_features is not None:
            return np.asarray(input_features, dtype=object)
        check_is_fitted(self, ["n_features_in_"])
        return np.asarray([f"x{i}" for i in range(self.n_features_in_)], dtype=object)
