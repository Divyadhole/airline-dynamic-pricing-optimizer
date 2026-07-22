"""Demand forecasting with a chronological holdout and a transparent naive baseline."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

from .config import PricingConfig


@dataclass
class ForecastArtifact:
    model: HistGradientBoostingRegressor
    feature_columns: list[str]
    route_levels: list[str]
    global_mean: float


def _design(frame: pd.DataFrame, config: PricingConfig, route_levels: list[str] | None = None) -> pd.DataFrame:
    numeric = frame.loc[:, list(config.model_features)].astype(float).copy()
    levels = route_levels or sorted(frame["route"].unique().tolist())
    for route in levels:
        numeric[f"route_{route}"] = (frame["route"] == route).astype(float)
    return numeric


def chronological_split(frame: pd.DataFrame, holdout_fraction: float = 0.22) -> tuple[pd.DataFrame, pd.DataFrame]:
    ordered_dates = np.sort(frame["departure_date"].unique())
    cut_index = max(1, int(len(ordered_dates) * (1 - holdout_fraction)))
    cutoff = ordered_dates[cut_index]
    train = frame[frame["departure_date"] < cutoff].copy()
    test = frame[frame["departure_date"] >= cutoff].copy()
    if train.empty or test.empty:
        raise ValueError("chronological split produced an empty partition")
    return train, test


def fit_forecaster(train: pd.DataFrame, config: PricingConfig = PricingConfig()) -> ForecastArtifact:
    routes = sorted(train["route"].unique().tolist())
    x_train = _design(train, config, routes)
    model = HistGradientBoostingRegressor(
        learning_rate=0.08, max_iter=180, max_leaf_nodes=16, l2_regularization=0.4,
        random_state=config.seed,
    )
    model.fit(x_train, train["bookings"].astype(float))
    return ForecastArtifact(model, x_train.columns.tolist(), routes, float(train["bookings"].mean()))


def predict_demand(artifact: ForecastArtifact, frame: pd.DataFrame, config: PricingConfig = PricingConfig()) -> np.ndarray:
    features = _design(frame, config, artifact.route_levels)
    features = features.reindex(columns=artifact.feature_columns, fill_value=0.0)
    return np.maximum(0.0, artifact.model.predict(features))


def evaluate_forecast(artifact: ForecastArtifact, test: pd.DataFrame, config: PricingConfig = PricingConfig()) -> dict[str, float]:
    actual = test["bookings"].to_numpy(dtype=float)
    predicted = predict_demand(artifact, test, config)
    naive = np.full_like(actual, artifact.global_mean)
    return {
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(mean_squared_error(actual, predicted) ** 0.5),
        "naive_mae": float(mean_absolute_error(actual, naive)),
        "naive_rmse": float(mean_squared_error(actual, naive) ** 0.5),
        "test_rows": float(len(test)),
    }

