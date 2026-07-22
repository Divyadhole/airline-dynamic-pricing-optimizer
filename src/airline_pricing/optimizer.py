"""Bounded price optimization and booking-curve monotonicity checks."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import PricingConfig
from .forecast import ForecastArtifact, predict_demand


@dataclass(frozen=True)
class PriceRecommendation:
    recommended_price: float
    expected_bookings: float
    expected_revenue: float
    capacity_limited: bool


def recommend_price(
    context: dict[str, object], artifact: ForecastArtifact, config: PricingConfig = PricingConfig()
) -> PriceRecommendation:
    """Select expected-revenue-maximizing price under bounds and available seats."""
    remaining = int(context["remaining_seats"])
    if remaining < 0 or remaining > config.capacity:
        raise ValueError("remaining_seats must be within [0, capacity]")
    grid = np.arange(config.min_price, config.max_price + config.price_grid_step, config.price_grid_step)
    candidates = pd.DataFrame([dict(context, price=float(price)) for price in grid])
    demand = predict_demand(artifact, candidates, config)
    bookings = np.minimum(demand, remaining)
    revenue = grid * bookings
    index = int(np.argmax(revenue))
    return PriceRecommendation(
        recommended_price=round(float(grid[index]), 2),
        expected_bookings=round(float(bookings[index]), 3),
        expected_revenue=round(float(revenue[index]), 2),
        capacity_limited=bool(demand[index] > remaining),
    )


def monotonic_price_curve(
    base_context: dict[str, object], artifact: ForecastArtifact, config: PricingConfig = PricingConfig()
) -> list[dict[str, float]]:
    """Create a curve where prices never decrease as departure approaches."""
    dtds = [45, 30, 21, 14, 7, 3, 1]
    curve: list[dict[str, float]] = []
    floor = config.min_price
    for dtd in dtds:
        context = dict(base_context, days_to_departure=dtd)
        result = recommend_price(context, artifact, config)
        price = max(floor, result.recommended_price)
        price = min(config.max_price, price)
        floor = price
        curve.append({"days_to_departure": float(dtd), "price": float(price)})
    return curve


def validate_monotonic_curve(curve: list[dict[str, float]], config: PricingConfig = PricingConfig()) -> None:
    prices = [entry["price"] for entry in curve]
    if prices != sorted(prices):
        raise ValueError("price curve must not decrease as departure approaches")
    if not all(config.min_price <= price <= config.max_price for price in prices):
        raise ValueError("curve violates price bounds")

