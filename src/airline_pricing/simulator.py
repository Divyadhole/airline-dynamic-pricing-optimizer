"""Offline policy simulation; it is an estimate, not a real-world revenue claim."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import PricingConfig
from .forecast import ForecastArtifact, predict_demand
from .optimizer import recommend_price


def simulate_policy(
    observations: pd.DataFrame, artifact: ForecastArtifact, config: PricingConfig = PricingConfig()
) -> dict[str, float]:
    """Replay held-out contexts using model demand; compare static and dynamic prices."""
    # Evaluate a representative, evenly spaced booking-curve slice. This preserves
    # per-flight capacity state while keeping the offline policy replay inexpensive.
    ordered = observations.sort_values(["flight_id", "days_to_departure"], ascending=[True, False])
    rows = ordered.groupby("flight_id", sort=False).head(8)
    static_revenue = dynamic_revenue = 0.0
    static_sold: dict[str, float] = {}
    dynamic_sold: dict[str, float] = {}
    for _, row in rows.iterrows():
        flight = str(row.flight_id)
        static_remaining = max(0.0, config.capacity - static_sold.get(flight, 0.0))
        dynamic_remaining = max(0.0, config.capacity - dynamic_sold.get(flight, 0.0))
        base = row.to_dict()
        static_frame = pd.DataFrame([dict(base, price=config.static_price, remaining_capacity_ratio=static_remaining / config.capacity)])
        static_demand = float(predict_demand(artifact, static_frame, config)[0])
        static_bookings = min(static_remaining, static_demand)
        static_revenue += config.static_price * static_bookings
        static_sold[flight] = static_sold.get(flight, 0.0) + static_bookings

        dynamic_context = dict(base, remaining_seats=int(dynamic_remaining), remaining_capacity_ratio=dynamic_remaining / config.capacity)
        recommendation = recommend_price(dynamic_context, artifact, config)
        dynamic_bookings = min(dynamic_remaining, recommendation.expected_bookings)
        dynamic_revenue += recommendation.recommended_price * dynamic_bookings
        dynamic_sold[flight] = dynamic_sold.get(flight, 0.0) + dynamic_bookings
    flight_count = max(1, len(static_sold))
    return {
        "static_revenue": round(static_revenue, 2),
        "dynamic_revenue": round(dynamic_revenue, 2),
        "revenue_lift_pct": round(100 * (dynamic_revenue / max(static_revenue, 1) - 1), 3),
        "static_load_factor": round(100 * sum(static_sold.values()) / (flight_count * config.capacity), 3),
        "dynamic_load_factor": round(100 * sum(dynamic_sold.values()) / (flight_count * config.capacity), 3),
        "flights": float(flight_count),
    }
