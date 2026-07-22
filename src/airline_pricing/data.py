"""Deterministic synthetic booking-curve data with explicit business constraints."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import PricingConfig

ROUTES = {
    "PHX-LAX": 1.08,
    "PHX-DEN": 0.94,
    "PHX-SEA": 1.02,
    "PHX-ORD": 0.91,
    "PHX-DFW": 1.00,
    "PHX-SFO": 1.12,
}


def generate_bookings(config: PricingConfig = PricingConfig(), flights: int = 156) -> pd.DataFrame:
    """Generate one booking observation per flight and days-to-departure period."""
    rng = np.random.default_rng(config.seed)
    records: list[dict[str, object]] = []
    start = pd.Timestamp("2025-01-06")
    route_names = list(ROUTES)
    for flight_id in range(flights):
        route = route_names[flight_id % len(route_names)]
        route_demand = ROUTES[route]
        departure = start + pd.Timedelta(days=flight_id * 2)
        weekend = int(departure.dayofweek >= 4)
        seasonality = 1.0 + 0.14 * np.sin(2 * np.pi * departure.dayofyear / 365) + 0.06 * weekend
        capacity = config.capacity
        sold = int(rng.integers(4, 23))
        for dtd in range(config.booking_horizon_days, 0, -1):
            remaining_ratio = (capacity - sold) / capacity
            competitor_price = 220 + 1.8 * (config.booking_horizon_days - dtd) + 18 * route_demand
            price = np.clip(
                competitor_price + 20 * (1 - remaining_ratio) + rng.normal(0, 22),
                config.min_price,
                config.max_price,
            )
            booking_curve = 0.32 + 0.68 * (1 - dtd / config.booking_horizon_days)
            latent = 5.8 * route_demand * seasonality * booking_curve * (1.30 - price / 900)
            demand = max(0, int(rng.poisson(max(0.05, latent))))
            bookings = min(demand, capacity - sold)
            sold += bookings
            records.append({
                "flight_id": f"F{flight_id:04d}", "departure_date": departure,
                "route": route, "price": round(float(price), 2), "days_to_departure": dtd,
                "route_demand": route_demand, "seasonality": round(float(seasonality), 4),
                "weekend": weekend, "remaining_capacity_ratio": round(remaining_ratio, 4),
                "competitor_price": round(float(competitor_price), 2), "bookings": bookings,
                "remaining_seats": capacity - sold,
            })
    return pd.DataFrame.from_records(records)


def validate_bookings(frame: pd.DataFrame, config: PricingConfig = PricingConfig()) -> None:
    required = {"flight_id", "departure_date", "route", "price", "days_to_departure", "bookings", "remaining_seats"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"missing required columns: {sorted(missing)}")
    if frame.empty or frame.isna().any().any():
        raise ValueError("booking data must be non-empty and null-free")
    if not frame["price"].between(config.min_price, config.max_price).all():
        raise ValueError("prices fall outside configured bounds")
    if (frame["bookings"] < 0).any() or (frame["remaining_seats"] < 0).any():
        raise ValueError("seat quantities cannot be negative")
    sold = frame.groupby("flight_id", sort=False)["bookings"].sum()
    if (sold > config.capacity).any():
        raise ValueError("capacity exceeded")


def write_sample(path: str | Path, config: PricingConfig = PricingConfig()) -> pd.DataFrame:
    frame = generate_bookings(config)
    validate_bookings(frame, config)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(destination, index=False)
    return frame

