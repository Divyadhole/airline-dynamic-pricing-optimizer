from dataclasses import dataclass


@dataclass(frozen=True)
class PricingConfig:
    seed: int = 20260722
    min_price: float = 95.0
    max_price: float = 620.0
    static_price: float = 245.0
    capacity: int = 180
    booking_horizon_days: int = 45
    price_grid_step: float = 5.0
    model_features: tuple[str, ...] = (
        "price", "days_to_departure", "route_demand", "seasonality",
        "weekend", "remaining_capacity_ratio", "competitor_price",
    )

