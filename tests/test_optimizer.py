import pytest

from airline_pricing.config import PricingConfig
from airline_pricing.data import generate_bookings
from airline_pricing.forecast import chronological_split, fit_forecaster
from airline_pricing.optimizer import monotonic_price_curve, recommend_price, validate_monotonic_curve


@pytest.fixture(scope="module")
def fitted():
    frame = generate_bookings()
    train, test = chronological_split(frame)
    return fit_forecaster(train), test.iloc[0].to_dict()


def test_recommendation_respects_bounds_and_capacity(fitted) -> None:
    artifact, context = fitted
    context["remaining_seats"] = 4
    result = recommend_price(context, artifact)
    assert PricingConfig().min_price <= result.recommended_price <= PricingConfig().max_price
    assert 0 <= result.expected_bookings <= 4


def test_monotonic_curve_is_enforced(fitted) -> None:
    artifact, context = fitted
    context["remaining_seats"] = int(context["remaining_seats"])
    curve = monotonic_price_curve(context, artifact)
    validate_monotonic_curve(curve)
    assert [point["price"] for point in curve] == sorted(point["price"] for point in curve)

