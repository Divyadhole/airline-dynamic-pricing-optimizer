from airline_pricing.config import PricingConfig
from airline_pricing.data import generate_bookings, validate_bookings


def test_generator_is_reproducible_and_respects_capacity() -> None:
    config = PricingConfig()
    first = generate_bookings(config, flights=12)
    second = generate_bookings(config, flights=12)
    assert first.equals(second)
    validate_bookings(first, config)
    assert (first.groupby("flight_id")["bookings"].sum() <= config.capacity).all()


def test_generator_has_valid_price_and_booking_ranges() -> None:
    config = PricingConfig()
    frame = generate_bookings(config, flights=10)
    assert frame.price.between(config.min_price, config.max_price).all()
    assert (frame.bookings >= 0).all()
    assert (frame.remaining_seats >= 0).all()

