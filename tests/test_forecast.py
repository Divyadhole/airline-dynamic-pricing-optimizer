import numpy as np

from airline_pricing.data import generate_bookings
from airline_pricing.forecast import chronological_split, evaluate_forecast, fit_forecaster, predict_demand


def test_chronological_forecast_beats_naive_baseline() -> None:
    frame = generate_bookings()
    train, test = chronological_split(frame)
    assert train.departure_date.max() < test.departure_date.min()
    artifact = fit_forecaster(train)
    metrics = evaluate_forecast(artifact, test)
    assert metrics["mae"] < metrics["naive_mae"]
    values = predict_demand(artifact, test.head(6))
    assert values.shape == (6,)
    assert np.isfinite(values).all() and (values >= 0).all()

