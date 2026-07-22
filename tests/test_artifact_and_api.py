from pathlib import Path

from fastapi.testclient import TestClient

from airline_pricing.api import create_app
from airline_pricing.training import load_model


ROOT = Path(__file__).resolve().parents[1]


def test_saved_artifact_reloads() -> None:
    artifact, config = load_model(ROOT / "artifacts/pricing_model.joblib")
    assert artifact.feature_columns
    assert config.capacity == 180


def test_api_health_and_recommendation_contract() -> None:
    client = TestClient(create_app(ROOT / "artifacts/pricing_model.joblib"))
    assert client.get("/health").json() == {"status": "ok"}
    response = client.post("/v1/recommendations", json={
        "route": "PHX-LAX", "days_to_departure": 7, "route_demand": 1.08,
        "seasonality": 1.05, "weekend": 1, "remaining_seats": 76, "competitor_price": 292,
    })
    assert response.status_code == 200
    assert response.json()["recommended_price"] >= 95
    assert client.post("/v1/recommendations", json={"route": "PHX-LAX"}).status_code == 422

