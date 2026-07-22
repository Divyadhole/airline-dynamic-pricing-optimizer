"""Typed FastAPI surface for saved-model pricing recommendations."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .optimizer import recommend_price
from .training import load_model


class PricingRequest(BaseModel):
    route: str = Field(examples=["PHX-LAX"])
    days_to_departure: int = Field(ge=1, le=45)
    route_demand: float = Field(gt=0, le=2)
    seasonality: float = Field(gt=0, le=2)
    weekend: int = Field(ge=0, le=1)
    remaining_seats: int = Field(ge=0, le=180)
    competitor_price: float = Field(ge=95, le=620)


class PricingResponse(BaseModel):
    recommended_price: float
    expected_bookings: float
    expected_revenue: float
    capacity_limited: bool


def create_app(model_path: str | Path = "artifacts/pricing_model.joblib") -> FastAPI:
    app = FastAPI(title="Airline Dynamic Pricing Optimizer", version="1.0.0")

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/v1/recommendations", response_model=PricingResponse)
    def recommendation(request: PricingRequest) -> PricingResponse:
        try:
            artifact, config = load_model(model_path)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail="model artifact is not available") from exc
        context = request.model_dump()
        context["price"] = config.static_price
        context["remaining_capacity_ratio"] = request.remaining_seats / config.capacity
        result = recommend_price(context, artifact, config)
        return PricingResponse(**result.__dict__)

    return app


app = create_app()

