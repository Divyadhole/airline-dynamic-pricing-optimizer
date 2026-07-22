"""End-to-end deterministic training, evaluation, policy simulation, and artifact saving."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd

from .config import PricingConfig
from .data import generate_bookings, validate_bookings
from .forecast import chronological_split, evaluate_forecast, fit_forecaster
from .optimizer import monotonic_price_curve, validate_monotonic_curve
from .reporting import write_charts
from .simulator import simulate_policy


def run_training(output_dir: str | Path, config: PricingConfig = PricingConfig()) -> dict[str, object]:
    output = Path(output_dir)
    artifact_dir = output / "artifacts"
    data_dir = output / "data"
    report_dir = output / "reports"
    for directory in (artifact_dir, data_dir, report_dir):
        directory.mkdir(parents=True, exist_ok=True)
    frame = generate_bookings(config)
    validate_bookings(frame, config)
    frame.to_csv(data_dir / "synthetic_bookings.csv", index=False)
    train, test = chronological_split(frame)
    artifact = fit_forecaster(train, config)
    forecast = evaluate_forecast(artifact, test, config)
    policy = simulate_policy(test, artifact, config)
    context = test.iloc[0].to_dict()
    context["remaining_seats"] = int(context["remaining_seats"])
    curve = monotonic_price_curve(context, artifact, config)
    validate_monotonic_curve(curve, config)
    joblib.dump({"artifact": artifact, "config": config}, artifact_dir / "pricing_model.joblib")
    summary: dict[str, object] = {
        "dataset": {"rows": int(len(frame)), "flights": int(frame.flight_id.nunique()), "seed": config.seed},
        "forecast": forecast, "policy": policy, "monotonic_curve": curve,
    }
    (report_dir / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    pd.DataFrame(curve).to_csv(report_dir / "example_price_curve.csv", index=False)
    write_charts(summary, report_dir)
    return summary


def load_model(path: str | Path) -> tuple[object, PricingConfig]:
    payload = joblib.load(path)
    return payload["artifact"], payload["config"]
