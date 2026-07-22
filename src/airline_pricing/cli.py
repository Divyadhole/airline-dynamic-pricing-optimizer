from __future__ import annotations

import argparse
import json
from pathlib import Path

from .optimizer import recommend_price
from .training import load_model, run_training


def main() -> None:
    parser = argparse.ArgumentParser(description="Train or query the airline pricing optimizer")
    subparsers = parser.add_subparsers(dest="command", required=True)
    train = subparsers.add_parser("train", help="Generate data, train, and write artifacts")
    train.add_argument("--output-dir", default=".")
    recommend = subparsers.add_parser("recommend", help="Return a constrained price recommendation")
    recommend.add_argument("--model", default="artifacts/pricing_model.joblib")
    recommend.add_argument("--route", default="PHX-LAX")
    recommend.add_argument("--days-to-departure", type=int, default=7)
    recommend.add_argument("--remaining-seats", type=int, default=76)
    recommend.add_argument("--route-demand", type=float, default=1.08)
    recommend.add_argument("--seasonality", type=float, default=1.05)
    recommend.add_argument("--weekend", type=int, default=1)
    recommend.add_argument("--competitor-price", type=float, default=292.0)
    args = parser.parse_args()
    if args.command == "train":
        print(json.dumps(run_training(args.output_dir), indent=2))
        return
    artifact, config = load_model(Path(args.model))
    result = recommend_price({
        "route": args.route, "price": config.static_price,
        "days_to_departure": args.days_to_departure, "remaining_seats": args.remaining_seats,
        "route_demand": args.route_demand, "seasonality": args.seasonality, "weekend": args.weekend,
        "remaining_capacity_ratio": args.remaining_seats / config.capacity,
        "competitor_price": args.competitor_price,
    }, artifact, config)
    print(json.dumps(result.__dict__, indent=2))


if __name__ == "__main__":
    main()

