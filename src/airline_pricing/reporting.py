"""Portable report charts generated from the committed deterministic metrics."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt


def write_charts(summary: dict[str, object], output_dir: str | Path) -> None:
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    forecast = summary["forecast"]
    policy = summary["policy"]
    curve = summary["monotonic_curve"]
    figure, axes = plt.subplots(1, 2, figsize=(10, 3.7))
    axes[0].bar(["Naive", "Gradient\nboosting"], [forecast["naive_mae"], forecast["mae"]], color=["#94a3b8", "#0f766e"])
    axes[0].set_ylabel("Holdout MAE (bookings)")
    axes[0].set_title("Demand forecast comparison")
    axes[1].bar(["Static", "Dynamic"], [policy["static_revenue"], policy["dynamic_revenue"]], color=["#94a3b8", "#0284c7"])
    axes[1].set_ylabel("Simulated revenue ($)")
    axes[1].set_title("Offline policy replay")
    figure.tight_layout()
    figure.savefig(directory / "model_and_policy_comparison.png", dpi=160)
    plt.close(figure)
    figure, axis = plt.subplots(figsize=(6.3, 3.5))
    axis.plot([point["days_to_departure"] for point in curve], [point["price"] for point in curve], marker="o", color="#0284c7")
    axis.invert_xaxis()
    axis.set_xlabel("Days to departure")
    axis.set_ylabel("Recommended price ($)")
    axis.set_title("Constraint-enforced booking curve")
    axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(directory / "monotonic_price_curve.png", dpi=160)
    plt.close(figure)

