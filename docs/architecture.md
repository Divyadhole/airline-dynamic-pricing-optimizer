# Architecture and evaluation notes

```text
synthetic booking generator → data constraints → chronological split
      → gradient-boosting demand model → persisted joblib artifact
      → bounded revenue optimizer → CLI / FastAPI / static dashboard
      → offline static-versus-dynamic policy replay and reports
```

Each row represents bookings for one flight at one point in its 45-day booking horizon. Features contain the displayed fare, days to departure, route demand coefficient, seasonality, weekend flag, remaining-capacity ratio, competitor price, and route indicator. The target is bookings in that period.

The model is a `HistGradientBoostingRegressor`, selected here for its compact dependency surface and ability to capture non-linear fare response. It is compared with a train-only global-mean baseline on a departure-date holdout. The optimizer scores every $5 candidate price, clamps expected demand by remaining seats, then chooses the greatest expected revenue. The curve function additionally enforces non-decreasing fares as departure approaches.

The simulator replays the first eight chronological holdout contexts for each held-out flight, preserving capacity state within each policy. This keeps evaluation bounded and repeatable. It is not causal evaluation: the source rows are synthetic and the model forecasts rather than observing counterfactual demand. Production use would require logged-policy correction, randomized experimentation, guardrails around price changes, and monitoring.

