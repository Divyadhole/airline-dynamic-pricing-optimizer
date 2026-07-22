# Data dictionary

| Field | Meaning |
| --- | --- |
| `flight_id` | Deterministic synthetic flight identifier |
| `departure_date` | Date used for the leakage-safe split |
| `route` | Route label from the six-route fixture |
| `price` | Displayed fare, always within configured bounds |
| `days_to_departure` | Booking horizon position, 45 through 1 |
| `route_demand` | Route-level synthetic demand multiplier |
| `seasonality` | Departure-date demand factor |
| `weekend` | Departure falls Friday–Sunday indicator |
| `remaining_capacity_ratio` | Seats remaining before this period divided by capacity |
| `competitor_price` | Synthetic market-price context |
| `bookings` | Target: seats booked in the period |
| `remaining_seats` | Seats left after the period |

No personal, payment, passenger, or real-world operational data is included.

