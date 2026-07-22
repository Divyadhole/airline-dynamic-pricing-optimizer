-- Example warehouse check for price, inventory, and booking-curve health.
SELECT
  route,
  days_to_departure,
  COUNT(*) AS observations,
  ROUND(AVG(price), 2) AS average_fare,
  ROUND(AVG(bookings), 3) AS average_bookings,
  ROUND(AVG(remaining_seats), 2) AS average_remaining_seats
FROM synthetic_bookings
GROUP BY route, days_to_departure
ORDER BY route, days_to_departure DESC;
