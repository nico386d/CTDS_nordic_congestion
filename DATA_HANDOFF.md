# New data: quick handoff

Put these files in the same paths under the nordic_congestion project:

- **data/entsoe/load_forecast/{zone}.csv** - day-ahead total load forecast in MW.
- **data/entsoe/wind_solar_forecast/{zone}.csv** - day-ahead solar, offshore wind, and onshore wind forecasts in MW.
- **data/jao/branch_ram.csv** - all JAO BRANCH records with RAM (MW) and shadow price, including non-binding rows.

The forecast folders each contain one CSV for the 12 Nordic zones. Data covers 30 October 2024 through 30 September 2026; timestamps are UTC. Only the final zone CSVs are needed for analysis, not the _chunks download cache.

**Gaps:** Forecasts mix hourly and 15-minute data. Swedish load misses 24 hours; Swedish wind/solar misses 144 hours; Danish wind/solar misses 66 to 72 hours. Some wind/solar cells are blank, especially NO2 offshore wind. JAO RAM values are present, but many shadow-price and substation-name cells are blank. A blank shadow price is not a measured zero.

The data folders are ignored by Git, so copy these CSVs separately. The JAO RAM file is about 6.4 GiB.
