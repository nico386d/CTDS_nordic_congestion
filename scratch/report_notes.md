# Notes for the report

## Must state explicitly: what shadow prices are and are not
- A shadow price is the value of relaxing one grid constraint by 1 MW (EUR/MWh): it measures grid limits only.
- Zone prices are day-ahead wholesale prices. Taxes (e.g. a higher Danish energy tax), grid tariffs and VAT are not in them, and not in the shadow prices.
  Those are added on the retail bill, so they cannot explain price differences between zones in this data.
- Local conditions (wind, load, hydro) do affect zone prices, but only through the grid: they change flows, which changes which constraints bind.
- Fuel and carbon prices mostly move all zones together (price level), not the differences between zones.
- Evidence from our data: shadow price x PTDF explains 96.6% of cross-zone price variation (DK1 is the exception, unexplained so far).
- If retail prices or taxes are ever studied, that needs separate data (e.g. Eurostat household prices), not these files.
