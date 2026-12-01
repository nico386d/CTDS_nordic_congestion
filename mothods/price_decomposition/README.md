# Price decomposition and attribution

Run: `python mothods/price_decomposition/price_decomposition.py`.

For each zone and market interval:

```text
C(zone, time) = -sum(PTDF * shadowPrice)
reference_price(time) = mean_zones(observed_price - C)
reconstructed_price = reference_price + C
```

Every nonzero published shadow price is included, even allocation constraints,
negative values and the tiny numerical values excluded from physical binding
mining. All 12 zonal PTDFs are required. A free cross-sectional slope `beta1` is
also fitted as a sign/model diagnostic; it should be near +1. It is undefined
when constraint contributions do not vary across zones.

Outputs:

- `validation.csv`: estimated reference price, floating beta1 and reconstruction
  RMSE for every market interval.
- `zone_errors.csv`: time-weighted zone bias, MAE and RMSE.
- `attribution.csv`: each named element's signed mean contribution and mean
  absolute contribution to every zone, with names, TSO and physical flag.
- `price_validation.png`, `price_attribution.png`: validation and contributor plots.

Attribution averages use interval durations, not raw row counts. Contributions
from contingency rows of an element are summed within the interval before
taking absolute values. Inactive times contribute zero to the full-window mean.

The reference price is tied to the PTDF reference/slack, **not** a congestion-free
system price. Contributions depend on that reference. The observed prices help
fit the intercept; this is validation of an identity, not out-of-sample price
prediction. Residuals average to zero across zones in every interval by
construction. Persistent single-zone errors and large residuals are preserved
for investigation. No causal upgrade/capacity-removal counterfactual is claimed.
