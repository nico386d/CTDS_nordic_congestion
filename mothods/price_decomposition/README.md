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
- `zone_errors.csv`: time-weighted zone bias, MAE and RMSE. DK1 has RMSE 22.2 EUR/MWh. Every other zone shows the
  same RMSE of 2.02 (bias -0.40), and that is DK1's error shared out, not an error of those zones: the residuals sum to
  zero in every interval, so DK1's residual moves the common reference price and each of the other 11 zones takes
  -1/11 of it.
- `attribution.csv`: each named element's signed mean contribution and mean
  absolute contribution to every zone, with names, TSO and physical flag.
- `price_validation.png`, `price_attribution.png`: validation and contributor plots.

## Share of price differences explained

The report's 96.6% is an R-squared over interval-by-zone pairs: prices and reconstructed contributions are both taken
relative to their 12-zone average in each interval, and R-squared is 1 minus the squared reconstruction error divided by
the squared observed deviation, summed over all pairs **without duration weights**. Weighted by `duration_hours` it is
97.0%. Per zone (unweighted) DK1 is 76.7% (81.3% weighted) and the other 11 zones are between 99.0% and 99.8%. The
median per-interval RMSE is 0.18 EUR/MWh.

The script does not write this number. It is computed in the walkthrough notebook, section 1.4 (the cell after the
"Price reconstruction (Appendix A)" heading), from `decompose()` in this folder.

## Notes

Attribution averages use interval durations, not raw row counts. Contributions
from contingency rows of an element are summed within the interval before
taking absolute values. Inactive times contribute zero to the full-window mean.

The reference price is tied to the PTDF reference/slack, **not** a congestion-free
system price. Contributions depend on that reference. The observed prices help
fit the intercept; this is validation of an identity, not out-of-sample price
prediction. Residuals average to zero across zones in every interval by
construction. Persistent single-zone errors and large residuals are preserved
for investigation. No causal upgrade/capacity-removal counterfactual is claimed.
