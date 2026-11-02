# Processed prices

`processed/prices.csv` contains UTC timestamps and day-ahead prices in EUR/MWh
for 12 Nordic price zones. The [Week 6 notebook](../methods/week%206/clustering.ipynb)
uses these prices for clustering.

The file begins with one row per hour and later has four rows per hour. The
notebook averages prices within each hour so both periods have the same weight.
It then clusters hours using only the mean price across zones and the difference
between the highest and lowest zone price.

The notebook then joins `processed/intervals.csv` to compare unusual price hours
with recorded binding-element counts and shadow-price coverage. The clustering
itself still uses prices only. `environment.csv` and `binding_matrix.csv` are
not inputs to this notebook.
