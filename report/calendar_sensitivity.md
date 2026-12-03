# Forest B with four versions of the calendar inputs (sensitivity check)

*Step 7 is frozen; its reported results and verdicts don't change.* Forest B fitted for every group exactly as `mothods/predict/predict.py` does (500 trees, at least 20 hours per leaf, balanced class weights, seed 42; year 1 to fit, year 2 to test, capacity-cut hours removed), in four cases that differ only in their calendar inputs. Forest B takes hour of day and day of week as plain numbers, so month is added the same way (1–12, Swedish local time). Case A reproduced the saved year 2 score, interval and number of inputs for all 11 groups. Intervals: 95%, from 200 resamples of whole weeks of year 2.

- **A, base case (reported):** hour of day and day of week
- **B:** base case with month added
- **C:** base case without hour of day (day of week kept)
- **D:** base case without hour of day or day of week (no calendar inputs)

| Bottleneck | A: base (reported) | B: with month | C: without hour | D: no calendar | B − A | C − A | D − A | Month only |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| SE1 → Finland border | 0.85 (0.68–0.92) | 0.85 (0.66–0.92) | 0.85 (0.66–0.92) | 0.85 (0.66–0.92) | -0.002 | -0.005 | -0.005 | 0.73 |
| DK1 → NL, SE4 → DE/LT cables (10 elements) | 0.83 (0.69–0.89) | 0.83 (0.67–0.89) | 0.83 (0.68–0.89) | 0.83 (0.68–0.89) | -0.002 | +0.001 | +0.001 | 0.74 |
| Finland → Estonia export (EstLink) | 0.82 (0.75–0.88) | 0.83 (0.76–0.88) | 0.81 (0.74–0.88) | 0.81 (0.74–0.87) | +0.001 | -0.010 | -0.016 | 0.50 |
| Snitt 3, inside SE3 | 0.78 (0.74–0.82) | 0.77 (0.73–0.82) | 0.77 (0.73–0.82) | 0.78 (0.73–0.82) | -0.006 | -0.007 | -0.002 | 0.37 |
| NO1–SE3 corridor (9 elements) | 0.75 (0.69–0.80) | 0.76 (0.70–0.81) | 0.74 (0.68–0.79) | 0.75 (0.69–0.80) | +0.006 | -0.014 | 0.000 | 0.75 |
| Denmark → Germany export ties (6 elements) | 0.72 (0.60–0.84) | 0.72 (0.61–0.83) | 0.71 (0.58–0.84) | 0.73 (0.62–0.85) | -0.001 | -0.010 | +0.009 | 0.66 |
| Øresund import ties, SE4 → DK2 | 0.77 (0.73–0.82) | 0.78 (0.74–0.83) | 0.78 (0.74–0.82) | 0.78 (0.73–0.82) | +0.006 | +0.009 | +0.009 | 0.26 |
| Line UL24, inside SE1 | 0.63 (0.48–0.82) | 0.63 (0.47–0.82) | 0.65 (0.53–0.82) | 0.61 (0.45–0.82) | -0.006 | +0.015 | -0.025 | 0.39 |
| North Swedish AC lines (12 elements) | 0.65 (0.53–0.80) | 0.66 (0.53–0.81) | 0.66 (0.53–0.80) | 0.65 (0.52–0.79) | +0.011 | +0.006 | -0.003 | 0.37 |
| Konti-Skan group, SE3 → DK1 (15 elements) | 0.40 (0.33–0.53) | 0.43 (0.36–0.53) | 0.41 (0.34–0.53) | 0.42 (0.35–0.52) | +0.027 | +0.010 | +0.020 | 0.39 |
| SwePol group, SE4 → Poland (11 elements) | 0.42 (0.29–0.58) | 0.43 (0.30–0.58) | 0.42 (0.30–0.58) | 0.42 (0.29–0.58) | +0.002 | +0.001 | -0.002 | 0.55 |

## Summary

- **B, with month added:** rose by more than 0.02 in 1 group, fell by more than 0.02 in 0 groups, stayed within ±0.02 in 10 groups. Rose: Konti-Skan group, SE3 → DK1 (15 elements) (+0.027). Largest change among the rest: 0.011.
- **C, without hour of day:** rose by more than 0.02 in 0 groups, fell by more than 0.02 in 0 groups, stayed within ±0.02 in 11 groups. Largest change among the rest: 0.015.
- **D, without hour of day or day of week:** rose by more than 0.02 in 1 group, fell by more than 0.02 in 1 group, stayed within ±0.02 in 9 groups. Rose: Konti-Skan group, SE3 → DK1 (15 elements) (+0.020). Fell: Line UL24, inside SE1 (-0.025). Largest change among the rest: 0.016.
- **Drops from adding month, against the month-only score:** no group fell by more than 0.02, so there are no drops to concentrate. Smaller falls: 2 of the 5 groups below 0.5 and 3 of the 6 at 0.5 or above. Mean change: +0.006 below 0.5, +0.001 at 0.5 or above.
- **Crossing the week-shuffle 95th percentile** (indicative only: the shuffled forests were trained with the base inputs, so they are not the right chance level for cases B, C and D; and the verdicts use p-values corrected across the 11 groups, not this single-group threshold): 3 crossings.
  - Øresund import ties, SE4 → DK2, case B: 0.779 is above the 95th percentile (0.775); the base case (0.773) is below.
  - Øresund import ties, SE4 → DK2, case C: 0.782 is above the 95th percentile (0.775); the base case (0.773) is below.
  - Øresund import ties, SE4 → DK2, case D: 0.782 is above the 95th percentile (0.775); the base case (0.773) is below.

Month enters as a number, so the forest can split it into ranges but treats December and January as far apart, as it treats 23:00 and 00:00 for hour of day. Year 1 covers only two days of October (30–31 Oct 2024).
