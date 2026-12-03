# Forest B: sensitivity to the minimum leaf size (step 7)

*Sensitivity check only. Step 7 is frozen and its reported results use 20 hours per leaf.* Forest B refitted for
each group with a minimum leaf size of 5, 10, 20 and 50 hours, everything else as in `mothods/predict/predict.py`
(500 trees, balanced class weights, seed 42, year 1 to fit, year 2 to test). Year 2 ROC-AUC with 95% intervals from
200 resamples of whole weeks. The 20-hour column reproduces the saved results exactly.

| Group | Leaf 5 | Leaf 10 | Leaf 20 (reported) | Leaf 50 | Largest move from leaf 20 | Leaf 20 interval width | Month only | Headline verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 · Konti-Skan SE3→DK1 (13 elements) | 0.42 (0.34–0.53) | 0.43 (0.36–0.53) | 0.40 (0.33–0.53) | 0.41 (0.32–0.54) | +0.025 (leaf 10) | 0.193 | 0.39 | not predictable |
| 2 · North Swedish AC lines (12) | 0.66 (0.53–0.80) | 0.65 (0.53–0.80) | 0.65 (0.53–0.80) | 0.65 (0.52–0.79) | +0.009 (leaf 5) | 0.264 | 0.37 | not predictable |
| 3 · SwePol SE4→PL (8) | 0.42 (0.31–0.57) | 0.42 (0.30–0.57) | 0.42 (0.29–0.58) | 0.43 (0.30–0.59) | -0.004 (leaf 10) | 0.287 | 0.55 | not predictable |
| 4 · DK1→NL, SE4→DE/LT (9) | 0.82 (0.66–0.88) | 0.83 (0.69–0.89) | 0.83 (0.69–0.89) | 0.82 (0.67–0.89) | -0.010 (leaf 50) | 0.196 | 0.74 | seasonal only |
| 5 · NO1–SE3 corridor (7) | 0.72 (0.66–0.77) | 0.74 (0.68–0.79) | 0.75 (0.69–0.80) | 0.77 (0.72–0.82) | -0.032 (leaf 5) | 0.112 | 0.75 | seasonal only |
| 6 · DK1/DK2→DE (5) | 0.71 (0.62–0.81) | 0.72 (0.61–0.83) | 0.72 (0.60–0.84) | 0.71 (0.59–0.84) | -0.013 (leaf 5) | 0.238 | 0.66 | not predictable |
| 16 · SE4→DK2 import ties | 0.82 (0.78–0.86) | 0.80 (0.76–0.84) | 0.77 (0.73–0.82) | 0.75 (0.70–0.80) | +0.046 (leaf 5) | 0.092 | 0.26 | not predictable |
| 21 · Finland → Estonia export (EstLink) | 0.80 (0.72–0.86) | 0.81 (0.73–0.87) | 0.82 (0.75–0.88) | 0.84 (0.78–0.89) | -0.026 (leaf 5) | 0.131 | 0.50 | predictable |
| 23 · SE1→FI border | 0.85 (0.72–0.92) | 0.85 (0.69–0.92) | 0.85 (0.68–0.92) | 0.86 (0.65–0.93) | -0.003 (leaf 10) | 0.244 | 0.73 | seasonal only |
| 37 · Line UL24 inside SE1 | 0.59 (0.46–0.77) | 0.61 (0.45–0.80) | 0.63 (0.48–0.82) | 0.66 (0.51–0.83) | -0.040 (leaf 5) | 0.349 | 0.39 | not predictable |
| 42 · Snitt 3, inside SE3 | 0.77 (0.73–0.82) | 0.77 (0.72–0.82) | 0.78 (0.74–0.82) | 0.76 (0.71–0.81) | -0.020 (leaf 50) | 0.088 | 0.37 | predictable |

**No group's score moves by more than the width of its leaf-20 interval.**

- Finland → Estonia export (EstLink): lower end of the forest's interval against month-only (0.50): leaf 5 0.72, leaf 10 0.73, leaf 20 0.75, leaf 50 0.78 — clearly above at every leaf size.
- Snitt 3, inside SE3: lower end of the forest's interval against month-only (0.37): leaf 5 0.73, leaf 10 0.72, leaf 20 0.74, leaf 50 0.71 — clearly above at every leaf size.

Only the month-only half of the verdict is rechecked here. The week-shuffle chance test was not rerun for the
other leaf sizes (200 shuffles per group and leaf size).
