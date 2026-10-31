# Section 2.2: every number and where it is proven
Run each script from the repo root: `python scratch/<script>`. All use variant B (time-weighted cutoffs).

| In the text | Value | Proof |
|---|---|---|
| time steps | 43,110 | check_01_timesteps.py |
| hourly until 30 Sep 2025, then 15 min | 8,062 hourly + 35,048 quarter-hour | check_01_timesteps.py |
| 15-minute steps share of rows / of time | 81% / 52% | check_01_timesteps.py (last two lines) |
| shadow price x PTDF explains cross-zone price variation | 96.6% | check_02_constraint_to_zone.py |
| cutoff 1e-6 sits in a gap in the data | 65% of positive values <= 1e-6, median 1e-8 | check_03_binding_cutoff.py |
| 283 constraint items | 283 of 368 physical elements ever above 1e-6 | check_03_binding_cutoff.py, check_04_baskets_and_items.py |
| 24 zone-state items, each true 20% of time | min = max = 0.200 | check_04_baskets_and_items.py |
| 12 zones agree within 1 EUR/MWh | 0.5% of time (0.6% of steps) | check_04_baskets_and_items.py |
| taxes, tariffs, VAT excluded | statement, not a computation | report_notes.md |

## Data fix applied before these numbers (284 -> 283, 369 -> 368, 395 -> 394)
- One constraint (SVK Snitt 3, east to west) was stored under two names because of a text-encoding error (O and A with two dots). main.py now repairs this (fix_encoding); the processed files were repaired in place with scratch/apply_encoding_fix.py (originals: scratch/_backup_before_encoding_fix/). Proof that none is left: check_03 and check_04 now give 283 binding items and 368 physical constraints.
- Not re-run after the fix: everything in mothods/ and the section 3 rules, which were computed with 284 columns.

## Section 2.3: every number and where it is proven
| In the text | Value | Proof |
|---|---|---|
| positive shadow prices at most 1e-6; median | 65%; 1e-8 | check_03_binding_cutoff.py |
| rows between 1e-7 and 1e-3 | 0.2% | check_03_binding_cutoff.py (table A) |
| constraints binding per step, any cutoff 1e-7 to 1e-1; no cutoff | 6.4 to 6.6; 14.3 | check_05_cutoff_and_same_price.py |
| all constraints; physical; minimum-flow rules | 394; 368; 26 | check_02b_what_is_a_constraint.py |
| physical constraints that ever bind | 283 | check_03_binding_cutoff.py, check_05 |
| 12 zones within 1 EUR/MWh | 0.5% of time | check_05_cutoff_and_same_price.py |
| same-price pair: median; maximum | 8%; 57% (DK1-DK2) | check_05_cutoff_and_same_price.py |
| flow within 1 MW of its limit; by month | 99%; 93% to 100% (zero-limit rows excluded) | check_06_capacity.py (needs the raw folder) |
| Fingrid SE1-FI raises FI; East-SVK ties lower ten zones | +15.6; -18.8 | make_heatmap.py (table it prints) |
| the draft's old 48% capacity claim | not reproducible (the draft's own test gives 39%); replaced by the 99% above | check_06_capacity.py |

## Changes under variant B in other sections (from an A-vs-B comparison; the scripts were deleted, a backup zip was sent in the chat)
- candidate rules 1,063 -> 1,094; passing 101 -> 115; null mean 24 -> 25.6; null max 67 -> 66; z>=5: 41 -> 47; z>=10: 4 -> 4
- SVK Line 175 -> SE3 high: confidence 0.75 -> 0.72, lift 3.4 -> 3.6
- Sauda T3 -> DK1/DK2 low: lift about 4.8 -> about 4.4 to 4.5
- NOT yet redone under B: the DK1/DK2/NO1/NO2/NO5 bloc numbers and the figures. The A scripts and the B rules script are only in the backup zip now.
