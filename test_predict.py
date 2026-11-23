"""Checks for mothods/predict/predict.py, including the leakage guard."""
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from mothods.predict.predict import (MISSING, check_features, cut_hours, day_blocks, day_bootstrap, family_of, feature_sets,
                                     month_baseline, prepare, verdict)

INPUTS = Path(__file__).resolve().parent / "data/processed/inputs.csv"


def real_csv(path):
    return path.exists() and not path.read_text(encoding="utf-8", errors="ignore")[:100].startswith("version https://git-lfs")


class LeakageTests(unittest.TestCase):
    def test_forbidden_columns_are_refused(self):
        for column in ["shadowPrice", "sp_max", "flowFb", "flow_fb_SE4", "price_SE3", "load_SE3", "wind_SE3", "solar_DK1",
                       "reservoir_NO", "event_y1_market", "outage", "ptdf_SE4_SP", "load_fc_SE3_actual", "ram_ratio_x_price"]:
            with self.assertRaises(ValueError, msg=column):
                check_features(["load_fc_SE3", column])

    def test_allowed_columns_pass(self):
        allowed = ["load_fc_SE3", "wind_fc_NO2", "solar_fc_FI", "residual_fc_DK1", "reservoir_SE_lag7d", "hour_local", "weekday_local",
                   "month_local", "ram_ratio_SVK|Svk_SwePol(SE4>PL)", "ram_min_ratio_group_3", "wind_fc_DK1" + MISSING]
        self.assertEqual(check_features(allowed), allowed)

    @unittest.skipUnless(real_csv(INPUTS), "inputs.csv is not present (run git lfs pull)")
    def test_every_column_of_inputs_csv_is_allowed(self):
        columns = pd.read_csv(INPUTS, nrows=0, index_col="timestamp").columns.tolist()
        check_features(columns)
        sets = feature_sets(columns, "3", ["SVK|Svk_SwePol(SE4>PL)"])
        self.assertTrue(set(sets["A"]) < set(sets["B"]))
        self.assertFalse(any(family_of(column) == "RAM" for column in sets["A"]))
        self.assertIn("ram_min_ratio_group_3", sets["B"])


class PreparationTests(unittest.TestCase):
    def test_year_one_decides_dropping_filling_and_indicators(self):
        train = pd.DataFrame({"load_fc_SE3": [1., np.nan, 3., 5.], "ram_ratio_a": [np.nan, np.nan, 1., 1.], "ram_ratio_b": [1., 2., 3., np.nan],
                              "hour_local": [0., 1., 2., 3.]})
        test = pd.DataFrame({"load_fc_SE3": [np.nan, 100.], "ram_ratio_a": [9., 9.], "ram_ratio_b": [np.nan, 4.], "hour_local": [np.nan, 5.]})
        train_x, test_x, notes = prepare(train, test, list(train.columns), max_ram_missing=.3)
        self.assertEqual(notes["dropped"], ["ram_ratio_a"])  # 50% missing in year 1; forecasts are never dropped.
        self.assertEqual(test_x.loc[0, "load_fc_SE3"], 3.)  # The year 1 median, untouched by year 2's 100.
        self.assertEqual(test_x.loc[0, "load_fc_SE3" + MISSING], 1.)
        self.assertEqual(test_x.loc[0, "ram_ratio_b"], 2.)
        self.assertEqual(test_x.loc[0, "hour_local"], 1.5)  # Year 2 gap with no year 1 gap: filled, no indicator.
        self.assertNotIn("hour_local" + MISSING, test_x.columns)
        self.assertEqual(list(train_x.columns), list(test_x.columns))

    def test_month_baseline_uses_year_one_rates(self):
        p = month_baseline(pd.Series([1, 1, 2, 2]), pd.Series([1, 0, 0, 0]), pd.Series([1, 2, 7]))
        self.assertEqual(p.tolist(), [.5, 0., .25])  # Month 7 is absent in year 1, so the overall rate.

    def test_capacity_cut_hours(self):
        ram = pd.Series([.05, .5, np.nan, .5])
        outage = pd.Series([0., 0., 0., 1.])
        self.assertEqual(cut_hours(ram, outage).tolist(), [True, False, False, True])  # Missing RAM is not a cut.

    def test_day_bootstrap_resamples_whole_days(self):
        index = pd.date_range("2026-01-01", periods=96, freq="h", tz="UTC")
        blocks = day_blocks(index)
        self.assertEqual([len(block) for block in blocks], [24] * 4)
        y = np.tile([0] * 20 + [1] * 4, 4)
        perfect = day_bootstrap(y, y.astype(float), blocks, n=20)
        self.assertEqual(perfect[:4], [1., 1., 1., 1.])
        self.assertEqual(day_bootstrap(y, y.astype(float), blocks, n=20), perfect)  # The seed makes it repeatable.

    def test_verdict_needs_to_beat_the_shuffled_labels(self):
        row = lambda roc, low, high, p95: pd.Series({"roc_auc": roc, "roc_low": low, "roc_high": high, "null_p95": p95})
        self.assertEqual(verdict(row(.8, .72, .86, .6)), "predictable")
        self.assertEqual(verdict(row(.8, .6, .9, .6)), "weakly predictable")
        self.assertEqual(verdict(row(.8, .72, .86, .85)), "not predictable")  # A good score that chance also reaches.
        self.assertIn("below chance", verdict(row(.34, .29, .41, .6)))

    def test_families(self):
        self.assertEqual(family_of("wind_fc_NO2" + MISSING), "wind")
        self.assertEqual(family_of("ram_min_ratio_group_42"), "RAM")
        self.assertEqual(family_of("reservoir_SE_lag7d"), "reservoirs")
        self.assertIsNone(family_of("reservoir_SE"))


if __name__ == "__main__":
    unittest.main()
