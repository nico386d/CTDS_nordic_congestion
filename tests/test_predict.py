"""Checks for mothods/predict/predict.py, including the leakage guard."""
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from mothods.predict.predict import (MISSING, benjamini_hochberg, block_bootstrap, calendar_dummies, chance_test, check_features,
                                     cut_hours, element_labels, family_of, feature_sets, fit_logistic, group_ram_columns, is_reversed,
                                     judge, month_baseline, most_frequent_element, prepare, verdict, verdict_v1, week_blocks,
                                     week_shuffle)

INPUTS = Path(__file__).resolve().parent.parent / "data/processed/inputs.csv"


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

    def test_month_is_left_out_of_both_feature_sets(self):
        columns = ["load_fc_SE3", "hour_local", "weekday_local", "month_local", "ram_ratio_a", "ram_ratio_b", "ram_min_ratio_group_3"]
        sets = feature_sets(columns, group_ram_columns("3", ["a"]))
        self.assertEqual(sets["A"], ["load_fc_SE3", "hour_local", "weekday_local"])
        self.assertEqual(sets["B"], sets["A"] + ["ram_min_ratio_group_3", "ram_ratio_a"])  # Only the group's own RAM columns.

    @unittest.skipUnless(real_csv(INPUTS), "inputs.csv is not present (run git lfs pull)")
    def test_every_column_of_inputs_csv_is_allowed(self):
        columns = pd.read_csv(INPUTS, nrows=0, index_col="timestamp").columns.tolist()
        check_features(columns)
        sets = feature_sets(columns, group_ram_columns("3", ["SVK|Svk_SwePol(SE4>PL)"]))
        self.assertTrue(set(sets["A"]) < set(sets["B"]))
        self.assertFalse(any(family_of(column) == "RAM" for column in sets["A"]))
        self.assertIn("ram_min_ratio_group_3", sets["B"])
        self.assertNotIn("month_local", sets["B"])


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

    def test_capacity_cut_needs_an_outage_or_low_zero_ptdf_ram(self):
        outage = pd.Series([0., 0., 0., 1., 0.])
        zero_ptdf = pd.DataFrame({"ram_ratio_hvdc1": [.05, .5, np.nan, .5, .5], "ram_ratio_hvdc2": [.5, .5, .5, .5, .09]})
        self.assertEqual(cut_hours(outage, zero_ptdf).tolist(), [True, False, False, True, True])  # Missing RAM is not a cut.
        no_zero_ptdf = zero_ptdf.iloc[:, :0]  # A group without zero-PTDF elements: only outage flags cut.
        self.assertEqual(cut_hours(outage, no_zero_ptdf).tolist(), [False, False, False, True, False])


class LogisticTests(unittest.TestCase):
    def test_hour_and_weekday_become_categories(self):
        x = pd.DataFrame({"load_fc_SE3": [1., 2.], "hour_local": [0., 23.], "weekday_local": [6., 0.]})
        dummies = calendar_dummies(x)
        self.assertEqual(dummies.shape, (2, 31))
        self.assertEqual(dummies.loc[0, "hour_local=0"], 1.)
        self.assertEqual(dummies.loc[1, "hour_local=23"], 1.)
        self.assertEqual(dummies.loc[0, "weekday_local=6"], 1.)
        self.assertEqual(dummies.sum(axis=1).tolist(), [2., 2.])  # One hour and one weekday per row.

    def test_logistic_learns_a_middle_of_the_day_effect(self):
        # Events only at hours 10-13: a straight line in hour can't capture this; categories can.
        hours = np.tile(np.arange(24), 40)
        x = pd.DataFrame({"load_fc_SE3": np.random.default_rng(0).normal(size=len(hours)), "hour_local": hours.astype(float),
                          "weekday_local": np.repeat(np.arange(40) % 7, 24).astype(float)})
        y = np.isin(hours, [10, 11, 12, 13]).astype(int)
        p = fit_logistic(x, y)(x)
        self.assertGreater(p[y == 1].min(), p[y == 0].max())


class StatisticsTests(unittest.TestCase):
    def test_week_blocks_start_on_monday(self):
        index = pd.date_range("2026-01-01", periods=24 * 14, freq="h", tz="UTC")  # Thursday 1 Jan to Wednesday 14 Jan
        blocks = week_blocks(index)
        self.assertEqual([len(block) for block in blocks], [24 * 4, 24 * 7, 24 * 3])
        self.assertEqual(index[blocks[1][0]], pd.Timestamp("2026-01-05", tz="UTC"))  # A Monday

    def test_block_bootstrap_is_repeatable(self):
        index = pd.date_range("2026-01-05", periods=24 * 28, freq="h", tz="UTC")
        y = np.tile([0] * 20 + [1] * 4, 28)
        perfect = block_bootstrap(y, y.astype(float), week_blocks(index), n=20)
        self.assertEqual(perfect[:4], [1., 1., 1., 1.])
        self.assertEqual(block_bootstrap(y, y.astype(float), week_blocks(index), n=20), perfect)

    def test_chance_test_share_of_shuffles_at_least_as_high(self):
        rng = np.random.default_rng(1)
        x = pd.DataFrame({"load_fc_SE3": rng.normal(size=400)})
        y = (x.load_fc_SE3 > 1).astype(int).to_numpy()
        null, p, p_below = chance_test(x.iloc[:200], y[:200], x.iloc[200:], y[200:], real_auc=1., shuffles=5, trees=10)
        self.assertEqual(len(null), 5)
        self.assertEqual(p, float(np.mean(null >= 1.)))
        self.assertEqual(p_below, 1.)  # Every shuffle scores at most a perfect 1.

    def test_week_shuffle_moves_whole_weeks(self):
        labels = np.arange(168 * 3 + 5)  # Three full weeks and a 5-hour tail.
        shuffled = week_shuffle(labels, np.random.default_rng(3))
        self.assertEqual(sorted(shuffled.tolist()), labels.tolist())
        blocks = shuffled[:168 * 3].reshape(3, 168)
        self.assertEqual(sorted(blocks[:, 0].tolist()), [0, 168, 336])  # Each block starts at a week's first hour...
        self.assertTrue((np.diff(blocks, axis=1) == 1).all())  # ...and keeps its hours in order (hour of day, weekday).
        self.assertEqual(shuffled[-5:].tolist(), labels[-5:].tolist())  # The part-week stays in place.
        self.assertFalse((shuffled == labels).all())

    def test_chance_test_uses_the_given_shuffle(self):
        x = pd.DataFrame({"load_fc_SE3": np.arange(40.)})
        y = (np.arange(40) % 10 < 3).astype(int)
        constant = lambda seed: np.zeros(20, int)  # A shuffle with one class can't train a forest: scored as missing.
        null, p, _ = chance_test(x.iloc[:20], None, x.iloc[20:], y[20:], real_auc=.8, shuffles=3, trees=5, permute=constant)
        self.assertTrue(np.isnan(null).all())
        self.assertTrue(np.isnan(p))

    def test_benjamini_hochberg(self):
        q = benjamini_hochberg([.01, .04, .03, .2, np.nan])
        np.testing.assert_allclose(q[:4], [.04, .04 * 4 / 3, .04 * 4 / 3, .2])
        self.assertTrue(np.isnan(q[4]))
        self.assertEqual(benjamini_hochberg([0., 0.]).tolist(), [0., 0.])

    def test_verdict_rules(self):
        self.assertEqual(verdict(.01, .72, .6), "predictable")
        self.assertEqual(verdict(.01, .6, .77), "seasonal only")  # Beats chance, not month-only.
        self.assertEqual(verdict(.2, .8, .3), "not predictable")  # A good score that chance also reaches.
        self.assertEqual(verdict(np.nan, np.nan, .5), "can't be judged")
        self.assertTrue(is_reversed(.41))
        self.assertFalse(is_reversed(.55))
        self.assertFalse(is_reversed(np.nan))

    def test_judge_adds_q_values_and_verdicts_to_forest_b_only(self):
        rows = []
        for group, month, (low, high, p) in [("1", .5, (.29, .41, 1.)), ("2", .3, (.7, .9, 0.)), ("3", .8, (.6, .8, .01)), ("4", .5, (np.nan, np.nan, np.nan))]:
            rows += [{"group": group, "model": "month", "features": "calendar month", "roc_auc": month, "roc_low": np.nan, "roc_high": np.nan, "p_value": np.nan},
                     {"group": group, "model": "random forest", "features": "B", "roc_auc": (low + high) / 2, "roc_low": low, "roc_high": high, "p_value": p}]
        judged = judge(pd.DataFrame(rows))
        forest = judged.loc[judged.model.eq("random forest")].set_index("group")
        self.assertEqual(forest.verdict.tolist(), ["not predictable", "predictable", "seasonal only", "can't be judged"])
        self.assertEqual(forest.reversed.tolist(), [True, False, False, False])
        np.testing.assert_allclose(forest.q_value[:3], [1., 0., .015])  # Corrected across the three groups with a p-value.
        self.assertTrue(judged.loc[judged.model.eq("month"), "verdict"].isna().all())
        self.assertNotIn("verdict_week", judged.columns)  # Only once the week-shuffle test has been run.
        with_week = pd.DataFrame(rows).assign(p_week=lambda frame: np.where(frame.group.eq("2"), .2, frame.p_value))
        forest = judge(with_week).set_index("group").loc[lambda frame: frame.model.eq("random forest")]
        self.assertEqual(forest.verdict_week.tolist(), ["not predictable", "not predictable", "seasonal only", "can't be judged"])
        self.assertEqual(forest.verdict.tolist()[1], "predictable")  # The hour-shuffle verdict is untouched.

    def test_v1_rule_is_kept_for_the_comparison(self):
        row = lambda roc, low, p95: pd.Series({"roc_auc": roc, "roc_low": low, "null_p95": p95})
        self.assertEqual(verdict_v1(row(.8, .72, .6)), "predictable")
        self.assertEqual(verdict_v1(row(.8, .6, .6)), "weakly predictable")
        self.assertEqual(verdict_v1(row(.8, .72, .85)), "not predictable")

    def test_families(self):
        self.assertEqual(family_of("wind_fc_NO2" + MISSING), "wind")
        self.assertEqual(family_of("ram_min_ratio_group_42"), "RAM")
        self.assertEqual(family_of("reservoir_SE_lag7d"), "reservoirs")
        self.assertIsNone(family_of("reservoir_SE"))


class ExploratoryTests(unittest.TestCase):
    def setUp(self):
        stamps = pd.date_range("2025-01-01", periods=4, freq="h", tz="UTC")
        self.index = stamps
        self.hourly = pd.DataFrame({"timestamp": list(stamps[:3]) + [stamps[0]], "group": ["1", "1", "1", "2"],
                                    "event_y1_market": [1, 1, 1, 1], "firing_elements": ["a;b", "b", "a;b", "a"]})

    def test_most_frequent_element_uses_only_the_given_hours(self):
        self.assertEqual(most_frequent_element(self.hourly, "1", self.index), ("b", 1.))
        self.assertEqual(most_frequent_element(self.hourly, "1", self.index[[0]]), ("a", 1.))  # Tie: first name.

    def test_element_labels(self):
        self.assertEqual(element_labels(self.hourly, "1", "a", self.index).tolist(), [1, 0, 1, 0])


if __name__ == "__main__":
    unittest.main()
