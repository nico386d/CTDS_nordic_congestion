"""Small synthetic checks for the chance tests, zone-state rules and alone-share, independent of the downloaded data."""
import unittest
import numpy as np
import pandas as pd

from mothods.frequent_itemsets.alone_share import alone_table
from mothods.frequent_itemsets.null_tests import (empirical_p, grid_index, month_blocks, shift_whole_period, shift_within_month,
                                                  time_weighted_quantile)
from mothods.frequent_itemsets.pair_null import pair_null_table, summary
from mothods.frequent_itemsets.zone_state_rules import direction_effect, joint_support, mine_rules, zone_states


class NullHelperTests(unittest.TestCase):
    def test_grid_index_expands_hours_to_four_quarters(self):
        np.testing.assert_array_equal(grid_index(pd.Series([1., .25, .25])), [0, 0, 0, 0, 1, 2])
        with self.assertRaises(ValueError):
            grid_index(pd.Series([.5]))

    def test_month_blocks_split_at_the_month_boundary(self):
        index = pd.DatetimeIndex(["2025-01-31 23:00", "2025-02-01 00:00", "2025-02-01 01:00"], tz="UTC")
        blocks = month_blocks(index, grid_index(pd.Series(1., index=index)))
        self.assertEqual([len(block) for block in blocks], [4, 8])

    def test_time_weighted_quantile(self):
        values = np.array([1., 2., 3., 4.])
        self.assertEqual(time_weighted_quantile(values, np.ones(4), .5), 2.)
        self.assertEqual(time_weighted_quantile(values, np.array([1., 1., 1., 7.]), .5), 4.)

    def test_empirical_p_counts_the_observed_value_once(self):
        np.testing.assert_allclose(empirical_p([0, 5, 200], 200), [1/201, 6/201, 1.])

    def test_shift_within_month_keeps_month_counts_and_breaks_alignment(self):
        rng = np.random.default_rng(0)
        column = (np.arange(200)//10 % 2).astype(float)
        X = np.column_stack([column, column])
        blocks = [np.arange(100), np.arange(100, 200)]
        together = shift_within_month(X, blocks, 5, rng)
        np.testing.assert_array_equal(together[:, 0], together[:, 1])            # one common offset keeps columns aligned
        apart = shift_within_month(X, blocks, 5, rng, per_column=True)
        for block in blocks:
            np.testing.assert_array_equal(apart[block].sum(axis=0), X[block].sum(axis=0))
        self.assertLess((apart[:, 0] == apart[:, 1]).mean(), 1.)                 # separate offsets break the alignment

    def test_shift_whole_period_respects_the_minimum_offset(self):
        rng = np.random.default_rng(0)
        X = np.zeros((1000, 1)); X[0] = 1
        for _ in range(20):
            position = int(np.argmax(shift_whole_period(X, 2, rng)[:, 0]))
            self.assertTrue(192 <= position <= 1000-192)


class PairNullTests(unittest.TestCase):
    def test_identical_series_beat_the_null_and_independent_ones_do_not(self):
        rng = np.random.default_rng(3)
        index = pd.date_range("2025-01-01", periods=2160, freq="h", tz="UTC", name="timestamp")
        runs = lambda: np.repeat(rng.random(180) < .3, 12)
        a = runs()
        matrix = pd.DataFrame({"X|a": a, "X|b": a, "Y|c": runs()}, index=index)
        table = pair_null_table(matrix, pd.Series(1., index=index), reps=50, min_support=.05, min_days=5, seed=1)
        same = table[table.constraint_a.eq("X|a") & table.constraint_b.eq("X|b")].iloc[0]
        other = table[table.constraint_a.eq("X|a") & table.constraint_b.eq("Y|c")].iloc[0]
        self.assertTrue(same.beats_null)
        self.assertAlmostEqual(same.p_empirical, 1/51)
        self.assertFalse(other.beats_null)
        self.assertTrue(other.cross_tso and not same.cross_tso)
        counts = summary(table, reps=50).set_index("pairs")
        self.assertEqual(counts.loc["frequent pairs", "count"], len(table))
        self.assertAlmostEqual(counts.loc["frequent pairs", "expected_by_chance"], len(table)/51)


class AloneShareTests(unittest.TestCase):
    def test_alone_hours_are_time_weighted(self):
        matrix = pd.DataFrame({"X|a": [1, 1, 1, 0, 0, 0], "X|b": [0, 0, 1, 1, 0, 0], "X|c": [0, 0, 0, 0, 1, 0]}).astype(bool)
        duration = pd.Series([1., 1., 1., .25, 1., 1.])
        table = alone_table(matrix, duration, ["X|a", "X|b", "X|c"]).set_index("element_id")
        self.assertAlmostEqual(table.loc["X|a", "alone_share"], 2/3)
        self.assertAlmostEqual(table.loc["X|a", "mean_other_binding"], 1/3)
        self.assertAlmostEqual(table.loc["X|b", "binding_hours"], 1.25)
        self.assertAlmostEqual(table.loc["X|b", "alone_share"], .2)
        self.assertAlmostEqual(table.loc["X|b", "mean_other_binding"], .8)
        self.assertEqual(table.loc["X|c", "alone_share"], 1.)                   # never binds with another element
        self.assertEqual(table.loc["X|c", "median_other_binding"], 0.)


class ZoneStateRuleTests(unittest.TestCase):
    def test_zone_states_are_about_a_fifth_of_time_and_mirror_each_other(self):
        prices = pd.DataFrame({"A": np.arange(100.), "B": np.zeros(100)})
        states = zone_states(prices, pd.Series(1., index=prices.index))
        self.assertEqual(list(states.columns), ["A_high", "B_high", "A_low", "B_low"])
        for column in states:
            self.assertTrue(.2 <= states[column].mean() <= .22)
        self.assertFalse((states.A_high & states.B_high).any())                  # only one of two zones can be above average

    def test_joint_support_and_rule_measures(self):
        constraints = np.array([[1, 0], [1, 1], [0, 1], [0, 0]], dtype=np.float32)
        states = np.array([[1], [1], [0], [0]], dtype=np.float32)
        joint = joint_support(constraints, states)
        np.testing.assert_allclose(joint, [[.5], [.25]])
        single, state = constraints.mean(0, dtype=np.float64), states.mean(0, dtype=np.float64)
        candidates, kept, confidence, lift = mine_rules(single, state, joint, min_antecedent=.1, min_rule=.1)
        np.testing.assert_array_equal(candidates, [[True], [True]])
        np.testing.assert_allclose(confidence, [[1.], [.5]])                      # 0.5 / 0.5 and 0.25 / 0.5
        np.testing.assert_allclose(lift, [[2.], [1.]])                            # confidence / support of the state (0.5)
        np.testing.assert_array_equal(kept, [[True], [False]])                    # the second rule has lift 1

    def test_rule_thresholds_drop_rare_constraints(self):
        candidates, kept, _, _ = mine_rules(np.array([.4, .005]), np.array([.2]), np.array([[.2], [.005]]))
        np.testing.assert_array_equal(candidates, [[True], [False]])
        np.testing.assert_array_equal(kept, [[True], [False]])

    def test_direction_effect_is_duration_weighted_and_ignores_noise(self):
        t0, t1 = pd.Timestamp("2025-01-01 00:00", tz="UTC"), pd.Timestamp("2025-01-01 01:00", tz="UTC")
        jao = pd.DataFrame({"timestamp": [t0, t1, t0, t0], "element_id": ["e", "e", "noise", "monitor"],
                            "shadowPrice": [10., 20., 1e-9, 5.], "is_physical": [True, True, True, False],
                            "ptdf_A": [.5, .5, .5, .5], "ptdf_B": [-.5, -.5, -.5, -.5]})
        effect = direction_effect(jao, pd.Series([1., .25], index=[t0, t1]), ["A", "B"])
        self.assertEqual(list(effect.index), ["e"])
        self.assertAlmostEqual(effect.loc["e", "A"], -6.)                         # -(0.5 - 0) x (10 x 1 + 20 x 0.25) / 1.25
        self.assertAlmostEqual(effect.loc["e", "B"], 6.)


if __name__ == "__main__":
    unittest.main()
