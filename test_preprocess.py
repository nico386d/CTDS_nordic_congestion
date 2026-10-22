"""Checks for the filtering and missing-data rules."""
import unittest

import pandas as pd

from main import daily_coverage, hourly, physical_rows
from mothods.clustering.clustering import hourly_patterns


class PreprocessingTests(unittest.TestCase):
    def test_physical_filter(self):
        df = pd.DataFrame({"cnecType": ["BRANCH", "BRANCH", "ALLOCATION_CONSTRAINT", "BRANCH"],
                           "cnecName": ["line", "Border_test", "AC", "Netposition_test"],
                           "cneName": ["line", "line", "", "line"]})
        self.assertEqual(physical_rows(df).tolist(), [True, False, False, False])

    def test_missing_quarter_is_not_interpolated(self):
        index = pd.date_range("2025-01-01", periods=12, freq="15min", tz="UTC")
        df = pd.DataFrame({"load": range(12)}, index=index).astype(float)
        df.loc[index[5], "load"] = float("nan")
        result = hourly(df, index[::4])
        self.assertEqual(result.iloc[0, 0], 1.5)
        self.assertTrue(pd.isna(result.iloc[1, 0]))


    def test_daily_counts_include_zero_binding_intervals(self):
        index = pd.to_datetime(["2025-01-01T00:00Z", "2025-01-01T01:00Z", "2025-01-02T00:00Z"])
        intervals = pd.DataFrame({"binding_elements": [0, 4, 2]}, index=index.rename("timestamp"))
        summary = daily_coverage(intervals)
        self.assertEqual(summary.loc["2025-01-01", "timestamps"], 2)
        self.assertEqual(summary.loc["2025-01-01", "median_binding_elements"], 2.)

    def test_hourly_and_quarter_hourly_binding_have_equal_duration(self):
        index = pd.to_datetime(["2025-01-01T00:00Z", "2025-01-01T01:00Z", "2025-01-01T01:15Z",
                                "2025-01-01T01:30Z", "2025-01-01T01:45Z"])
        matrix = pd.DataFrame({"line": [True, True, False, False, False]}, index=index)
        durations = pd.Series([1., .25, .25, .25, .25], index=index)
        self.assertEqual(hourly_patterns(matrix, durations).line.tolist(), [1., .25])


if __name__ == "__main__":
    unittest.main()
