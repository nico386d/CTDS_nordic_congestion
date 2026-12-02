"""Small synthetic checks for mothods/inputs/inputs.py."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from mothods.inputs.inputs import calendar_features, forecast_features, ram_features, reservoir_features, zone_forecasts


def quarters(start, periods):
    return pd.date_range(start, periods=periods, freq="15min", tz="UTC")


class InputsTests(unittest.TestCase):
    def test_hourly_forecasts_need_complete_hours_and_every_wind_column(self):
        stamps = quarters("2025-10-01 00:00", 8)
        hours = pd.date_range("2025-10-01", periods=2, freq="h", tz="UTC")
        load = pd.DataFrame({"Forecasted Load": [100., 100., 100., 100., 200., 200., np.nan, 200.]}, index=stamps)
        wind_solar = pd.DataFrame({"Solar": [4.] * 8, "Wind Onshore": [10.] * 8, "Wind Offshore": [6., 6., 6., 6., 6., np.nan, 6., 6.]}, index=stamps)
        result = zone_forecasts(load, wind_solar, hours)
        self.assertEqual(result.loc[hours[0]].tolist(), [100., 16., 4., 80.])  # Wind is onshore plus offshore.
        self.assertTrue(np.isnan(result.loc[hours[1], "load"]))  # A missing quarter leaves the hour missing.
        self.assertTrue(np.isnan(result.loc[hours[1], "wind"]))  # A missing offshore value leaves wind missing, not 10.
        self.assertEqual(result.loc[hours[1], "solar"], 4.)
        self.assertTrue(np.isnan(result.loc[hours[1], "residual"]))
        onshore = zone_forecasts(load, wind_solar, hours, onshore_only=True)  # The NO2 rule: offshore is left out.
        self.assertEqual(onshore.wind.tolist(), [10., 10.])
        self.assertEqual(onshore.loc[hours[0], "residual"], 86.)

    def test_forecast_files_become_zone_columns(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for sub in ["load_forecast", "wind_solar_forecast"]:
                (root / sub).mkdir()
            stamps = pd.date_range("2024-10-30", periods=3, freq="h", tz="UTC")
            pd.DataFrame({"Forecasted Load": [50., 60., 70.]}, index=stamps.rename("timestamp")).to_csv(root / "load_forecast/FI.csv")
            pd.DataFrame({"Solar": [0., 1., 2.], "Wind Onshore": [5., 5., 5.]}, index=stamps.rename("timestamp")).to_csv(root / "wind_solar_forecast/FI.csv")
            result = forecast_features(root, stamps, zones=["FI"])
        self.assertEqual(list(result.columns), ["load_fc_FI", "wind_fc_FI", "solar_fc_FI", "residual_fc_FI"])
        self.assertEqual(result.residual_fc_FI.tolist(), [45., 54., 63.])

    def test_reservoirs_are_at_least_a_week_old(self):
        hours = pd.date_range("2025-01-01", periods=10 * 24, freq="h", tz="UTC")
        environment = pd.DataFrame({"reservoir_NO": np.arange(len(hours), dtype=float), "load_NO1": 1.}, index=hours)
        result = reservoir_features(environment, hours)
        self.assertEqual(list(result.columns), ["reservoir_NO_lag7d"])
        self.assertTrue(result.iloc[:168].isna().all().all())  # Nothing older than a week exists yet.
        self.assertEqual(result.iloc[168, 0], 0.)  # Hour 168 sees the value from hour 0.
        self.assertEqual(result.iloc[-1, 0], len(hours) - 1 - 168)

    def test_calendar_uses_nordic_local_time(self):
        hours = pd.DatetimeIndex(["2025-01-01 00:00", "2025-07-01 00:00"], tz="UTC")
        result = calendar_features(hours)
        self.assertEqual(result.hour_local.tolist(), [1, 2])  # CET in winter, CEST in summer.
        self.assertEqual(result.weekday_local.tolist(), [2, 1])  # Wednesday, Tuesday.
        self.assertEqual(result.month_local.tolist(), [1, 7])

    def test_ram_ratios_scale_by_year_one_only(self):
        hours = pd.DatetimeIndex(["2025-01-01 00:00", "2025-01-01 01:00", "2026-01-01 00:00", "2026-01-01 01:00"], tz="UTC")
        ram = pd.DataFrame({"A": [100., 300., 1000., 0.], "B": [50., 50., 25., np.nan], "Z": [0., 0., 10., 10.]}, index=hours)
        features, medians = ram_features(ram, {"1": ["A", "B"], "2": ["Z"]}, hours)
        self.assertEqual(medians["A"], 200.)  # Year 2's 1,000 does not move the median.
        self.assertEqual(features["ram_ratio_A"].tolist(), [.5, 1.5, 5., 0.])
        self.assertEqual(features["ram_ratio_B"].iloc[2], .5)
        self.assertEqual(features["ram_min_ratio_group_1"].tolist(), [.5, 1., .5, 0.])  # B is missing in the last hour, so A alone decides.
        self.assertTrue(features["ram_ratio_Z"].isna().all())  # A year 1 median of 0 gives no ratio.
        self.assertTrue(features["ram_min_ratio_group_2"].isna().all())


if __name__ == "__main__":
    unittest.main()
