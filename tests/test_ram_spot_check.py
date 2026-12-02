"""Checks for mothods/predict/ram_spot_check.py (no network: synthetic rows only)."""
import unittest

import pandas as pd

from mothods.predict.ram_spot_check import auction_time, compare_ram, delivery_window


class RamSpotCheckTests(unittest.TestCase):
    def test_delivery_day_is_market_time(self):
        start, end = delivery_window("2025-01-14")
        self.assertEqual(start, pd.Timestamp("2025-01-13 23:00", tz="UTC"))  # CET
        self.assertEqual(end - start, pd.Timedelta(hours=24))
        self.assertEqual(delivery_window("2025-09-25")[0], pd.Timestamp("2025-09-24 22:00", tz="UTC"))  # CEST
        self.assertEqual(auction_time("2025-01-14"), pd.Timestamp("2025-01-13 11:00", tz="UTC"))

    def test_compare_joins_on_time_and_mrid(self):
        raw = pd.DataFrame({"dateTimeUtc": ["2025-01-13T23:00:00Z"] * 3, "mrId": ["a", "b", "c"], "ram": [100., 200., 300.]})
        final = pd.DataFrame({"dateTimeUtc": ["2025-01-13T23:00:00Z"] * 3, "mrId": ["c", "a", "d"], "ram": [300.2, 90., 5.]})
        result = compare_ram(raw, final)
        self.assertAlmostEqual(result["share_raw_matched"], 2 / 3)  # b is missing from the final domain.
        self.assertAlmostEqual(result["share_final_matched"], 2 / 3)  # d is missing from the raw file.
        self.assertAlmostEqual(result["share_ram_equal"], .5)  # c within 0.5 MW; a differs by 10 MW.
        self.assertAlmostEqual(result["max_abs_ram_diff"], 10.)


if __name__ == "__main__":
    unittest.main()
