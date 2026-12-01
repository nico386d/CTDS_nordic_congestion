"""extract_ram.py end to end on small synthetic raw files. Writes only to a temporary folder."""
from contextlib import redirect_stdout
from io import StringIO
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from extract_ram import add_to_histogram, empty_histogram, extract, find_fmax_column, histogram_median, parse_args, window_medians
from main import ZONES, prepare_jao

T0, T1, T2, T3 = (f"2024-10-30T0{hour}:00:00Z" for hour in range(4))
SNITT = "SVK|Svk_Snitt_3(ÖST>VÄST)"
SWEPOL = "SVK|Svk_SwePol(SE4>PL)"
GARBLED = "Svk_Snitt_3(Ã\u0096ST>VÃ\u0084ST)"
ENCODED = "Svk_Snitt_3%28%C3%96ST%3EV%C3%84ST%29"


def row(row_id, stamp, cne, shadow, ram, flow, cnec_type="BRANCH", cnec=None, **extra):
    values = {"id": row_id, "dateTimeUtc": stamp, "mrId": f"mr{row_id}", "cnecName": cnec or cne, "cnecType": cnec_type, "tso": "SVK", "cneName": cne,
              "cneEic": None, "substationFrom": "a", "substationTo": "b", "contName": "BASECASE", "shadowPrice": shadow, "ram": ram, "flowFb": flow}
    values.update({f"ptdf_{zone}": 0. for zone in ZONES})
    values.update(extra)
    return values


def day_one(limit="fmax"):
    extra = lambda value: {limit: value} if limit else {}
    binding = row(1, T0, "P_SNITT", 5., 50., 50., **extra(900.))
    return [binding, dict(binding),  # An exact duplicate is dropped, as in main.py.
            row(2, T0, "P_SNITT", None, 30., 3., cnec="other contingency", **extra(800.)),  # Not binding, but the lowest RAM counts.
            row(3, T0, "Svk_SwePol(SE4>PL)", 1e-9, 100., 10., **extra(700.)),  # Noise: in jao.csv, not binding.
            row(4, T0, "AC_limit", 7., 1., 1., cnec_type="ALLOCATION", **extra(1.)),  # Not physical.
            row(5, T0, "Svk_SwePol(SE4>PL)", 0., 70., 5., **extra(600.)),  # Zero shadow price: not in jao.csv, but RAM counts.
            row(6, T1, "Svk_SwePol(SE4>PL)", 40., 200., 400., **extra(500.)),
            row(7, T1, "P_SNITT", None, None, None, **extra(None)),  # RAM is missing, so the cell must stay missing.
            row(8, T1, "Border_X", 3., 2., 2., **extra(2.)),  # A monitoring row, so not physical.
            row(99, "2024-10-29T23:00:00Z", "P_SNITT", 9., 1., 1., **extra(1.))]  # Before the study window.


def day_two(limit="fmax"):
    extra = lambda value: {limit: value} if limit else {}
    return [row(10, T2, "P_GARBLED", 6., 80., 40., ptdf_SE4_SP=.5, **extra(400.)),  # A second spelling of the same element.
            row(11, T3, "Svk_SwePol(SE4>PL)", None, 90., 9., ptdf_SE4_SP=.25, **extra(300.)),
            row(12, T3, "Never_binds", None, 5., 1., ptdf_SE4_SP=0., **extra(1.))]


class ExtractRamTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.data, self.output = self.root / "data", self.root / "processed"
        (self.data / "jao/shadow_price").mkdir(parents=True)
        self.output.mkdir()
        self.report = self.root / "report.md"

    def write_keys(self):
        keys = pd.DataFrame({"PseudoKeyValue": ["P_SNITT", "P_GARBLED"], "OriginalValue": [ENCODED, GARBLED]})
        with zipfile.ZipFile(self.data / "jao/declassification.zip", "w") as archive:
            archive.writestr("All_keys_05_2026.csv", keys.to_csv(index=False))

    def write_raw(self, limit="fmax"):
        folder = self.data / "jao/shadow_price"
        pd.DataFrame(day_one(limit)).to_parquet(folder / "20241030T0000_20241031T0000.parquet")
        pd.DataFrame(day_two(limit)).astype({"ram": "str"}).to_parquet(folder / "20241031T0000_20241101T0000.parquet")  # Numbers stored as text.
        pd.DataFrame([row(50, "2024-01-01T00:00:00Z", "P_SNITT", 1., 1., 1.)]).to_parquet(folder / "20240101T0000_20240102T0000.parquet")  # Outside the file window.
        self.write_keys()
        with redirect_stdout(StringIO()):
            prepare_jao(self.data, self.output)

    def run_extract(self, **options):
        settings = {"raw_dir": self.data / "jao/shadow_price", "keys": self.data / "jao/declassification.zip",
                    "processed": self.output, "output": self.output, "report_path": self.report}
        settings.update(options)
        with redirect_stdout(StringIO()):
            return extract(**settings)

    def read(self, name):
        return pd.read_csv(self.output / name, index_col="timestamp", parse_dates=["timestamp"])

    def test_ram_table_matches_binding_matrix_and_uses_all_rows(self):
        self.write_raw()
        result = self.run_extract()
        ram, matrix, intervals = self.read("ram.csv"), self.read("binding_matrix.csv"), self.read("intervals.csv")
        self.assertEqual(list(ram.columns), list(matrix.columns))  # The real prepare_jao produced these names.
        self.assertEqual(sorted(ram.columns), sorted([SNITT, SWEPOL]))
        self.assertTrue(ram.index.equals(intervals.index))
        stamps = intervals.index
        self.assertEqual(ram.loc[stamps[0], SNITT], 30.)  # The lower of the binding and the non-binding row.
        self.assertEqual(ram.loc[stamps[0], SWEPOL], 70.)  # Zero-shadow rows count.
        self.assertTrue(np.isnan(ram.loc[stamps[1], SNITT]))  # Missing stays missing.
        self.assertEqual(ram.loc[stamps[1], SWEPOL], 200.)
        self.assertEqual(ram.loc[stamps[2], SNITT], 80.)  # The garbled spelling lands in the same column.
        self.assertTrue(np.isnan(ram.loc[stamps[2], SWEPOL]))  # No rows means missing, not zero.
        self.assertEqual(ram.loc[stamps[3], SWEPOL], 90.)
        self.assertEqual(result["missing"], [])
        self.assertEqual(result["binding_coverage"], 1.)  # Every binding element-interval found its RAM.
        self.assertEqual(result["resolved_names"], 2)  # P_SNITT and P_GARBLED came through the keys.
        self.assertEqual(result["format"], ".parquet")

        fmax = self.read("fmax.csv")
        self.assertEqual(result["fmax_column"], "fmax")
        self.assertEqual(fmax.loc[stamps[0], SNITT], 800.)
        self.assertEqual(fmax.loc[stamps[0], SWEPOL], 600.)

    def test_jao_extra_lines_up_with_jao_csv(self):
        self.write_raw()
        result = self.run_extract()
        extra = pd.read_csv(self.output / "jao_extra.csv")
        jao = pd.read_csv(self.output / "jao.csv")
        self.assertEqual(list(extra.columns), ["timestamp", "id", "mrId", "ptdf_SE4_SP", "flowFb"])
        self.assertEqual(extra.mrId.tolist(), jao.mrId.tolist())
        self.assertEqual(extra.timestamp.tolist(), jao.timestamp.tolist())
        self.assertEqual(extra.id.tolist(), [1, 3, 4, 6, 8, 10])
        self.assertEqual((result["extra_rows"], result["jao_rows"]), (6, 6))
        by_id = extra.set_index("id")
        self.assertTrue(np.isnan(by_id.ptdf_SE4_SP[1]))  # The first file has no such column.
        self.assertEqual(by_id.ptdf_SE4_SP[10], .5)
        self.assertEqual(by_id.flowFb[6], 400.)
        self.assertFalse((self.output / "jao_extra.csv.partial").exists())

    def test_report_contents(self):
        self.write_raw()
        result = self.run_extract()
        self.assertAlmostEqual(result["ratios"]["binding"]["median"], 1., delta=.002)  # Ratios 1, 2 and 0.5.
        self.assertAlmostEqual(result["ratios"]["non-binding"]["median"], .1, delta=.002)
        saved = self.report.read_text(encoding="utf-8")
        self.assertEqual(saved.strip(), result["report"].strip())
        for text in ["`ptdf_SE4_SP`: in 1 of 2 files", "`fmax`", "elements with no RAM value at all: 0", "have a RAM value: 100.0%", "| binding |", "SVK\\|Svk_SwePol", "22 Sep-3 Oct 2025 | no data", "rest of the period | 90.0", "`ram.csv`", "`jao_extra.csv`", "equal: True"]:
            self.assertIn(text, saved)

    def test_no_fmax_output_without_such_a_column(self):
        self.write_raw(limit=None)
        self.assertIsNone(self.run_extract()["fmax_column"])
        self.assertFalse((self.output / "fmax.csv").exists())

    def test_max_flow_counts_as_fmax_like(self):
        self.assertEqual(find_fmax_column(["ram", "maxFlow", "minFlow"]), "maxFlow")
        self.assertEqual(find_fmax_column(["maxFlow", "Fmax"]), "Fmax")
        self.assertIsNone(find_fmax_column(["ram", "ptdf_fmax"]))

    def test_conflicting_rows_stop_the_run(self):
        self.write_raw()
        rows = day_two()
        rows.append({**rows[0], "ram": 1.})  # Same id and timestamp, different RAM.
        pd.DataFrame(rows).to_parquet(self.data / "jao/shadow_price/20241031T0000_20241101T0000.parquet")
        with self.assertRaisesRegex(ValueError, "conflicting duplicate"):
            self.run_extract()

    def test_missing_inputs_stop_before_writing(self):
        with self.assertRaisesRegex(FileNotFoundError, "No daily JAO parquet or CSV files"):
            self.run_extract()
        pd.DataFrame(day_one()).to_parquet(self.data / "jao/shadow_price/20241030T0000_20241031T0000.parquet")
        with self.assertRaisesRegex(FileNotFoundError, "declassification.zip"):
            self.run_extract()
        self.assertEqual(list(self.output.iterdir()), [])
        self.assertFalse(self.report.exists())

    def test_csv_raw_files_give_the_same_result_as_parquet(self):
        self.write_raw()
        self.run_extract()
        csv_dir, csv_out = self.root / "raw_csv", self.root / "csv_out"
        csv_dir.mkdir()
        for path in (self.data / "jao/shadow_price").glob("*.parquet"):
            pd.read_parquet(path).to_csv(csv_dir / f"{path.stem}.csv", index=False)
        result = self.run_extract(raw_dir=csv_dir, output=csv_out)
        self.assertEqual(result["format"], ".csv")
        pd.testing.assert_frame_equal(pd.read_csv(csv_out / "ram.csv"), pd.read_csv(self.output / "ram.csv"))
        pd.testing.assert_frame_equal(pd.read_csv(csv_out / "jao_extra.csv"), pd.read_csv(self.output / "jao_extra.csv"))

    def test_days_limit_a_trial_run_and_output_can_go_elsewhere(self):
        self.write_raw()
        trial = self.root / "trial"
        result = self.run_extract(output=trial, report_path=trial / "report.md", days=["20241031"])
        self.assertEqual(result["intervals_covered"], 2)  # Only the second file's two hours.
        self.assertEqual((result["extra_rows"], result["jao_rows"]), (1, 1))  # Compared over the covered intervals only.
        self.assertTrue((trial / "ram.csv").exists())
        self.assertFalse((self.output / "ram.csv").exists())  # The processed folder is left alone.
        self.assertIn("trial run", (trial / "report.md").read_text(encoding="utf-8"))
        with self.assertRaisesRegex(FileNotFoundError, "20990101"):
            self.run_extract(output=trial, days=["20990101"])

    def test_command_line_options(self):
        args = parse_args(["--raw-dir", "raw", "--keys", "keys.zip", "--output-dir", "out", "--report", "r.md", "--days", "20250114", "20250925"])
        self.assertEqual((args.raw_dir, args.keys, args.output_dir, args.report), (Path("raw"), Path("keys.zip"), Path("out"), Path("r.md")))
        self.assertEqual(args.days, ["20250114", "20250925"])

    def test_histogram_median(self):
        histogram = empty_histogram()
        add_to_histogram(histogram, np.array([-1., 2., -3.]), np.ones(3))
        self.assertAlmostEqual(histogram_median(histogram), -1., delta=.002)
        self.assertAlmostEqual(histogram_median(histogram, absolute=True), 2., delta=.002)
        self.assertTrue(np.isnan(histogram_median(empty_histogram())))
        weighted = empty_histogram()
        add_to_histogram(weighted, np.array([1., 5.]), np.array([.25, 1.]))
        self.assertAlmostEqual(histogram_median(weighted), 5., delta=.002)  # The hourly row outweighs the quarter-hour row.

    def test_window_medians_compare_windows_with_the_rest(self):
        index = pd.date_range("2025-09-21", periods=4, freq="D", tz="UTC")
        table = pd.DataFrame({"a": [100., 0., 0., np.nan]}, index=index)
        result = window_medians(table, pd.Series(1., index=index), ["a"], {"outage": ("2025-09-22", "2025-09-24")}).set_index("window")
        self.assertEqual(result.median_ram["outage"], 0.)
        self.assertEqual(result.intervals_with_ram["outage"], 2)
        self.assertEqual(result.median_ram["rest of the period"], 100.)  # The missing value is ignored, not treated as zero.


if __name__ == "__main__":
    unittest.main()
