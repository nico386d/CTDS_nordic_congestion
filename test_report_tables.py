import unittest

from mothods.frequent_itemsets.report_tables import short_name


class ShortName(unittest.TestCase):
    def test_terminal_part_and_tso(self):
        self.assertEqual(short_name("SVK|CL7 S1-2 - Terminal: Line 175"), "SVK Line 175")
        self.assertEqual(short_name("ENERGINET|1 - Terminal: E_AND-BDR"), "Energinet E_AND-BDR")

    def test_spaces_collapsed_and_svk_prefix_removed(self):
        self.assertEqual(short_name("STATNETT|SAUDA   T3 P - Terminal: SAUDA   T3 P_T1"), "Statnett SAUDA T3 P_T1")
        self.assertEqual(short_name("SVK|Svk_Fenno-Skan(SE3>FI)"), "SVK Fenno-Skan(SE3>FI)")

    def test_merged_elements_count_the_rest(self):
        self.assertEqual(short_name("STATNETT|S 420 A + S 420 B + S 300 C"), "Statnett S 420 A (+2 more)")


if __name__ == "__main__":
    unittest.main()
