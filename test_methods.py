"""Small numerical examples, independent of the downloaded datasets."""
import json
import unittest
import numpy as np
import pandas as pd

from main import build_binding_matrix
from mothods.frequent_itemsets.frequent_itemsets import apriori, tables
from mothods.graph_clustering.graph_clustering import build_graph
from mothods.price_decomposition.price_decomposition import decompose
from mothods.frequent_itemsets.threshold_sensitivity import sensitivity_table


class MethodTests(unittest.TestCase):
    def test_apriori_matches_week5_baskets(self):
        baskets = ["butter bread milk cola cheese toothbrush", "butter bread milk cola", "bread milk toothbrush",
                   "butter bread onion", "flour milk cola cheese", "flour butter milk cola", "flour milk toothbrush", "flour onion toothbrush"]
        names = sorted(set(" ".join(baskets).split()))
        matrix = pd.DataFrame([{name: name in basket.split() for name in names} for basket in baskets])
        counts,total,_ = apriori(matrix,pd.Series(1.,index=matrix.index),min_support=.25,max_size=5)
        itemsets,rules = tables(counts,total,names)
        butter_bread = rules.loc[rules.antecedent.eq(json.dumps(["butter"])) & rules.consequent.eq("bread")].iloc[0]
        self.assertAlmostEqual(butter_bread.support,.375)
        self.assertAlmostEqual(butter_bread.confidence,.75)
        self.assertAlmostEqual(butter_bread.lift,1.5)
        # Every qualifying subset is present, matching a brute-force enumeration.
        from itertools import combinations
        for size in range(1,6):
            for group in combinations(range(len(names)),size):
                support=matrix.iloc[:,list(group)].all(axis=1).mean()
                self.assertEqual(group in counts, support>=.25)

    def test_apriori_is_invariant_to_splitting_hours(self):
        matrix=pd.DataFrame({"A":[True,False],"B":[True,True]})
        counts,total,_=apriori(matrix,pd.Series([1.,1.]),min_support=.25)
        split=matrix.loc[matrix.index.repeat(4)].reset_index(drop=True)
        split_counts,split_total,_=apriori(split,pd.Series(.25,index=split.index),min_support=.25)
        self.assertEqual((counts,total),(split_counts,split_total))

    def test_threshold_sensitivity_counts_elements_once_and_weights_time(self):
        stamps=pd.to_datetime(["2025-09-30 23:00","2025-10-01 00:00","2025-10-01 00:15","2025-10-01 00:30","2025-10-01 00:45"],utc=True)
        duration=pd.Series([1.,.25,.25,.25,.25],index=stamps)
        jao=pd.DataFrame({"timestamp":[stamps[0],stamps[0],stamps[0],stamps[0],stamps[1]],"element_id":["A","A","noise","allocation","A"],
                          "shadowPrice":[5.,3.,1e-9,50.,5.],"is_physical":[True,True,True,False,True]})
        table=sensitivity_table(jao,duration,[0.,1e-6]).set_index("absolute_shadow_threshold")
        self.assertEqual(table.elements.tolist(),[2,1])  # Two CNEC rows of A are one element; allocation rows do not count.
        self.assertAlmostEqual(table.mean_binding_elements[0.],1.125)  # (2 elements x 1 hour + 1 x 0.25 hour) / 2 hours.
        self.assertAlmostEqual(table.mean_binding_elements[1e-6],.625)
        self.assertEqual(table.median_binding_elements_duration_weighted[0.],1.)
        self.assertEqual(table.max_binding_elements[0.],2)
        self.assertEqual(table.zero_binding_intervals[0.],3)

    def test_noise_is_excluded_but_real_negative_prices_remain(self):
        timeline=pd.date_range("2025-01-01",periods=2,freq="h",tz="UTC",name="timestamp")
        jao=pd.DataFrame({"timestamp":[timeline[0]]*3,"element_id":["noise","real","allocation"],
                          "shadowPrice":[1e-9,-2.,5.],"is_physical":[True,True,False]})
        matrix=build_binding_matrix(jao,timeline)
        self.assertEqual(list(matrix.columns),["real"])
        self.assertEqual(matrix.real.tolist(),[True,False])

    def test_graph_uses_pair_lift_and_retains_isolates(self):
        sets=pd.DataFrame({"size":[1,1,1,2],"items":[json.dumps(x) for x in [["A"],["B"],["C"],["A","B"]]],
                           "support":[.5,.5,.25,.5],"joint_lift":[1,1,1,2],"hours":[2,2,1,2]})
        graph=build_graph(sets)
        self.assertEqual(set(graph.nodes),{"A","B","C"})
        self.assertEqual(list(graph.edges),[("A","B")])
        self.assertEqual(graph.edges["A","B"]["weight"],2.)

    def test_price_sign_allocation_and_zero_intervals(self):
        timeline=pd.date_range("2025-01-01",periods=2,freq="h",tz="UTC",name="timestamp")
        jao=pd.DataFrame({"timestamp":[timeline[0]]*2,"element_id":["line","allocation"],"cneName":["line","AC"],
                          "tso":["TSO"]*2,"is_physical":[True,False],"shadowPrice":[60.,10.],
                          "ptdf_DK1":[.25,.1],"ptdf_SE4":[-.1,0.]})
        prices=pd.DataFrame({"DK1":[24.,40.],"SE4":[46.,40.]},index=timeline)
        stats,residual,terms,attribution=decompose(jao,prices,pd.Series(1.,index=timeline))
        np.testing.assert_allclose(terms.DK1,[-16.,0.])
        np.testing.assert_allclose(stats.reference_price,[40.,40.])
        np.testing.assert_allclose(residual,0.)
        self.assertAlmostEqual(stats.beta1.iloc[0],1.)
        self.assertTrue(pd.isna(stats.beta1.iloc[1]))
        self.assertTrue(attribution.element_id.eq("allocation").any())


if __name__ == "__main__":
    unittest.main()
