"""Small numerical examples, independent of the downloaded datasets."""
import json
import unittest
import numpy as np
import pandas as pd

from main import build_binding_matrix
from mothods.answer_key.answer_key import (YEARS, add_events, binding_rows, blank_price_check, element_thresholds, event_table,
                                           group_hours, group_ptdf_stats, hourly_rollup, mark_element_events, other_top_share,
                                           partial_hour_share, year_one_table, zero_ptdf_elements)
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

    def test_answer_key_hourly_rollup(self):
        # One hourly interval followed by one hour of quarter-hourly intervals.
        stamps=pd.to_datetime(["2025-09-30 23:00","2025-10-01 00:00","2025-10-01 00:15","2025-10-01 00:30","2025-10-01 00:45"],utc=True)
        duration=pd.Series([1.,.25,.25,.25,.25],index=stamps)
        rows=[(stamps[0],"A",30.,True),(stamps[0],"A",12.,True),(stamps[2],"A",40.,True),(stamps[0],"rare",7.,True),
              (stamps[0],"A",-5.,True),(stamps[0],"noise",1e-9,True),(stamps[0],"allocation",99.,False)]
        rows+=[(stamp,"B",8.,True) for stamp in stamps[1:]]
        jao=pd.DataFrame(rows,columns=["timestamp","element_id","shadowPrice","is_physical"])
        binding,negative=binding_rows(jao)
        self.assertEqual(negative,1)
        self.assertEqual(set(binding.element_id),{"A","B","rare"})

        hourly=hourly_rollup(binding,duration)
        values=hourly.set_index(["timestamp","element_id"]).shadow_price
        self.assertAlmostEqual(values[(stamps[0],"A")],42.)  # Two binding CNECs in one interval are added.
        self.assertAlmostEqual(values[(stamps[1],"A")],10.)  # One quarter at 40, three at 0.
        self.assertAlmostEqual(values[(stamps[1],"B")],8.)

        groups=group_hours(hourly,pd.Series({"A":"1","B":"1"}))
        second=groups.loc[groups.timestamp.eq(stamps[1])].iloc[0]
        self.assertEqual((second.group,second.top_element,second.n_binding_elements),("1","A",2))
        self.assertAlmostEqual(second.sp_max,10.)
        self.assertAlmostEqual(second.sp_sum,18.)
        self.assertEqual(groups.loc[groups.top_element.eq("rare"),"group"].tolist(),["other"])

        marked,_=add_events(groups)
        hours=pd.DatetimeIndex([stamps[0],stamps[1]])
        table=event_table(marked,hours,["1","other"])
        self.assertEqual(table.shape,(2,2))
        self.assertEqual(table["1"].tolist(),[1,0])
        self.assertEqual(table["other"].tolist(),[1,0])

        with self.assertRaises(ValueError):  # A missing quarter means the hour no longer sums to 1.
            hourly_rollup(binding,duration.drop(stamps[4]))

    def test_answer_key_threshold_uses_binding_hours_and_keeps_ties(self):
        table=pd.DataFrame({"group":["1"]*21+["2"]*10,"sp_max":list(np.arange(1.,21.))+[0.]+[5.]*10})
        marked,thresholds=add_events(table)
        self.assertAlmostEqual(thresholds["1"],19.05)  # The zero row is not a binding hour.
        self.assertEqual(int(marked.loc[marked.group.eq("1"),"event"].sum()),1)
        self.assertEqual(int(marked.loc[marked.group.eq("2"),"event"].sum()),10)  # Ties all count as events.
        self.assertEqual(len(marked),30)

    def test_answer_key_other_share_of_most_expensive_hours(self):
        hourly=pd.DataFrame({"element_id":["common"]*199+["rare"],"shadow_price":np.arange(1.,201.)})
        result=other_top_share(hourly,{"rare"})
        self.assertEqual(result["n"],2)  # The hours priced 199 and 200.
        self.assertAlmostEqual(result["count_share"],.5)
        self.assertAlmostEqual(result["value_share"],200/399)

    def test_answer_key_blank_check_compares_extreme_intervals(self):
        stamps=pd.date_range("2025-01-01",periods=10,freq="h",tz="UTC")
        blanks=pd.Series(np.arange(1,11),index=stamps)
        result=blank_price_check(blanks,blanks*2.,pd.Series(1.,index=stamps))
        self.assertAlmostEqual(result["pearson"],1.)
        self.assertAlmostEqual(result["pearson_weighted"],1.)
        self.assertEqual((result["n_top"],result["n_bottom"]),(1,1))
        self.assertAlmostEqual(result["top_rmse"],20.)
        self.assertAlmostEqual(result["bottom_rmse"],2.)
        self.assertEqual([part["n"] for part in result["within"]],[10])
        with self.assertRaises(ValueError):  # Intervals missing from one input are not silently dropped.
            blank_price_check(blanks,blanks.iloc[1:]*2.,pd.Series(1.,index=stamps))

    def test_answer_key_ptdf_range_and_own_contribution(self):
        stamps=pd.to_datetime(["2025-09-30 23:00","2025-10-01 00:00","2025-10-01 00:15","2025-10-01 00:30","2025-10-01 00:45"],utc=True)
        duration=pd.Series([1.,.25,.25,.25,.25],index=stamps)
        rows=[(stamps[0],"A",10.,.2,-.3),(stamps[2],"A",40.,.5,-.5),(stamps[0],"cable",50.,0.,0.)]
        rows+=[(stamp,"B",8.,.1,.1) for stamp in stamps[1:]]
        binding=pd.DataFrame(rows,columns=["timestamp","element_id","shadowPrice","ptdf_DK1","ptdf_SE4"])
        membership=pd.Series({"A":"1","B":"1","cable":"2"})
        marked,_=add_events(group_hours(hourly_rollup(binding,duration),membership))
        stats=group_ptdf_stats(binding,duration,marked,membership)
        self.assertAlmostEqual(stats.loc["1","ptdf_range_median"],.75)  # Ranges of 0.5 and 1.0 on the top element.
        self.assertAlmostEqual(stats.loc["1","own_contribution_median"],7.5)  # Spreads of 5 and 10; B moves both zones equally.
        self.assertAlmostEqual(stats.loc["2","ptdf_range_median"],0.)  # No exposure in these zones: no contribution.
        self.assertAlmostEqual(stats.loc["2","own_contribution_mean"],0.)

    def test_answer_key_per_element_events_and_outage_flag(self):
        y1=pd.date_range("2025-01-01",periods=700,freq="h",tz="UTC")
        y2=pd.date_range("2026-01-01",periods=50,freq="h",tz="UTC")
        def element(name,year1,year2):
            return pd.DataFrame({"timestamp":y1[:len(year1)].append(y2[:len(year2)]),"element_id":name,"shadow_price":list(year1)+list(year2)})
        ladder=np.arange(1.,701.)
        hourly=pd.concat([element("cable",ladder,[1700.]*40+[1.]*10),element("line",ladder*.1,[70.]*2+[1.]*48),
                          element("line2",ladder,[1700.]*2+[700.]*48),element("stray",ladder,[1000.]*40),
                          element("rare",[500.]*50,[500.]*5),element("cheap",[1.]*700,[1.]*5),
                          element("cable2",ladder,[700.]*10+[1.]*10),element("line3",ladder[::-1],[1.]*10+[700.]*10),
                          element("hvdc",list(np.arange(1.,601.))+[1700.]*100,[800.]*10+[1700.]*5),
                          element("outage_only",[50.]*50+[1700.]*200,[1.]*5)],ignore_index=True)
        membership=pd.Series({"cable":"1","line":"1","line2":"4","rare":"2","cheap":"3","cable2":"5","line3":"5","hvdc":"6","outage_only":"7"})
        elements=element_thresholds(hourly,membership,{"cable","cable2","hvdc","outage_only"})
        by_name=elements.set_index("element_id")
        self.assertAlmostEqual(by_name.threshold["cable"],665.05)  # Year 2's high prices do not move it.
        self.assertAlmostEqual(by_name.threshold["hvdc"],570.05)  # The 100 hours at 1,700 are left out, so this reflects normal operation.
        self.assertEqual((by_name.binding_hours_y1["hvdc"],by_name.outage_hours_removed_y1["hvdc"]),(600,100))
        self.assertEqual((by_name.binding_hours_y1["outage_only"],by_name.outage_hours_removed_y1["outage_only"]),(50,200))
        self.assertIn("binding hours",by_name.reason_excluded["outage_only"])  # The hour minimum applies after the removal.
        self.assertEqual(by_name.outage_hours_removed_y1["line2"],0)  # AC elements are unchanged.
        self.assertEqual(by_name.qualifies.to_dict(),{"cable":True,"cable2":True,"cheap":False,"hvdc":True,"line":True,"line2":True,"line3":True,
                                                      "outage_only":False,"rare":False,"stray":True})
        self.assertIn("binding hours",by_name.reason_excluded["rare"])  # 50 hours is under the 100-hour minimum.
        self.assertIn("EUR/MW",by_name.reason_excluded["cheap"])  # A threshold of 1 is under the 10 EUR/MW minimum.

        marked=mark_element_events(group_hours(hourly,membership),hourly,elements)
        def hour(group,stamp):
            return marked.loc[marked.group.eq(group)&marked.timestamp.eq(stamp)].iloc[0]
        both=hour("1",y2[0])  # Each member is judged against its own threshold, so the low-priced line fires too.
        self.assertTrue(both.event_y1)
        self.assertEqual(both.n_firing_elements,2)
        self.assertEqual(both.firing_elements,"cable;line")
        self.assertTrue(both.outage)
        self.assertFalse(both.event_y1_market)  # An outage hour is an event but not a market event.
        self.assertFalse(hour("1",y2[45]).event_y1)
        self.assertFalse(hour("1",y2[45]).outage)
        self.assertFalse(hour("1",y2[45]).event_y1_market)
        self.assertTrue(hour("4",y2[0]).event_y1)
        self.assertFalse(hour("4",y2[0]).outage)  # 1,700 EUR/MW on an element with real PTDFs is not an outage.
        self.assertTrue(hour("4",y2[0]).event_y1_market)
        self.assertTrue(marked.loc[marked.group.eq("2"),"event_y1"].isna().all())
        self.assertTrue(marked.loc[marked.group.eq("2"),"event_y1_market"].isna().all())
        normal=hour("6",y2[0])  # A zero-PTDF link at 800 EUR/MW now counts as a market event.
        self.assertTrue(normal.event_y1_market)
        self.assertFalse(normal.outage)
        cut=hour("6",y2[10])  # The outage flag is unchanged.
        self.assertTrue(cut.outage)
        self.assertFalse(cut.event_y1_market)

        summary=pd.DataFrame({"group":["1","2","3","4","5","6","7","other"],"group_type":["community"]*7+["rare"],"n_elements":[2,1,1,1,2,1,1,1]})
        table=year_one_table(marked,elements,summary).set_index("group")
        self.assertEqual((int(table.event_hours_y1["1"]),int(table.event_hours_y2["1"])),(35,40))
        self.assertAlmostEqual(table.event_share_y1["1"],.05)
        self.assertAlmostEqual(table.event_share_y2["1"],.8)
        self.assertEqual((int(table.outage_hours_y1["1"]),int(table.outage_hours_y2["1"])),(0,40))
        self.assertAlmostEqual(table.outage_share_y2["1"],1.)
        self.assertEqual(table.n_qualifying_elements["1"],2)
        self.assertAlmostEqual(table.threshold_min["1"],66.505)
        self.assertAlmostEqual(table.threshold_max["1"],665.05)
        self.assertEqual(table.top_event_element["1"],"cable")
        self.assertEqual((int(table.market_event_hours_y1["1"]),int(table.market_event_hours_y2["1"])),(35,0))
        self.assertEqual((int(table.market_event_hours_y1["4"]),int(table.market_event_hours_y2["4"])),(35,50))
        self.assertAlmostEqual(table.market_event_share_y2["4"],1.)
        self.assertEqual((table.link_type["1"],table.link_type["4"],table.link_type["5"]),("HVDC","AC","Mixed"))
        self.assertAlmostEqual(table.zero_ptdf_event_share["5"],.5)
        self.assertAlmostEqual(table.zero_ptdf_market_event_share["1"],1.)
        self.assertTrue(pd.isna(table.link_type["other"]))
        self.assertEqual((int(table.event_hours_y1["6"]),int(table.market_event_hours_y1["6"]),int(table.outage_hours_y1["6"])),(130,30,100))
        self.assertEqual((int(table.event_hours_y2["6"]),int(table.market_event_hours_y2["6"])),(15,10))
        self.assertEqual(table.link_type["6"],"HVDC")  # Labelled on market events.
        self.assertTrue(pd.isna(table.link_type["7"]))
        self.assertEqual(table.step7_group.to_dict(),{"1":False,"2":False,"3":False,"4":True,"5":False,"6":False,"7":False,"other":False})  # Group 1 has no market events in year 2; 5 and 6 too few.
        self.assertEqual(int(table.binding_hours_y2["2"]),5)  # Binding is known; events are not.
        self.assertTrue(pd.isna(table.event_hours_y2["2"]))

        events=event_table(marked.assign(event=marked.event_y1.fillna(False).astype(bool)),y2[:2],["1","2"],["2"])
        self.assertEqual(events["1"].tolist(),[1,1])
        self.assertTrue(events["2"].isna().all())  # Missing stays missing, not 0.

    def test_answer_key_zero_ptdf_elements_and_partial_hours(self):
        stamps=pd.date_range("2026-01-01",periods=4,freq="15min",tz="UTC")
        binding=pd.DataFrame({"timestamp":stamps,"element_id":["cable","cable","mixed","mixed"],
                              "ptdf_DK1":[0.,0.,0.,.2],"ptdf_SE4":[0.,0.,0.,0.]})
        self.assertEqual(zero_ptdf_elements(binding),{"cable"})

        whole=pd.DataFrame({"timestamp":stamps,"element_id":"A"})
        part=pd.DataFrame({"timestamp":stamps[:1],"element_id":"B"})
        share=partial_hour_share(pd.concat([whole,part],ignore_index=True),pd.Series({"A":"1","B":"2"}),YEARS["y2"])
        self.assertAlmostEqual(share,.5)


if __name__ == "__main__":
    unittest.main()
