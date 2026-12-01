# Graph clustering

Run Apriori first, then: `python mothods/graph_clustering/graph_clustering.py`.

The graph is derived from `frequent_itemsets/itemsets.csv`, not directly from
geography. Nodes are frequent physical elements. Edges are frequent size-two
itemsets with **lift >= 2**, and edge weight is that pair's lift.

NetworkX Louvain groups the weighted graph at resolution 1. Seed 42 determines
the saved partition. Modularity is also recorded for seeds 0, 1 and 2 as a small
initialization check; it is an internal partition score, not validation of actual
grid topology. A denser/stronger co-occurrence group is a candidate functional
bottleneck for interpretation, not proof of one physical corridor.

Outputs beside the script:

- `nodes.csv`: element names, compact plot IDs, support, degree and community.
- `edges.csv`: the exact frequent pairs used, with lift, support and hours.
- `communities.csv`: group sizes, TSOs, cross-TSO flags and hours when any/all
  members bind simultaneously. Summing these hours across groups can overlap.
- `modularity.csv`: modularity and community counts for four seeds.
- `communities.png`, `community_sizes.png`: graph and partition-size figures.

Frequent nodes with no qualifying edge are retained as isolates; the graph figure
omits them for readability, while tables and size plot include them. An isolate
is not evidence of an independent functional bottleneck. Plot IDs map to full
names in nodes.csv. Cross-TSO means the group spans operators, not a recovered
physical border connection. These are market-inferred relationships.

The current run has 107 frequent nodes and 138 edges. Louvain gives 8 multi-element
communities, with 15, 12, 11, 10, 9, 6, 4 and 3 members, plus 37 isolates (45 communities in all), with modularity
0.638. All four seeds give the same count and modularity. Most communities never have
every member binding at the same time; they are graph neighborhoods rather than
one frequent itemset. Plot geometry is a force layout, not geographic position.
