"""Louvain communities in the graph of frequent pairs, weighted by co-binding lift."""
from pathlib import Path
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from mothods.common import load_binding

MIN_LIFT = 2.


def build_graph(itemsets, min_lift=MIN_LIFT):
    graph = nx.Graph()
    for row in itemsets[itemsets["size"].eq(1)].itertuples():
        graph.add_node(json.loads(row.items)[0], support=float(row.support))
    for row in itemsets[itemsets["size"].eq(2) & itemsets.joint_lift.ge(min_lift)].itertuples():
        left, right = json.loads(row.items)
        graph.add_edge(left, right, weight=float(row.joint_lift), support=float(row.support), hours=float(row.hours))
    return graph


def main():
    itemsets = pd.read_csv(HERE.parent / "frequent_itemsets/itemsets.csv")
    graph = build_graph(itemsets)
    if not graph.nodes:
        raise ValueError("No frequent elements; run frequent_itemsets.py first")
    checks, selected = [], None
    for seed in [0, 1, 2, 42]:
        partition = nx.community.louvain_communities(graph, weight="weight", seed=seed) if graph.number_of_edges() else [{n} for n in graph]
        q = nx.community.modularity(graph, partition, weight="weight") if graph.number_of_edges() else 0.
        checks.append({"seed": seed, "communities": len(partition), "modularity": q, "selected": seed==42})
        if seed == 42:
            selected = partition
    pd.DataFrame(checks).to_csv(HERE / "modularity.csv", index=False)
    communities = sorted(selected, key=lambda c: (-len(c), min(c)))
    membership = {node: i for i, group in enumerate(communities, 1) for node in group}
    ids = {name: f"E{i}" for i, name in enumerate(sorted(graph.nodes), 1)}
    nodes = [{"node_id": ids[n], "element_id": n, "community": membership[n],
              "tso": n.split("|",1)[0], "support": graph.nodes[n]["support"], "degree": graph.degree(n)} for n in sorted(graph)]
    edges = [{"source": u, "target": v, "lift": a["weight"], "support": a["support"], "hours": a["hours"]} for u,v,a in graph.edges(data=True)]
    pd.DataFrame(nodes).to_csv(HERE / "nodes.csv", index=False)
    pd.DataFrame(edges, columns=["source","target","lift","support","hours"]).to_csv(HERE / "edges.csv", index=False)
    matrix, duration = load_binding()
    summary = []
    for number, group in enumerate(communities, 1):
        names = sorted(group)
        tsos = sorted({n.split("|",1)[0] for n in names})
        co_binding = matrix[names].all(axis=1)
        summary.append({"community": number, "elements": len(group), "tsos": "; ".join(tsos),
                        "cross_tso": len(tsos)>1, "isolated": len(group)==1 and graph.degree(names[0])==0,
                        "hours_any_binds": float(matrix[names].any(axis=1).mul(duration).sum()),
                        "hours_all_bind": float(co_binding.mul(duration).sum())})
    summary = pd.DataFrame(summary)
    summary.to_csv(HERE / "communities.csv", index=False)
    colors = {i: plt.get_cmap("tab20")((i-1)%20) for i in range(1,len(communities)+1)}
    connected = graph.subgraph([n for n in graph if graph.degree(n)>0]).copy()
    fig, ax = plt.subplots(figsize=(12, 9), layout="constrained")
    if connected:
        positions = nx.spring_layout(connected, seed=42, iterations=120, weight="weight")
        nx.draw_networkx_edges(connected, positions, ax=ax, alpha=.12, width=.7)
        nx.draw_networkx_nodes(connected, positions, ax=ax, node_color=[colors[membership[n]] for n in connected],
                               node_size=[45+450*graph.nodes[n]["support"] for n in connected], edgecolors="white", linewidths=.4)
        prominent = []
        for node in sorted(connected, key=lambda n: connected.degree(n, weight="weight"), reverse=True):
            if all(np.linalg.norm(positions[node]-positions[other]) > .15 for other in prominent):
                prominent.append(node)
            if len(prominent) == 12:
                break
        nx.draw_networkx_labels(connected, positions, labels={n:ids[n] for n in prominent}, ax=ax, font_size=8,
                                bbox={"facecolor":"white","alpha":.8,"edgecolor":"none","pad":1})
    ax.set_title(f"Louvain co-binding communities · {graph.number_of_nodes()} elements, {graph.number_of_edges()} edges\n"
                 f"Pair lift >= {MIN_LIFT:g}; {nx.number_of_isolates(graph)} isolates omitted; IDs in nodes.csv")
    from matplotlib.lines import Line2D
    visible_groups = sorted({membership[n] for n in connected})
    ax.legend(handles=[Line2D([], [], marker="o", linestyle="", color=colors[i], label=f"Community {i}")
                       for i in visible_groups], loc="upper left", frameon=False, ncols=2, fontsize=9)
    ax.axis("off")
    fig.savefig(HERE / "communities.png", dpi=180)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, max(4,len(summary)*.23)), layout="constrained")
    ax.barh(summary.community.astype(str), summary.elements, color=[colors[i] for i in summary.community])
    ax.invert_yaxis()
    ax.set(xlabel="Number of physical elements", ylabel="Community", title="Community sizes (isolates retained)")
    fig.savefig(HERE / "community_sizes.png", dpi=180)
    plt.close(fig)
    print(f"Louvain: {len(communities)} communities, {graph.number_of_edges()} edges; modularity {checks[-1]['modularity']:.3f}", flush=True)


if __name__ == "__main__":
    main()
