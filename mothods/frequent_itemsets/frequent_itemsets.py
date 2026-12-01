"""Apriori on the binding data (week 5). A basket is one market interval, an item is one physical grid element.

An hourly interval counts as four quarter-hours, so every hour weighs the same. Frequent sets of size 1-5 go to
itemsets.csv and rules with confidence >= 0.5 go to rules.csv.
Run from the project root: python mothods/frequent_itemsets/frequent_itemsets.py
"""
from collections import defaultdict
from itertools import combinations
from math import ceil, prod
from pathlib import Path
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from mothods.common import load_binding

MIN_SUPPORT = .005
MAX_SIZE = 5
MIN_CONFIDENCE = .5


def apriori(matrix, duration, min_support=MIN_SUPPORT, max_size=MAX_SIZE):
    """Returns {itemset: count}, the total count and a table with the number of candidates per set size.

    Itemsets are tuples of column numbers and counts are in quarter-hours (an hourly interval counts 4).
    To count fast, every element gets one big integer with a bit for each interval where it binds. The intervals where
    a whole set binds are then the bitwise AND of its members' integers.
    """
    if not matrix.index.equals(duration.index) or not duration.isin([1., .25]).all():
        raise ValueError("Durations must match the matrix and be 0.25 or 1 hour")
    total = int(round(duration.sum()*4))
    hourly = int.from_bytes(np.packbits(duration.eq(1).to_numpy(), bitorder="little").tobytes(), "little")

    def count(mask):
        # each set bit counts once, and the hourly intervals get 3 more
        return mask.bit_count() + 3*(mask & hourly).bit_count()

    packed = np.packbits(matrix.to_numpy(dtype=bool), axis=0, bitorder="little")
    masks = [int.from_bytes(packed[:, i].tobytes(), "little") for i in range(matrix.shape[1])]
    minimum = ceil(min_support*total)
    level = {(i,): mask for i, mask in enumerate(masks) if count(mask) >= minimum}
    counts = {item: count(mask) for item, mask in level.items()}
    per_size = [{"size": 1, "candidates_counted": matrix.shape[1], "frequent_sets": len(level)}]
    for size in range(2, max_size+1):
        # join: two frequent sets that share all but their last item make a candidate one item bigger
        by_prefix = defaultdict(list)
        for item in sorted(level):
            by_prefix[item[:-1]].append(item)
        next_level, counted = {}, 0
        for group in by_prefix.values():
            for left, right in combinations(group, 2):
                candidate = left + (right[-1],)
                # prune: skip the candidate if any of its smaller subsets is infrequent
                if not all(subset in level for subset in combinations(candidate, size-1)):
                    continue
                counted += 1
                mask = level[left] & level[right]
                if count(mask) >= minimum:
                    next_level[candidate] = mask
                    counts[candidate] = count(mask)
        per_size.append({"size": size, "candidates_counted": counted, "frequent_sets": len(next_level)})
        print(f"Apriori size {size}: {counted:,} candidates, {len(next_level):,} frequent", flush=True)
        level = next_level
        if not level:
            break
    return counts, total, pd.DataFrame(per_size)


def tables(counts, total, names):
    """Turns the counts into the itemset table and the rule table (one item on the right-hand side)."""
    items, rules = [], []
    for number, (item, units) in enumerate(counts.items(), 1):
        support = units/total
        labels = [names[i] for i in item]
        tsos = sorted({label.split("|", 1)[0] for label in labels})
        items.append({"itemset_id": number, "size": len(item), "items": json.dumps(labels, ensure_ascii=False),
                      "hours": units/4, "support": support,
                      "joint_lift": support/prod(counts[(i,)]/total for i in item),
                      "tsos": "; ".join(tsos), "cross_tso": len(tsos) > 1})
        if len(item) < 2:
            continue
        for consequent in item:
            antecedent = tuple(i for i in item if i != consequent)
            confidence = units/counts[antecedent]
            if confidence >= MIN_CONFIDENCE:
                rules.append({"antecedent": json.dumps([names[i] for i in antecedent], ensure_ascii=False),
                              "consequent": names[consequent], "support": support, "hours": units/4,
                              "confidence": confidence, "lift": confidence/(counts[(consequent,)]/total)})
    itemsets = pd.DataFrame(items, columns=["itemset_id", "size", "items", "hours", "support", "joint_lift", "tsos", "cross_tso"])
    rules = pd.DataFrame(rules, columns=["antecedent", "consequent", "support", "hours", "confidence", "lift"])
    return itemsets, rules.sort_values(["lift", "support"], ascending=False)


def plot_candidates(per_size, path):
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    x = per_size["size"].to_numpy()
    ax.bar(x-.18, per_size.candidates_counted, width=.36, label="Counted after pruning")
    ax.bar(x+.18, per_size.frequent_sets, width=.36, label="Frequent")
    ax.set(xlabel="Itemset size", ylabel="Number of sets", title="Apriori candidate pruning", xticks=x)
    ax.legend(frameon=False)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_top_sets(itemsets, path):
    """The 12 sets with the highest joint lift among the largest sets (size 3 or more)."""
    largest = itemsets[itemsets["size"].eq(itemsets["size"].max()) & itemsets["size"].ge(3)]
    top = largest.nlargest(12, "joint_lift").sort_values("joint_lift")
    if top.empty:
        return
    fig, ax = plt.subplots(figsize=(11, 6), layout="constrained")
    labels = [f"Set {r.itemset_id}: {r.size} elements ({r.tsos})" for r in top.itertuples()]
    ax.barh(labels, top.joint_lift, color="#245a81")
    ax.set(xscale="log", xlabel="Joint lift against independent individual elements (log scale)",
           title="Strong higher-order co-binding sets · names in itemsets.csv")
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    matrix, duration = load_binding()
    counts, total, per_size = apriori(matrix, duration)
    itemsets, rules = tables(counts, total, list(matrix.columns))
    itemsets.to_csv(HERE/"itemsets.csv", index=False)
    rules.to_csv(HERE/"rules.csv", index=False)
    per_size.to_csv(HERE/"apriori_counts.csv", index=False)
    plot_candidates(per_size, HERE/"apriori_counts.png")
    plot_top_sets(itemsets, HERE/"higher_order_sets.png")
    print(f"Saved {len(itemsets):,} frequent sets, {len(rules):,} rules; denominator {total/4:,.0f} hours", flush=True)


if __name__ == "__main__":
    main()
