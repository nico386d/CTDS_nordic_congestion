"""Week 5 Apriori: duration-weighted simultaneous binding sets and association rules."""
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
    """Apriori join/prune; bitsets make counting exact simultaneous intervals cheap.

    Each set bit is one market interval. Quarter hours count once, whole hours
    four times, giving support in units of quarter hours rather than row counts.
    """
    if not matrix.index.equals(duration.index) or not duration.isin([1., .25]).all():
        raise ValueError("Durations must match the matrix and be 0.25 or 1 hour")
    if not 0 < min_support <= 1 or max_size < 1:
        raise ValueError("Invalid support or maximum itemset size")
    total = int(round(duration.sum()*4))
    if total == 0:
        raise ValueError("No observed duration")
    hourly = int.from_bytes(np.packbits(duration.eq(1).to_numpy(), bitorder="little").tobytes(), "little")
    def count(mask):
        return mask.bit_count() + 3*(mask & hourly).bit_count()
    packed = np.packbits(matrix.to_numpy(dtype=bool), axis=0, bitorder="little")
    masks = {i: int.from_bytes(packed[:, i].tobytes(), "little") for i in range(matrix.shape[1])}
    minimum = ceil(min_support*total)
    level = {(i,): mask for i, mask in masks.items() if count(mask) >= minimum}
    counts = {item: count(mask) for item, mask in level.items()}
    audit = [{"size": 1, "candidates_counted": matrix.shape[1], "frequent_sets": len(level)}]
    for size in range(2, max_size+1):
        groups = defaultdict(list)
        for item in sorted(level):
            groups[item[:-1]].append(item)
        following, considered = {}, 0
        for group in groups.values():
            for left, right in combinations(group, 2):
                candidate = left + (right[-1],)
                if not all(subset in level for subset in combinations(candidate, size-1)):
                    continue  # An infrequent subset rules out this candidate.
                considered += 1
                mask = level[left] & level[right]
                units = count(mask)
                if units >= minimum:
                    following[candidate] = mask
                    counts[candidate] = units
        audit.append({"size": size, "candidates_counted": considered, "frequent_sets": len(following)})
        print(f"Apriori size {size}: {considered:,} candidates, {len(following):,} frequent", flush=True)
        level = following
        if not level:
            break
    return counts, total, pd.DataFrame(audit)


def tables(counts, total, names):
    items, rules = [], []
    for number, (item, units) in enumerate(counts.items(), 1):
        support = units/total
        labels = [names[i] for i in item]
        tsos = sorted({label.split("|", 1)[0] for label in labels})
        items.append({"itemset_id": number, "size": len(item), "items": json.dumps(labels, ensure_ascii=False),
                      "hours": units/4, "support": support,
                      "joint_lift": support/prod(counts[(i,)]/total for i in item),
                      "tsos": "; ".join(tsos), "cross_tso": len(tsos)>1})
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


def main():
    matrix, duration = load_binding()
    counts, total, audit = apriori(matrix, duration)
    itemsets, rules = tables(counts, total, list(matrix.columns))
    itemsets.to_csv(HERE / "itemsets.csv", index=False)
    rules.to_csv(HERE / "rules.csv", index=False)
    audit.to_csv(HERE / "apriori_counts.csv", index=False)
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    x = audit["size"].to_numpy()
    ax.bar(x-.18, audit.candidates_counted, width=.36, label="Counted after pruning")
    ax.bar(x+.18, audit.frequent_sets, width=.36, label="Frequent")
    ax.set(xlabel="Itemset size", ylabel="Number of sets", title="Apriori candidate pruning", xticks=x)
    ax.legend(frameon=False)
    fig.savefig(HERE / "apriori_counts.png", dpi=180)
    plt.close(fig)
    top = itemsets[itemsets["size"].eq(itemsets["size"].max()) & itemsets["size"].ge(3)].nlargest(12, "joint_lift").sort_values("joint_lift")
    if not top.empty:
        fig, ax = plt.subplots(figsize=(11, 6), layout="constrained")
        labels = [f"Set {r.itemset_id}: {r.size} elements ({r.tsos})" for r in top.itertuples()]
        ax.barh(labels, top.joint_lift, color="#245a81")
        ax.set(xscale="log", xlabel="Joint lift against independent individual elements (log scale)",
               title="Strong higher-order co-binding sets · names in itemsets.csv")
        fig.savefig(HERE / "higher_order_sets.png", dpi=180)
        plt.close(fig)
    print(f"Saved {len(itemsets):,} frequent sets, {len(rules):,} rules; denominator {total/4:,.0f} hours", flush=True)


if __name__ == "__main__":
    main()
