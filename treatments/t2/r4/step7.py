"""Step 7: the best trade-offs between rating and youth, i.e. the Pareto front of (high OVR+, low Age-) (labels <= 50)."""
import json
from oracle import spent
from step1 import load, find_young_talent


def dominates(a, b):
    """a is at least as good as b on both goals and strictly better on one."""
    return (a["OVR+"] >= b["OVR+"] and a["Age-"] <= b["Age-"]
            and (a["OVR+"] > b["OVR+"] or a["Age-"] < b["Age-"]))


if __name__ == "__main__":
    head, feats, X = load()
    # reuse step 1's model-guided labelling, which hunts for good-and-young players
    _, labels = find_young_talent(X)
    front = [i for i in labels
             if not any(dominates(labels[j], labels[i]) for j in labels if j != i)]
    front.sort(key=lambda i: (labels[i]["Age-"], -labels[i]["OVR+"]))

    print(f"Labelled {spent()} players. Best trade-offs between rating and youth "
          f"({len(front)} players; nobody labelled is both better and younger):")
    print(f"{'row':>5} {'OVR':>6} {'Age':>5}")
    for i in front:
        print(f"{i:>5} {labels[i]['OVR+']:>6.1f} {labels[i]['Age-']:>5.1f}")
    print(json.dumps({"front": front}))
