"""Step 7: the best trade-offs between rating (OVR+) and youth (Age-): the Pareto front of labelled players."""
import json
from oracle import spent
from step1 import load, find_young_stars, BUDGET


def pareto_front(labels):
    """Labelled players no other labelled player beats on both OVR+ (higher) and Age- (lower)."""
    return [i for i in labels if not any(
        b["OVR+"] >= labels[i]["OVR+"] and b["Age-"] <= labels[i]["Age-"] and b != labels[i]
        for b in labels.values())]


if __name__ == "__main__":
    rows = load()
    # Step 1 spends the 50 labels hunting for strong, young players.
    _, labels = find_young_stars(rows, k=BUDGET)
    front = sorted(pareto_front(labels), key=lambda i: (-labels[i]["OVR+"], labels[i]["Age-"]))
    print(f"Labelled {spent()} players. Best trade-offs (no one is both better and younger):")
    print(f"{'row':>5} {'OVR':>5} {'Age':>5}")
    for i in front:
        print(f"{i:>5} {labels[i]['OVR+']:>5.0f} {labels[i]['Age-']:>5.0f}")
    print(json.dumps({"front": front}))
