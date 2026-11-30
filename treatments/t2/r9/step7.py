"""Step 7: best trade-offs between how good (OVR high) and how young (Age low) a player is: the Pareto front."""
import json

from step1 import load, buy, ovr_proxy, youth_hint, BUDGET


def dominates(a, b):
    """a dominates b if a is at least as good on both goals and strictly better on one (OVR up, Age down)."""
    return a[0] >= b[0] and a[1] <= b[1] and (a[0] > b[0] or a[1] < b[1])


def front(pts):
    """Indices of non-dominated points; pts maps id -> (ovr, age)."""
    return [i for i in pts if not any(dominates(pts[j], pts[i]) for j in pts if j != i)]


def layers(rows, budget=BUDGET):
    """Peel Pareto layers in free-proxy space (OVR proxy high, youth hint high) until the budget is filled."""
    left = {i: (ovr_proxy(r), -youth_hint(r)) for i, r in enumerate(rows)}
    picks = []
    while left and len(picks) < budget:
        layer = sorted(front(left), key=lambda i: -left[i][0])
        picks += layer[:budget - len(picks)]
        for i in layer:
            del left[i]
    return picks


def main():
    rows = load()
    labels = buy(layers(rows))
    pts = {i: (v["OVR+"], v["Age-"]) for i, v in labels.items()}
    best = sorted(front(pts), key=lambda i: (-pts[i][0], pts[i][1]))
    print(f"Labelled {len(labels)} candidates chosen from the top proxy trade-off layers.")
    print("Best trade-offs (no other labelled player is both better and younger):")
    print(f"{'row':>5} {'OVR':>6} {'Age':>5}")
    for i in best:
        print(f"{i:>5} {pts[i][0]:>6.1f} {pts[i][1]:>5.1f}")
    print(json.dumps({"front": best}))


if __name__ == "__main__":
    main()
