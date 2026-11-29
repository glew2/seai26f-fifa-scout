"""Step 3: do players with more skill moves really have higher overall ratings (OVR+)?"""
import json
from oracle import spent
from step1 import load
from step2 import train_ovr_model


def pearson(x, y):
    mx, my = sum(x) / len(x), sum(y) / len(y)
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    sxx = sum((a - mx) ** 2 for a in x) ** 0.5
    syy = sum((b - my) ** 2 for b in y) ** 0.5
    return sxy / (sxx * syy) if sxx and syy else 0.0


if __name__ == "__main__":
    rows = load()
    # Reuse step 2's labelled sample: players spread evenly across the free-stat range.
    _, picks, ovr = train_ovr_model(rows)
    sm = [rows[i]["Skill moves"] for i in picks]

    groups = {}
    for s, o in zip(sm, ovr):
        groups.setdefault(int(s), []).append(o)
    print(f"Labelled {spent()} players.")
    print(f"{'skill moves':>11} {'players':>8} {'mean OVR':>9}")
    for s in sorted(groups):
        g = groups[s]
        print(f"{s:>11} {len(g):>8} {sum(g) / len(g):>9.1f}")

    r = pearson(sm, ovr)
    print(f"Correlation between skill moves and OVR: {r:.2f}")
    verdict = "yes" if r > 0.1 else "no"
    print("More skill moves " + ("does" if verdict == "yes" else "does not")
          + " go with a higher rating in this sample.")
    print(json.dumps({"verdict": verdict}))
