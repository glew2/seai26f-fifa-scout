"""Step 3: do players with more skill moves really have higher ratings?

Strategy:
  1. Reuse step2's label_spread to label players evenly across the quality range,
     giving a representative sample.
  2. Compare OVR+ across skill-move levels: show the mean OVR per level and
     the Pearson correlation between skill moves and OVR.
  3. Verdict "yes" if the correlation is clearly positive.
"""
import json

from step1 import load, num
from step2 import label_spread


def pearson(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    return sxy / (sxx * syy) ** 0.5 if sxx and syy else 0.0


def main():
    rows = load()
    labels = label_spread(rows)
    idx = [i for i in labels if num(rows[i].get("Skill moves")) is not None]
    sm = [num(rows[i]["Skill moves"]) for i in idx]
    ovr = [labels[i]["OVR+"] for i in idx]

    print(f"Labelled {len(idx)} players")
    print("Skill moves  Count  Mean OVR")
    for level in sorted(set(sm)):
        vals = [o for s, o in zip(sm, ovr) if s == level]
        print(f"{level:>11.0f}  {len(vals):>5}  {sum(vals) / len(vals):>8.1f}")

    r = pearson(sm, ovr)
    print(f"Correlation (skill moves vs OVR): {r:.3f}")
    print(json.dumps({"verdict": "yes" if r > 0.1 else "no"}))


if __name__ == "__main__":
    main()
