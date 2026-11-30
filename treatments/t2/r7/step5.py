import json
import random
from statistics import mean

from oracle import label, spent
from step1 import load, features, ridge

COMPOSITES = ("PAC", "SHO", "PAS", "DRI", "DEF", "PHY")  # summaries of the detailed columns


def main():
    # Goalkeepers are left out: their very low outfield stats do not make them low-rated.
    rows = [(i, r) for i, r in enumerate(load())
            if not all(float(r[a]) == float(r[b]) for a, b in
                       (("PAC", "GK Diving"), ("SHO", "GK Handling"), ("PAS", "GK Kicking")))]
    detail = [{k: v for k, v in r.items() if k not in COMPOSITES} for _, r in rows]
    names = [n for n in detail[0] if n not in ("OVR+", "Age-")]
    X = features(detail)

    # A random sample, so the model describes ordinary players, not only the stars.
    ids = random.Random(1).sample(range(len(rows)), 50)
    model = ridge([X[k] for k in ids], [label(rows[k][0])["OVR+"] for k in ids])
    zero = [0] * len(names)
    weights = [model([int(i == j) for i in range(len(names))]) - model(zero)
               for j in range(len(names))]

    order = sorted(range(len(rows)), key=lambda k: model(X[k]))
    low, rest = order[:len(order) // 4], order[len(order) // 4:]
    # Rating points each column costs the low group, compared with the average player.
    blame = [-w * mean(X[k][j] for k in low) for j, w in enumerate(weights)]
    worst = sorted(range(len(names)), key=blame.__getitem__, reverse=True)[:3]

    print("Why are the low-rated players low-rated? (outfield players only)")
    print(f"Model learned from {spent()} labels; 'low-rated' = bottom quarter by predicted OVR")
    gap = mean(model(X[k]) for k in range(len(rows))) - mean(model(X[k]) for k in low)
    print(f"They are predicted {gap:.1f} rating points below the average outfield player.")
    for j in worst:
        name = names[j]
        print(f"  {name:16s} low group {mean(float(detail[k][name]) for k in low):.0f}"
              f" vs others {mean(float(detail[k][name]) for k in rest):.0f}"
              f"  -> about {blame[j]:.1f} points of the gap")
    print("These are estimated associations, not proof of cause. Related skills share credit,")
    print("so the exact order could change with a different sample of labels.")
    print(json.dumps({"stats": [names[j] for j in worst]}))


if __name__ == "__main__":
    main()
