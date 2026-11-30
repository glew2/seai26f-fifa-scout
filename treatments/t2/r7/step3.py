import json
import random
from statistics import mean

from oracle import label, spent
from step1 import load

BUDGET = 50


def slope(groups, sizes):
    """OVR points per extra skill move, weighting each level by its true share."""
    points = [(s, v, sizes[s] / len(g)) for s, g in groups.items() for v in g]
    total = sum(w for _, _, w in points)
    mx = sum(s * w for s, _, w in points) / total
    my = sum(v * w for _, v, w in points) / total
    return (sum(w * (s - mx) * (v - my) for s, v, w in points)
            / sum(w * (s - mx) ** 2 for s, _, w in points))


def main():
    rows, rng = load(), random.Random(1)
    # Goalkeepers (main stats equal their GK stats) nearly never get skill moves,
    # so they are left out to compare like with like.
    levels = {}
    for i, r in enumerate(rows):
        keeper = all(float(r[a]) == float(r[b]) for a, b in
                     (("PAC", "GK Diving"), ("SHO", "GK Handling"), ("PAS", "GK Kicking")))
        if not keeper:
            levels.setdefault(int(float(r["Skill moves"])), []).append(i)
    sizes = {s: len(ids) for s, ids in sorted(levels.items())}

    # Random sample, spread as evenly as possible over the skill-move levels.
    quota = dict.fromkeys(sizes, 0)
    for _ in range(min(BUDGET, sum(sizes.values()))):
        s = min((s for s in sizes if quota[s] < sizes[s]), key=quota.get)
        quota[s] += 1
    groups = {s: [label(i)["OVR+"] for i in rng.sample(levels[s], quota[s])] for s in sizes}

    estimate = slope(groups, sizes)
    boots = sorted(slope({s: rng.choices(g, k=len(g)) for s, g in groups.items()}, sizes)
                   for _ in range(4000))
    low, high = boots[100], boots[-101]

    print("Do outfield players with more skill moves have higher ratings?")
    print(f"Labelled {spent()} players, chosen at random within each skill-move level")
    for s, g in groups.items():
        print(f"  {s} skill moves: mean OVR {mean(g):.1f}  ({len(g)} of {sizes[s]} players)")
    print(f"Each extra skill move goes with {estimate:+.2f} OVR points "
          f"(95% bootstrap range {low:+.2f} to {high:+.2f})")
    print("This is an association only: it does not show that learning tricks raises a rating.")
    print("Goalkeepers are excluded.")
    print(json.dumps({"verdict": "yes" if low > 0 else "no"}))


if __name__ == "__main__":
    main()
