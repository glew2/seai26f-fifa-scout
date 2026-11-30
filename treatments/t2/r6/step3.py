"""Step 3: do players with more skill moves really have higher ratings?"""
import json
import random

from oracle import label, spent
from step1 import DATA, ridge
from step2 import features, read


def main():
    rng = random.Random(1)
    skill = [int(float(r["Skill moves"])) for r in read(DATA)]
    # Goalkeepers almost all have the fewest skill moves, so compare outfield players only.
    outfield = [i for i, x in enumerate(features()[0]) if x[-1] == 0]
    groups = {}
    for i in rng.sample(outfield, len(outfield)):
        groups.setdefault(skill[i], []).append(i)

    # Take turns between skill levels so that rare levels are represented too.
    queues = [list(g) for _, g in sorted(groups.items())]
    chosen = []
    while len(chosen) < min(50, len(outfield)):
        for q in queues:
            if q and len(chosen) < 50:
                chosen.append(q.pop())
    s = [skill[i] for i in chosen]
    y = [label(i)["OVR+"] for i in chosen]

    def slope(values):
        model = ridge([[v] for v in s], values, penalty=0.0)
        return model([1]) - model([0])

    observed = slope(y)
    trials = 2000
    hits = sum(slope(rng.sample(y, len(y))) >= observed for _ in range(trials))
    p = (hits + 1) / (trials + 1)
    verdict = "yes" if observed > 0 and p < 0.05 else "no"

    print(f"Labelled {spent()} outfield players (goalkeepers excluded).")
    print("skill moves  labelled  average OVR")
    for level in sorted(set(s)):
        ratings = [v for k, v in zip(s, y) if k == level]
        print(f"{level:>11}  {len(ratings):>8}  {sum(ratings) / len(ratings):>11.1f}")
    print(f"Each extra skill move goes with {observed:+.2f} OVR points "
          f"(one-sided permutation p = {p:.4f}).")
    print("This is an association: it does not show that learning tricks raises a rating.")
    print(json.dumps({"verdict": verdict}))


if __name__ == "__main__":
    main()
