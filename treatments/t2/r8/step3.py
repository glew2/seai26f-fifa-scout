"""Step 3: do players with more skill moves really have higher ratings?"""
import json
import random
import statistics

import step1
from oracle import label, spent

SKILL = "Skill moves"


def is_keeper(r):
    """A goalkeeper's headline stats repeat his GK stats."""
    pairs = (("PAC", "GK Diving"), ("SHO", "GK Handling"), ("PAS", "GK Kicking"))
    return all(float(r[a]) == float(r[b]) for a, b in pairs)


def slope(x, y, w):
    """Weighted least-squares slope of y on x."""
    mx = sum(wi * a for wi, a in zip(w, x)) / sum(w)
    my = sum(wi * b for wi, b in zip(w, y)) / sum(w)
    return (sum(wi * (a - mx) * (b - my) for wi, a, b in zip(w, x, y))
            / (sum(wi * (a - mx) ** 2 for wi, a in zip(w, x)) or 1))


def main():
    rows, _ = step1.load()
    rng = random.Random(1)

    # Goalkeepers are left out: they have almost no skill moves by design.
    levels = {}
    for i, r in enumerate(rows):
        if not is_keeper(r):
            levels.setdefault(int(float(r[SKILL])), []).append(i)
    pools = {s: rng.sample(ids, len(ids)) for s, ids in sorted(levels.items())}

    # Take one player from each skill level in turn, so rare levels are covered.
    sample = {s: [] for s in pools}
    count = 0
    while count < step1.BUDGET and any(pools.values()):
        for s, pool in pools.items():
            if pool and count < step1.BUDGET:
                sample[s].append(pool.pop())
                count += 1

    x, y, w = [], [], []
    print("skill moves  players  labelled  mean OVR")
    for s, ids in sample.items():
        ovr = [label(i)["OVR+"] for i in ids]
        print(f"{s:11} {len(levels[s]):8} {len(ids):9} {statistics.mean(ovr):9.1f}")
        x += [s] * len(ids)
        y += ovr
        # Weights undo the over-sampling of rare levels.
        w += [len(levels[s]) / len(ids)] * len(ids)

    observed = slope(x, y, w)
    trials = 10000
    shuffled = y[:]
    hits = 0
    for _ in range(trials):
        rng.shuffle(shuffled)
        hits += slope(x, shuffled, w) >= observed
    p = (hits + 1) / (trials + 1)
    verdict = "yes" if observed > 0 and p < 0.05 else "no"

    print(f"\nLabelled {spent()} outfield players (goalkeepers excluded).")
    print(f"Each extra skill move goes with {observed:+.2f} OVR points "
          f"(one-sided permutation p = {p:.4f}).")
    if verdict == "yes":
        print("Yes: players with more skill moves tend to have higher ratings.")
    else:
        print("No: the sample gives no clear evidence of higher ratings.")
    print("This is an association only; it does not show that tricks raise a rating.")
    print(json.dumps({"verdict": verdict}))


if __name__ == "__main__":
    main()
