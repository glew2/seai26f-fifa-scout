"""Step 3: do players with more skill moves really have higher OVR ratings?"""
import json
import random
import statistics

from step1 import load, buy, BUDGET


def stratified(rows, budget=BUDGET, seed=0):
    """Spread the label budget evenly across skill-move levels, using random players within each level."""
    rng = random.Random(seed)
    groups = {}
    for i, r in enumerate(rows):
        groups.setdefault(r["Skill moves"], []).append(i)
    levels = sorted(groups)
    picks, left = [], budget
    for n, lv in enumerate(levels):
        take = min(len(groups[lv]), left // (len(levels) - n))
        picks += rng.sample(groups[lv], take)
        left -= take
    return picks


def corr(x, y):
    mx, my = statistics.mean(x), statistics.mean(y)
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    sxx = sum((a - mx) ** 2 for a in x)
    syy = sum((b - my) ** 2 for b in y)
    return sxy / ((sxx * syy) ** 0.5 or 1)


def main():
    rows = load()
    labels = buy(stratified(rows))
    ids = list(labels)
    sm = [rows[i]["Skill moves"] for i in ids]
    ovr = [labels[i]["OVR+"] for i in ids]

    print(f"Labelled {len(ids)} players, spread across skill-move levels.")
    print(f"{'skill':>5} {'n':>3} {'mean OVR':>9}")
    for lv in sorted(set(sm)):
        g = [o for s, o in zip(sm, ovr) if s == lv]
        print(f"{lv:>5.0f} {len(g):>3} {statistics.mean(g):>9.2f}")

    r = corr(sm, ovr)
    rng = random.Random(1)
    perm = ovr[:]
    hits, trials = 0, 5000
    for _ in range(trials):
        rng.shuffle(perm)
        if corr(sm, perm) >= r:
            hits += 1
    p = (hits + 1) / (trials + 1)
    print(f"Correlation of skill moves with OVR: r = {r:.3f}, one-sided permutation p = {p:.4f}")

    yes = r > 0 and p < 0.05
    print("More skill moves go with clearly higher ratings." if yes
          else "No clear evidence that more skill moves mean higher ratings.")
    print(json.dumps({"verdict": "yes" if yes else "no"}))


if __name__ == "__main__":
    main()
