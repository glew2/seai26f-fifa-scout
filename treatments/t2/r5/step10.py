"""Step 10: does our scouting method beat picking players at random?"""
import json, random
from oracle import label, spent
from step1 import load, find_young_stars, zs, BUDGET

RANDOM_N = 15            # labels kept back for a random baseline sample
TRIALS = 2000            # resampled random squads of 10


if __name__ == "__main__":
    rows = load()
    # Our method (step 1) on a reduced budget, so the rest can buy a fair random sample.
    picks, labels = find_young_stars(rows, k=10, budget=BUDGET - RANDOM_N)
    rnd = random.Random(0).sample(range(len(rows)), RANDOM_N)
    for i in rnd:
        labels[i] = label(i)  # rows the method already bought are free

    # Common trade-off score (step 1/4): high OVR, young age, on the labelled scale.
    ids = list(labels)
    o = zs([labels[i]["OVR+"] for i in ids])
    a = zs([labels[i]["Age-"] for i in ids])
    score = {i: o[n] - 0.7 * a[n] for n, i in enumerate(ids)}
    mean = lambda g, f: sum(f(i) for i in g) / len(g)

    m_score = mean(picks, score.get)
    r_score = mean(rnd, score.get)
    g = random.Random(1)
    beat = sum(mean(g.sample(rnd, 10), score.get) >= m_score for _ in range(TRIALS)) / TRIALS

    print(f"Labelled {spent()} players ({BUDGET - RANDOM_N} for the method, {RANDOM_N} random).")
    print(f"{'group':>16} {'mean OVR':>9} {'mean Age':>9} {'score':>7}")
    for name, grp in (("method top 10", picks), ("random players", rnd)):
        print(f"{name:>16} {mean(grp, lambda i: labels[i]['OVR+']):>9.1f} "
              f"{mean(grp, lambda i: labels[i]['Age-']):>9.1f} {mean(grp, score.get):>7.2f}")
    print(f"Random squads of 10 matching the method's score: {beat:.1%} of {TRIALS}")
    verdict = "yes" if m_score > r_score and beat < 0.05 else "no"
    print("Our method " + ("beats" if verdict == "yes" else "does not clearly beat")
          + " random picking.")
    print(json.dumps({"verdict": verdict, "picks": picks}))
