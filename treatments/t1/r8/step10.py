"""Step 10: "Does our scouting method beat just picking players at random?"

"Good" follows steps 1, 4 and 6: unusually good AND young, meaning a high
rating and a low age with equal weight (scaled 0..1 over the players checked).

Rating (OVR+) and age (Age-) must be bought, at most 50 players per run, so
the run is split into two parts that are scored on the same scale:
1. Random picks: buy 20 players chosen uniformly at random. They show what
   picking at random gives, and they also train the method's first models.
2. Method picks: the scouting method (ridge models on the free columns, as in
   steps 1 and 6) buys the 30 players it rates most promising, 5 at a time,
   refitting after each batch.
3. Compare the verified scores of the two groups, with a bootstrap 95%
   interval for the difference in mean score.
4. Also compare the method's top 10 with many random teams of 10.

"Yes" means the whole 95% interval for (method - random) is above zero.
The method's 10 picks are the best verified players among its own buys.
"""
import json
import math
import random

from oracle import BudgetSpent  # noqa: F401  (budget errors are handled in buy)
from step1 import scorer
from step2 import read, fill, describe, fit
from step6 import buy, estimates

DATA = "../../../data/scout1000.csv"
BUDGET = 50
RANDOM_N = 20
BATCH = 5
TOP = 10
DRAWS = 4000


def mean(values):
    return sum(values) / len(values) if values else float("nan")


def collect(roles, ages_x, rng):
    """Return (known labels, random picks, method picks)."""
    known, random_ids, guided = {}, [], []
    for i in rng.sample(range(len(roles)), min(RANDOM_N, len(roles))):
        if not buy(i, known):
            return known, random_ids, guided
        random_ids.append(i)
    while 3 <= len(known) < min(BUDGET, len(roles)):
        ids = list(known)
        w_ovr = fit([roles[i] for i in ids],
                    [float(known[i]["OVR+"]) for i in ids], 1.0)
        w_age = fit([ages_x[i] for i in ids],
                    [float(known[i]["Age-"]) for i in ids], 10.0)
        score = scorer(known)
        values = estimates(known, roles, ages_x, w_ovr, w_age)
        pool = sorted((i for i in range(len(roles)) if i not in known),
                      key=lambda i: score(*values[i]), reverse=True)
        batch = pool[:min(BATCH, BUDGET - len(known))]
        if not batch:
            break
        for i in batch:
            if not buy(i, known):
                return known, random_ids, guided
            guided.append(i)
    return known, random_ids, guided


def main():
    old = read(DATA)
    names = sorted({k for r in old for k in r})
    means, sds = {}, {}
    for k in names:
        values = [r[k] for r in old if k in r]
        means[k] = sum(values) / len(values)
        sds[k] = math.sqrt(sum((v - means[k]) ** 2 for v in values) / len(values)) or 1.0
    filled = fill(old, means)
    roles = [describe(r) for r in filled]
    ages_x = [x + [(r[k] - means[k]) / sds[k] for k in names]
              for r, x in zip(filled, roles)]

    rng = random.Random(10)
    known, random_ids, guided = collect(roles, ages_x, rng)
    if not known:
        raise SystemExit("No labels available: the label budget is already spent.")

    score = scorer(known)  # one shared scale for both groups
    s = {i: score(float(known[i]["OVR+"]), float(known[i]["Age-"])) for i in known}

    def describe_group(title, group):
        ovr = mean([float(known[i]["OVR+"]) for i in group])
        age = mean([float(known[i]["Age-"]) for i in group])
        print(f"{title:<22} {len(group):>8} {ovr:>9.1f} {age:>9.1f} "
              f"{mean([s[i] for i in group]):>7.3f}")

    print("Does the scouting method beat picking players at random?")
    print(f"Bought {len(known)} labels: {len(random_ids)} chosen at random, "
          f"{len(guided)} chosen by the method.")
    print("Score: high rating and young age, equal weight, 0..1 (higher is better).\n")
    print(f"{'group':<22} {'players':>8} {'mean OVR':>9} {'mean age':>9} {'score':>7}")
    describe_group("random picks", random_ids)
    if guided:
        describe_group("method picks", guided)

    ranked = sorted(guided, key=lambda i: (-s[i], i))
    picks = ranked[:TOP]
    verdict = "no"

    if len(random_ids) >= 5 and len(guided) >= 5:
        r_scores = [s[i] for i in random_ids]
        g_scores = [s[i] for i in guided]
        diff = mean(g_scores) - mean(r_scores)
        boot = rng.choices
        draws = sorted(mean(boot(g_scores, k=len(g_scores)))
                       - mean(boot(r_scores, k=len(r_scores))) for _ in range(DRAWS))
        low, high = draws[int(0.025 * DRAWS)], draws[int(0.975 * DRAWS) - 1]
        print(f"\nMethod minus random, mean score: {diff:+.3f} "
              f"(95% interval {low:+.3f} to {high:+.3f})")

        best_random = max(r_scores)
        beat = sum(v > best_random for v in g_scores)
        print(f"Method buys scoring above the best random pick: {beat} of {len(g_scores)}")

        top_mean = mean([s[i] for i in picks])
        teams = [mean(boot(r_scores, k=len(picks))) for _ in range(DRAWS)]
        as_good = sum(t >= top_mean for t in teams) / DRAWS
        print(f"Method's top {len(picks)}: mean score {top_mean:.3f}; random teams of "
              f"{len(picks)} reach that {as_good:.1%} of the time.")
        verdict = "yes" if low > 0 else "no"
    else:
        print("\nToo few labels in one of the groups to compare them.")

    print(f"\nThe method's {len(picks)} best picks (verified values):")
    print(f"{'rank':>4} {'row':>5} {'OVR':>5} {'age':>5} {'score':>6}")
    for rank, i in enumerate(picks, 1):
        print(f"{rank:>4} {i:>5} {float(known[i]['OVR+']):>5.0f} "
              f"{float(known[i]['Age-']):>5.0f} {s[i]:>6.3f}")

    if verdict == "yes":
        print("\nAnswer: yes. Players chosen by the method score clearly higher than")
        print("players chosen at random (the whole 95% interval is above zero).")
    else:
        print("\nAnswer: no, not on this evidence. The method's advantage over random")
        print("picks is not clear enough (this does not prove it is no better).")
    print("Both groups come from one run with small samples; the method also learned")
    print("from the random picks, so it is 'random start + model', not model alone.")
    print(json.dumps({"verdict": verdict, "picks": picks}))


if __name__ == "__main__":
    main()
