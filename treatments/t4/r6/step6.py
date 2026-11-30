"""Step 6: a simple hand-applied rule of thumb for spotting a future star."""
import json

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

from oracle import label, spent
from step1 import BUDGET, load, score, search

CHECK = 10   # labels kept back for each of the two groups in the fresh check
TOP = 0.10   # "future star": predicted to be in the best 10% for high rating and youth
BEAM = 50


def find_rule(names, X, star):
    """Beam search for at most 3 conditions that best match the stars (F1 score)."""
    conds, masks = [], []
    for j, name in enumerate(names):
        for t in np.unique(np.round(np.quantile(X[:, j], np.linspace(0.05, 0.95, 19)))):
            for op, mask in ((">=", X[:, j] >= t), ("<=", X[:, j] <= t)):
                conds.append([name, op, int(t)])
                masks.append(mask)
    masks = np.array(masks)
    beam = [(0.0, [], np.ones(len(X), bool))]
    best = beam[0]
    for _ in range(3):
        found = {}
        for _, rule, mask in beam:
            both = masks & mask
            f1 = 2 * (both & star).sum(1) / (both.sum(1) + star.sum())
            for k in np.argsort(-f1)[:BEAM]:
                key = tuple(sorted(rule + [int(k)]))
                found[key] = (float(f1[k]), list(key), both[k])
        beam = sorted(found.values(), key=lambda b: -b[0])[:BEAM]
        if beam[0][0] > best[0] + 0.01:  # add a condition only if it clearly helps
            best = beam[0]
    return [conds[k] for k in best[1]], best[2]


def main():
    names, X = load()
    known = search(X, budget=BUDGET - 2 * CHECK)
    ids = list(known)
    ovr, age = (ExtraTreesRegressor(n_estimators=200, random_state=1)
                .fit(X[ids], [known[i][g] for i in ids]).predict(X)
                for g in ("OVR+", "Age-"))
    s = score(ovr, age, known)
    star = s >= np.quantile(s, 1 - TOP)
    rule, match = find_rule(names, X, star)

    print("Rule of thumb: take a closer look if ALL of these hold:")
    for name, op, t in rule:
        print(f"  {name} {op} {t}")
    hits = int((match & star).sum())
    print(f"On the {len(X)} players, {match.sum()} match the rule. 'Star' here is a model estimate.")
    print(f"{hits / max(match.sum(), 1):.0%} of matches are estimated stars; "
          f"the rule catches {hits / star.sum():.0%} of all estimated stars.")

    # Fresh check with real labels on players not used to build the rule.
    rng = np.random.default_rng(1)
    unused = np.array([i for i in range(len(X)) if i not in known])
    print("Fresh check on players not used to build the rule:")
    for title, pool in (("match the rule", unused[match[unused]]), ("random players", unused)):
        sample = rng.choice(pool, min(CHECK, len(pool)), replace=False)
        if len(sample):
            real = [label(int(i)) for i in sample]
            print(f"  {title:15} n={len(real):2}  mean OVR {np.mean([v['OVR+'] for v in real]):.1f}"
                  f"  mean age {np.mean([v['Age-'] for v in real]):.1f}")
    print(f"Labelled {spent()} players. The check is small, so treat the rule as a first filter, not a verdict.")
    print(json.dumps({"rule": rule}))


if __name__ == "__main__":
    main()
