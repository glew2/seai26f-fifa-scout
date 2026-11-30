"""Step 1: find unusually good young players.

"Unusually good" means an OVR well above what is typical for the player's age.
"Young" means age <= YOUNG_AGE. Both are assumptions the scout can change.
Only labelled (verified) players are ever recommended.
"""
import csv
import json

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from oracle import label, spent, BudgetSpent

DATA = "../../../data/scout1000.csv"
BUDGET = 50
N_RANDOM = 22     # random labels: training data and an unbiased age baseline
BATCH = 4
YOUNG_AGE = 23
TOP = 10
SEED = 1


def load(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.reader(f))
    header, body = rows[0], rows[1:]
    cols = [j for j, name in enumerate(header) if not name.endswith(("+", "-"))]

    def number(s):
        try:
            return float(s)
        except ValueError:
            return np.nan

    X = np.array([[number(r[j]) for j in cols] for r in body])
    medians = np.nanmedian(X, axis=0)
    return np.where(np.isnan(X), medians, X)


def buy(i, known):
    try:
        known[i] = label(i)
        return True
    except BudgetSpent:
        return False


def age_baseline(known, sample):
    """Typical OVR at each age, fitted on the random sample only."""
    ages = np.array([known[i]["Age-"] for i in sample])
    ovrs = np.array([known[i]["OVR+"] for i in sample])
    degree = min(2, len(set(ages)) - 1)
    coef = np.polyfit(ages, ovrs, degree) if degree > 0 else [ovrs.mean()]
    low, high = ages.min(), ages.max()
    return lambda age: np.polyval(coef, np.clip(age, low, high))


def forest(X, ids, y):
    model = RandomForestRegressor(
        n_estimators=200, min_samples_leaf=2, max_features=0.5, random_state=SEED)
    model.fit(X[ids], y)
    return np.array([tree.predict(X) for tree in model.estimators_])


def main():
    X = load(DATA)
    rng = np.random.default_rng(SEED)
    known = {}

    for i in rng.choice(len(X), N_RANDOM, replace=False):
        buy(int(i), known)
    sample = list(known)
    baseline = age_baseline(known, sample)

    while len(known) < BUDGET:
        ids = list(known)
        ovr = forest(X, ids, [known[i]["OVR+"] for i in ids])
        age = forest(X, ids, [known[i]["Age-"] for i in ids])
        surplus = ovr - baseline(age)
        p_young = (age <= YOUNG_AGE + 0.5).mean(axis=0)
        # optimistic estimate of surplus, discounted if probably not young
        optimism = surplus.mean(axis=0) + surplus.std(axis=0)
        score = p_young * np.maximum(optimism - optimism.min(), 0)
        score[ids] = -np.inf
        batch = np.argsort(-score)[:min(BATCH, BUDGET - len(known))]
        if not all([buy(int(i), known) for i in batch]):
            break

    def surplus_of(i):
        return float(known[i]["OVR+"] - baseline(known[i]["Age-"]))

    # young players first, by surplus; others only if too few young ones exist
    ranked = sorted(
        known,
        key=lambda i: (max(known[i]["Age-"] - YOUNG_AGE, 0), -surplus_of(i)))
    picks = ranked[:TOP]

    print(f"Labelled {spent()} of {len(X)} players.")
    print(f"Young = age <= {YOUNG_AGE}. Surplus = OVR minus typical OVR at that age")
    print(f"(typical OVR estimated from {len(sample)} random players, so it is rough).\n")
    print("rank  row  age  OVR  typical  surplus")
    for rank, i in enumerate(picks, 1):
        a, o = known[i]["Age-"], known[i]["OVR+"]
        note = "" if a <= YOUNG_AGE else "  (over the age limit)"
        print(f"{rank:4d} {i:4d} {a:4.0f} {o:4.0f} {float(baseline(a)):8.1f} "
              f"{surplus_of(i):+8.1f}{note}")
    print("\nThese are the best among the players checked, not proven best of all.")
    print(json.dumps({"picks": [int(i) for i in picks]}))


if __name__ == "__main__":
    main()
