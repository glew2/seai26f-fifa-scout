"""Step 7: the best trade-offs between how good a player is and how young he is.

A player is on the best trade-off list if no other checked player is at least as
young AND at least as highly rated, while being strictly better on one of the two.
No weighting of age against rating is assumed: the scout makes that choice.
Labels are spent where a player is most likely to push this list further out.
Only labelled (verified) players are put on the list.
"""
import json

import numpy as np
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import KNNImputer
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from oracle import label, spent, BudgetSpent
from step2 import DATA, features, read

BUDGET = 50
N_START = 20                    # varied players checked before any guessing
BATCH = 2
DRAWS = 300                     # plausible (OVR, age) outcomes per player
AGES = np.arange(15, 46)        # age range over which trade-offs are compared
OVR_FLOOR = 40.0
SEED = 1


def buy(i, known):
    try:
        known[i] = label(i)
        return True
    except BudgetSpent:
        return False


def starting_players(full, compact):
    """One typical player from each of N_START groups of similar players."""
    Z = np.column_stack([
        StandardScaler().fit_transform(compact) * 2.0,
        StandardScaler().fit_transform(full) * 0.3])
    km = KMeans(n_clusters=N_START, n_init=4, random_state=SEED).fit(Z)
    dist = km.transform(Z)
    chosen = []
    for k in range(N_START):
        for i in np.argsort(dist[:, k]):
            if int(i) not in chosen:
                chosen.append(int(i))
                break
    return chosen


def outcomes(X, known):
    """Plausible OVR and age for every player, from guesses plus past errors."""
    ids = list(known)
    rng = np.random.default_rng(SEED + len(ids))
    pick = rng.integers(len(ids), size=DRAWS)   # paired errors stay linked
    draws = []
    for goal in ("OVR+", "Age-"):
        y = np.array([known[i][goal] for i in ids], dtype=float)
        forest = RandomForestRegressor(
            n_estimators=100, min_samples_leaf=2, max_features=0.5,
            oob_score=True, random_state=SEED).fit(X[ids], y)
        ridge = make_pipeline(StandardScaler(),
                              RidgeCV(alphas=np.logspace(-1, 3, 25)))
        held = cross_val_predict(ridge, X[ids], y,
                                 cv=KFold(8, shuffle=True, random_state=SEED))
        ridge.fit(X[ids], y)
        guess = (forest.predict(X) + ridge.predict(X)) / 2
        error = y - (forest.oob_prediction_ + held) / 2
        draws.append(guess[:, None] + error[pick]
                     + rng.normal(0, 0.5, DRAWS))
    ovr = np.clip(np.round(draws[0]), OVR_FLOOR, 99)
    age = np.clip(np.round(draws[1]), AGES[0], AGES[-1])
    return ovr, age


def expected_gain(known, ovr, age):
    """How much each player is expected to push out the trade-off list.

    For every age limit, the list offers a best OVR. A player's gain is the
    total improvement he would bring over all age limits he fits within.
    """
    gain = np.zeros_like(ovr)
    for limit in AGES:
        best = max([v["OVR+"] for v in known.values() if v["Age-"] <= limit],
                   default=OVR_FLOOR)
        gain += np.where(age <= limit, np.maximum(ovr - best, 0), 0)
    return gain.mean(axis=1), (gain > 0).mean(axis=1)


def trade_off_list(known):
    """Checked players that no other checked player beats, youngest first."""
    def beats(j, i):
        a, b = known[j], known[i]
        return (a["OVR+"] >= b["OVR+"] and a["Age-"] <= b["Age-"]
                and (a["OVR+"] > b["OVR+"] or a["Age-"] < b["Age-"]))

    front = [i for i in known if not any(beats(j, i) for j in known)]
    return sorted(front, key=lambda i: (known[i]["Age-"], i))


def main():
    names, raw = read(DATA)
    imputed = KNNImputer(n_neighbors=5, keep_empty_features=True).fit_transform(raw)
    full, compact = features(names, imputed)
    known = {}

    for i in starting_players(full, compact):
        buy(i, known)

    while len(known) < BUDGET:
        gain, chance = expected_gain(known, *outcomes(full, known))
        gain = gain + 1e-6 * chance
        gain[list(known)] = -np.inf
        batch = np.argsort(-gain, kind="stable")[:min(BATCH, BUDGET - len(known))]
        if not all([buy(int(i), known) for i in batch]):
            break

    front = trade_off_list(known)

    print(f"Checked {spent()} of {len(full)} players.")
    print("BEST TRADE-OFFS: among checked players, nobody is both as young and as "
          "good as these\n(and better on one of the two).\n")
    print(" row  age  OVR  compared with the line above")
    previous = None
    for i in front:
        a, o = known[i]["Age-"], known[i]["OVR+"]
        if previous is None:
            note = "youngest option"
        elif a == previous[0] and o == previous[1]:
            note = "same age and rating: an equal alternative"
        else:
            note = f"{a - previous[0]:.0f} year(s) older, {o - previous[1]:+.0f} OVR"
        print(f"{i:4d} {a:4.0f} {o:4.0f}  {note}")
        previous = (a, o)

    print("\nHow to use it: pick the oldest age you will accept, then take the last "
          "line within it.")

    _, chance = expected_gain(known, *outcomes(full, known))
    chance[list(known)] = -1
    leads = [int(i) for i in np.argsort(-chance, kind="stable")[:5] if chance[i] > 0]
    if leads:
        print("\nUnchecked players who might improve the list (model guesses, "
              "not verified):")
        for i in leads:
            print(f"  row {i}: roughly {chance[i]:.0%} chance")

    print("\nThis list covers only the checked players. Better trade-offs may exist "
          "among the rest.")
    print("OVR is today's rating; it says nothing certain about future growth.")
    print(json.dumps({"front": [int(i) for i in front]}))


if __name__ == "__main__":
    main()
