"""Step 7: show the best trade-offs between how good a player is and how young he is.

A player is on the trade-off list (Pareto front) if no other labelled player is at least
as highly rated AND at least as young, while being strictly better in one of the two.
The 50 labels are spent where a player is most likely to push that front outwards.
"""
import json

import numpy as np
from sklearn.ensemble import RandomForestRegressor

import step1
from step2 import features
from step4 import feature_names
from oracle import spent

BUDGET = 50
SEED = 1


def front_of(known):
    """Rows of the labelled players that no other labelled player beats on both goals."""
    def beats(a, b):
        return (a["OVR+"] >= b["OVR+"] and a["Age-"] <= b["Age-"]
                and (a["OVR+"] > b["OVR+"] or a["Age-"] < b["Age-"]))

    rows = [i for i, v in known.items()
            if not any(beats(w, v) for w in known.values())]
    return sorted(rows, key=lambda i: (known[i]["Age-"], -known[i]["OVR+"], i))


def forecasts(F, known, goal):
    """One prediction per tree and player; the spread between trees shows the doubt."""
    ids = list(known)
    model = RandomForestRegressor(
        n_estimators=100, max_features=0.5, random_state=SEED + len(ids))
    model.fit(F[ids], [known[i][goal] for i in ids])
    return np.array([tree.predict(F) for tree in model.estimators_])


def expected_gain(ovr, age, known):
    """Expected growth of the area covered by the front if a player were labelled."""
    o = np.array([v["OVR+"] for v in known.values()])
    a = np.array([v["Age-"] for v in known.values()])
    floor = o.min() - 5
    grid = np.arange(min(15, a.min()), max(40, a.max()) + 1)
    best = np.array([o[a <= g].max() if np.any(a <= g) else floor for g in grid])
    age = np.rint(age)
    gain = np.zeros(ovr.shape)
    for g, top in zip(grid, best):
        gain += (age <= g) * np.maximum(ovr - top, 0)
    return gain.mean(axis=0)


def next_row(F, known):
    ovr = forecasts(F, known, "OVR+")
    age = forecasts(F, known, "Age-")
    gain = expected_gain(ovr, age, known)
    # Tie-break for players with no expected gain: optimistic closeness to the ideal.
    s = step1.scores(ovr, age, known)
    value = gain + 1e-3 * (s.mean(axis=0) + s.std(axis=0))
    value[list(known)] = -np.inf
    return int(np.argmax(value)), ovr.mean(axis=0), age.mean(axis=0), gain


def main():
    X = step1.load(step1.DATA)
    F = features(X, feature_names(step1.DATA))

    known = {}
    for i in step1.initial_rows(X):
        if not step1.buy(i, known):
            break
    while 0 < len(known) < min(BUDGET, len(X)):
        if not step1.buy(next_row(F, known)[0], known):
            break
    if not known:
        print("No labels available.")
        print(json.dumps({"front": []}))
        return

    front = front_of(known)
    print(f"Labelled {len(known)} of {len(X)} players (oracle count: {spent()}).")
    print("\nBest trade-offs found, from youngest to highest rated:")
    print(f"{'row':>5} {'age':>4} {'OVR':>5}  compared with the previous line")
    previous = None
    for i in front:
        ovr, age = known[i]["OVR+"], known[i]["Age-"]
        if previous is None:
            note = "youngest on the list"
        elif (ovr, age) == previous:
            note = "same age and rating"
        else:
            note = f"{age - previous[1]:+.0f} years of age buys {ovr - previous[0]:+.0f} rating"
        print(f"{i:>5} {age:>4.0f} {ovr:>5.0f}  {note}")
        previous = (ovr, age)

    print("\nHow to read it: each player listed is unbeaten among those labelled. No one "
          "labelled is both at least as good and at least as young, and better in one.")
    print("Pick along the list according to how much youth you would give up for rating.")

    if len(known) < len(X):
        _, ovr, age, gain = next_row(F, known)
        gain[list(known)] = -np.inf
        print("\nUnlabelled players most worth checking next (predictions, not facts):")
        for i in np.argsort(-gain)[:5]:
            print(f"  row {i:>4}: OVR ~{ovr[i]:.0f}, age ~{age[i]:.0f}")
    print(f"Only {len(known)} players have true labels, so an unlabelled player could "
          "beat someone on this list.")
    print(json.dumps({"front": [int(i) for i in front]}))


if __name__ == "__main__":
    main()
