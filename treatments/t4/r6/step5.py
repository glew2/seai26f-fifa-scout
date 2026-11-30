"""Step 5: why are the low-rated players low-rated?"""
import json

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

from oracle import label, spent
from step1 import BUDGET, load


def main():
    names, X = load()
    # A random sample, because step 1's search favours good young players and would skew the explanation.
    ids = [int(i) for i in np.random.default_rng(1).choice(len(X), BUDGET, replace=False)]
    y = [label(i)["OVR+"] for i in ids]
    model = ExtraTreesRegressor(n_estimators=300, max_features=0.5, random_state=1).fit(X[ids], y)

    guess = model.predict(X)
    is_low = guess <= np.quantile(guess, 0.25)
    low, typical = X[is_low], np.median(X[~is_low], axis=0)
    base = model.predict(low).mean()

    # Blame = predicted rating gained if a low player's weak stat were raised to the others' median.
    gain = []
    for j in range(len(names)):
        fixed = low.copy()
        fixed[:, j] = np.maximum(fixed[:, j], typical[j])
        gain.append(model.predict(fixed).mean() - base)
    top = [int(j) for j in np.argsort(gain)[::-1][:3]]

    print(f"Labelled {spent()} random players. 'Low-rated' means the bottom quarter by predicted OVR.")
    print(f"Mean predicted OVR: low-rated {base:.1f}, everyone else {guess[~is_low].mean():.1f}.")
    print("The stats most to blame:")
    print("stat                  low mean  others mean  OVR gained if fixed")
    for j in top:
        print(f"{names[j]:20} {low[:, j].mean():9.1f} {X[~is_low, j].mean():12.1f} {gain[j]:20.2f}")
    print("These are associations from a model fitted to a small sample, not proof of cause.")
    print("Related stats move together, so each single-stat gain can understate its group's importance.")
    print(json.dumps({"stats": [names[j] for j in top]}))


if __name__ == "__main__":
    main()
