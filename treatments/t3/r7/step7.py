"""Step 7: best trade-offs between how good a player is (OVR) and how young he is.

A player is on the trade-off list if no other player is at least as young AND at least as
highly rated, while being strictly better on one of the two. Only 50 players can be
labelled, so we buy varied players first, then repeatedly buy the one expected to
push the trade-off list forward the most.
"""
import json
import math

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, DotProduct, Matern, WhiteKernel

import step2
from oracle import label, spent

BUDGET = 50
N_DIVERSE = 20
SEED = 1
OVR_FLOOR = 40.0   # reference point for measuring progress of the list
AGE_CEILING = 40


def predict(Z, idx, target):
    """Mean and uncertainty for all players, from a Gaussian process blended with trees."""
    kernel = (ConstantKernel(0.1) * DotProduct(1.0)
              + ConstantKernel(1.0) * Matern(length_scale=10.0, nu=1.5)
              + WhiteKernel(0.1))
    gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True, random_state=SEED)
    gp.fit(Z[idx], target)
    gp_mean, gp_std = gp.predict(Z, return_std=True)
    trees = ExtraTreesRegressor(n_estimators=100, min_samples_leaf=2,
                                max_features=0.5, random_state=SEED).fit(Z[idx], target)
    return 0.5 * gp_mean + 0.5 * trees.predict(Z), np.maximum(gp_std, 0.5)


def normal_cdf(z):
    return 0.5 * (1.0 + np.vectorize(math.erf)(z / math.sqrt(2.0)))


def expected_gain(ovr, ovr_std, age, age_std, known):
    """Expected growth of the area covered by the trade-off list if a player is bought."""
    total = np.zeros(len(ovr))
    youngest_possible = 15
    for a in range(youngest_possible, AGE_CEILING + 1):
        best = max([y["OVR+"] for y in known.values() if y["Age-"] <= a], default=OVR_FLOOR)
        z = (ovr - best) / ovr_std
        density = np.exp(-0.5 * z ** 2) / math.sqrt(2.0 * math.pi)
        improvement = (ovr - best) * normal_cdf(z) + ovr_std * density
        total += np.maximum(improvement, 0.0) * normal_cdf((a + 0.5 - age) / age_std)
    return total


def pareto_front(known):
    def dominates(p, q):
        return (p["OVR+"] >= q["OVR+"] and p["Age-"] <= q["Age-"]
                and (p["OVR+"] > q["OVR+"] or p["Age-"] < q["Age-"]))

    front = [i for i, y in known.items()
             if not any(dominates(other, y) for other in known.values())]
    return sorted(front, key=lambda i: (known[i]["Age-"], known[i]["OVR+"], i))


def main():
    rows, names = step2.load(step2.DATA)
    X, base = step2.features(rows, names)
    mean, std = X.mean(axis=0), X.std(axis=0)
    std[std < 1.0] = 1.0
    Z = (X - mean) / std
    n = len(rows)
    budget = min(BUDGET, n)

    known = {i: label(i) for i in step2.choose(Z, min(N_DIVERSE, n))}

    def models():
        idx = list(known)
        y_ovr = np.array([known[i]["OVR+"] for i in idx])
        y_age = np.array([known[i]["Age-"] for i in idx])
        resid, ovr_std = predict(Z, idx, y_ovr - base[idx])
        age, age_std = predict(Z, idx, y_age)
        return base + resid, ovr_std, age, age_std

    while len(known) < budget:
        score = expected_gain(*models(), known)
        score[list(known)] = -np.inf
        pick = int(np.argmax(score))
        known[pick] = label(pick)

    front = pareto_front(known)

    print(f"Labels bought: {spent()} of {n} players.")
    print("Best trade-offs found, youngest first. Each step older buys a higher rating.")
    print(f"{'row':>5} {'age':>4} {'OVR':>4}  compared with the line above")
    previous = None
    for i in front:
        age, ovr = known[i]["Age-"], known[i]["OVR+"]
        if previous is None:
            note = "youngest on the list"
        elif (age, ovr) == previous:
            note = "same age and rating (equal choice)"
        else:
            years, points = age - previous[0], ovr - previous[1]
            note = (f"+{points:.0f} OVR for +{years:.0f} years "
                    f"({points / years:.1f} per year)")
        print(f"{i:>5} {age:>4.0f} {ovr:>4.0f}  {note}")
        previous = (age, ovr)

    print("\nHow to read it: pick the line whose balance of age and rating suits you. "
          "Among the labelled players, nobody is both younger and better than anyone listed.")
    print("All ages and ratings above are verified. The list comes from only the labelled "
          "players, so unlabelled players in the file may still beat some of these.")

    ovr, ovr_std, age, age_std = models()
    score = expected_gain(ovr, ovr_std, age, age_std, known)
    score[list(known)] = -np.inf
    print("\nWorth checking next if more labels become available (ESTIMATES, not on the list):")
    for i in [int(i) for i in np.argsort(-score)[:min(3, n - len(known))]]:
        print(f"  row {i}: age about {age[i]:.0f}, OVR about {ovr[i]:.0f}")

    print(json.dumps({"front": [int(i) for i in front]}))


if __name__ == "__main__":
    main()
