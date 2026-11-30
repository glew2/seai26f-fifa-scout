"""Step 2: guess a player's overall rating (OVR) from his stats, buying at most 50 labels.

Idea: OVR is mostly a position-dependent weighted average of a few attributes.
We compute that average for several positions (weights are our own approximation),
then learn the remaining correction from 50 labelled players chosen to be diverse.
"""
import csv
import json
import warnings

import numpy as np
from sklearn.cluster import KMeans
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, DotProduct, Matern, WhiteKernel
from sklearn.linear_model import RidgeCV

from oracle import label, spent

warnings.filterwarnings("ignore")

DATA = "../../../data/scout1000.csv"
NEW = "../../../data/guess_reports.csv"
BUDGET = 50
SEED = 1

GK_COLS = ["GK Diving", "GK Handling", "GK Kicking", "GK Positioning", "GK Reflexes"]

# Approximate attribute weights (percent) per position.
ROLES = {
    "ST": {"Finishing": 18, "Positioning": 13, "Heading Accuracy": 10, "Shot Power": 10,
           "Ball Control": 10, "Reactions": 8, "Dribbling": 7, "Sprint Speed": 5,
           "Short Passing": 5, "Strength": 5, "Acceleration": 4, "Long Shots": 3,
           "Volleys": 2},
    "Winger": {"Dribbling": 16, "Ball Control": 14, "Finishing": 10, "Crossing": 9,
               "Positioning": 9, "Short Passing": 9, "Acceleration": 7, "Reactions": 7,
               "Vision": 6, "Sprint Speed": 6, "Long Shots": 4, "Agility": 3},
    "CAM": {"Short Passing": 16, "Ball Control": 15, "Vision": 14, "Dribbling": 13,
            "Positioning": 9, "Reactions": 7, "Finishing": 7, "Long Shots": 5,
            "Acceleration": 4, "Long Passing": 4, "Sprint Speed": 3, "Agility": 3},
    "CM": {"Short Passing": 17, "Vision": 13, "Long Passing": 13, "Ball Control": 14,
           "Reactions": 8, "Dribbling": 7, "Positioning": 6, "Stamina": 6,
           "Interceptions": 5, "Standing Tackle": 5, "Long Shots": 4, "Def Awareness": 2},
    "CDM": {"Short Passing": 14, "Interceptions": 14, "Standing Tackle": 12,
            "Long Passing": 10, "Ball Control": 10, "Def Awareness": 9, "Reactions": 7,
            "Stamina": 6, "Sliding Tackle": 5, "Aggression": 5, "Vision": 4,
            "Strength": 4},
    "Fullback": {"Sliding Tackle": 14, "Interceptions": 12, "Standing Tackle": 11,
                 "Crossing": 9, "Stamina": 8, "Reactions": 8, "Def Awareness": 8,
                 "Sprint Speed": 7, "Ball Control": 7, "Short Passing": 7,
                 "Acceleration": 5, "Heading Accuracy": 4},
    "CB": {"Standing Tackle": 17, "Def Awareness": 14, "Interceptions": 13,
           "Heading Accuracy": 10, "Sliding Tackle": 10, "Strength": 10,
           "Aggression": 7, "Reactions": 5, "Short Passing": 5, "Ball Control": 4,
           "Jumping": 3, "Sprint Speed": 2},
}
GK_ROLE = {"GK Diving": 21, "GK Handling": 21, "GK Positioning": 21, "GK Reflexes": 21,
           "Reactions": 11, "GK Kicking": 5}


def to_float(text):
    try:
        return float(text)
    except (TypeError, ValueError):
        return 0.0


def load(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    names = [c for c in rows[0] if not c.endswith(("+", "-"))]
    return rows, names


def is_keeper(p):
    # Keepers have whole-number GK stats; outfield players have blanks or filled-in fractions.
    gk = [p.get(c, 0.0) for c in GK_COLS]
    return (all(v > 0 and v == int(v) for v in gk)
            and p.get("Finishing", 0) < 40 and p.get("Standing Tackle", 0) < 40)


def weighted(p, weights):
    return sum(p.get(k, 0.0) * w for k, w in weights.items()) / sum(weights.values())


def features(rows, names):
    X, base = [], []
    for r in rows:
        p = {c: to_float(r.get(c)) for c in names}
        keeper = is_keeper(p)
        scores = [weighted(p, w) for w in ROLES.values()]
        best = weighted(p, GK_ROLE) if keeper else max(scores)
        role = [0.0] * (len(ROLES) + 1)
        role[len(ROLES) if keeper else int(np.argmax(scores))] = 1.0
        raw = [0.0 if (c in GK_COLS and not keeper) else p[c] for c in names]
        extra = [best, p.get("Reactions", 0), p.get("Composure", 0)]
        X.append(raw + extra + [10 * v for v in role])
        base.append(best)
    return np.array(X), np.array(base)


def fit_predict(Z_train, resid, Z_test):
    """Average of a ridge model and a Gaussian process, both on the correction to base."""
    ridge = RidgeCV(alphas=np.logspace(-1, 3, 25)).fit(Z_train, resid)
    kernel = (ConstantKernel(0.1) * DotProduct(1.0)
              + ConstantKernel(1.0) * Matern(length_scale=10.0, nu=1.5)
              + WhiteKernel(0.1))
    gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True, random_state=SEED)
    gp.fit(Z_train, resid)
    return 0.5 * ridge.predict(Z_test) + 0.5 * gp.predict(Z_test)


def choose(Z, k):
    """Pick k different, representative players: the one nearest to each cluster centre."""
    km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(Z)
    chosen = []
    for centre in km.cluster_centers_:
        for i in np.argsort(((Z - centre) ** 2).sum(axis=1)):
            if int(i) not in chosen:
                chosen.append(int(i))
                break
    return chosen


def main():
    rows, names = load(DATA)
    new_rows, _ = load(NEW)
    X, base = features(rows, names)
    X_new, base_new = features(new_rows, names)

    mean, std = X.mean(axis=0), X.std(axis=0)
    std[std < 1.0] = 1.0
    Z, Z_new = (X - mean) / std, (X_new - mean) / std

    idx = choose(Z, min(BUDGET, len(rows)))
    y = np.array([label(i)["OVR+"] for i in idx])
    resid = y - base[idx]

    # Leave-one-out check on the bought labels.
    errors = []
    for j in range(len(idx)):
        keep = np.arange(len(idx)) != j
        pred = base[idx[j]] + fit_predict(Z[idx][keep], resid[keep], Z[idx[j]:idx[j] + 1])[0]
        errors.append(abs(pred - y[j]))

    guesses = base_new + fit_predict(Z[idx], resid, Z_new)
    guesses = [round(float(v), 1) for v in np.clip(guesses, 40, 99)]

    print(f"Labels bought: {spent()}")
    print(f"Leave-one-out error on labelled players: mean {np.mean(errors):.2f} OVR points, "
          f"90% within {np.percentile(errors, 90):.2f}.")
    print("(The labelled players were chosen to be varied, so this is only a rough guide.)")
    print(f"{'new row':>7} {'guessed OVR':>11}")
    for i, g in enumerate(guesses):
        print(f"{i:>7} {g:>11.1f}")
    print(json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
