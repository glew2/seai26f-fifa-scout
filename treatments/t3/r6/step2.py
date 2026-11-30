"""Step 2: guess a new player's overall rating (OVR+) from his stats, using at most 50 labels."""
import csv
import json

import numpy as np
from sklearn.cluster import KMeans
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, DotProduct, RBF, WhiteKernel
from sklearn.linear_model import RidgeCV

from oracle import label, spent, BudgetSpent

DATA = "../../../data/scout1000.csv"
NEW = "../../../data/guess_reports.csv"
BUDGET = 50
SEED = 1

# Typical key skills for each kind of player.
ROLES = {
    "attack": ["Finishing", "Positioning", "Shot Power", "Ball Control", "Dribbling",
               "Reactions", "Sprint Speed"],
    "wing": ["Dribbling", "Ball Control", "Acceleration", "Sprint Speed", "Crossing",
             "Short Passing", "Reactions"],
    "midfield": ["Short Passing", "Long Passing", "Vision", "Ball Control", "Reactions",
                 "Composure", "Dribbling"],
    "defence": ["Def Awareness", "Standing Tackle", "Sliding Tackle", "Interceptions",
                "Heading Accuracy", "Strength", "Reactions"],
}
GK = ["GK Diving", "GK Handling", "GK Kicking", "GK Positioning", "GK Reflexes"]


def read(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.reader(f))
    header = [name.strip() for name in rows[0]]
    return header, [row for row in rows[1:] if row]


def matrix(header, body, names):
    where = {name: j for j, name in enumerate(header)}
    X = np.full((len(body), len(names)), np.nan)
    for i, row in enumerate(body):
        for k, name in enumerate(names):
            text = row[where[name]].strip()
            if text not in ("", "?"):
                X[i, k] = float(text)
    return X


def features(X, names):
    """Raw stats plus a goalkeeper flag and role averages."""
    col = {name: X[:, k] for k, name in enumerate(names)}

    def mean(group):
        found = [col[g] for g in group if g in col]
        return np.mean(found, axis=0) if found else np.zeros(len(X))

    roles = np.array([mean(group) for group in ROLES.values()])
    keeper = (mean(["Finishing"]) < 35) & (mean(["Standing Tackle"]) < 35) \
        & (mean(["Dribbling"]) < 40)
    main_role = np.where(keeper, mean(GK), roles.max(axis=0))
    return np.column_stack([X, roles.T, keeper.astype(float), main_role,
                            mean(["Reactions"])])


def choose_rows(Z):
    """One typical player from each of 50 groups, so every kind of player is covered."""
    km = KMeans(n_clusters=min(BUDGET, len(Z)), n_init=10, random_state=SEED).fit(Z)
    dist = km.transform(Z)
    chosen = []
    for c in range(dist.shape[1]):
        for i in np.argsort(dist[:, c]):
            if int(i) not in chosen:
                chosen.append(int(i))
                break
    return chosen


def models():
    kernel = (ConstantKernel(1.0) * DotProduct(1.0)
              + ConstantKernel(1.0) * RBF(10.0)
              + WhiteKernel(0.1))
    return {
        "ridge": lambda: RidgeCV(alphas=np.logspace(-2, 3, 30)),
        "gaussian process": lambda: GaussianProcessRegressor(
            kernel=kernel, normalize_y=True, random_state=SEED),
        "extra trees": lambda: ExtraTreesRegressor(
            n_estimators=100, max_features=0.5, random_state=SEED),
    }


def main():
    import warnings
    warnings.filterwarnings("ignore")

    header, body = read(DATA)
    new_header, new_body = read(NEW)
    names = [n for n in header if not n.endswith(("+", "-"))]
    raw = matrix(header, body, names)
    raw_new = matrix(new_header, new_body, names)
    medians = np.nanmedian(raw, axis=0)
    raw = np.where(np.isnan(raw), medians, raw)
    raw_new = np.where(np.isnan(raw_new), medians, raw_new)

    F, F_new = features(raw, names), features(raw_new, names)
    centre, spread = F.mean(axis=0), F.std(axis=0) + 1e-9
    Z, Z_new = (F - centre) / spread, (F_new - centre) / spread

    known = {}
    for i in choose_rows(Z):
        try:
            known[i] = label(i)["OVR+"]
        except BudgetSpent:
            break
    if len(known) < 5:
        raise SystemExit("Not enough labels available to learn from.")

    ids = list(known)
    X, y = Z[ids], np.array([known[i] for i in ids], dtype=float)

    # Leave-one-out check: predict each labelled player from the others.
    held, errors = {}, {}
    for name, make in models().items():
        pred = np.empty(len(ids))
        for k in range(len(ids)):
            keep = np.arange(len(ids)) != k
            pred[k] = make().fit(X[keep], y[keep]).predict(X[k:k + 1])[0]
        held[name] = pred
        errors[name] = float(np.mean(np.abs(pred - y)))

    weights = {n: 1 / (e ** 2 + 1e-9) for n, e in errors.items()}
    total = sum(weights.values())
    weights = {n: w / total for n, w in weights.items()}

    guess = np.zeros(len(Z_new))
    for name, make in models().items():
        guess += weights[name] * make().fit(X, y).predict(Z_new)
    guess = np.clip(guess, 1, 99)
    blend = sum(weights[n] * held[n] for n in held)

    print(f"Learned from {len(ids)} labelled players (oracle count: {spent()}).")
    print("Typical error when guessing a labelled player left out of training:")
    for name, error in errors.items():
        print(f"  {name:<18} {error:5.2f} rating points (weight {weights[name]:.2f})")
    print(f"  {'blend':<18} {np.mean(np.abs(blend - y)):5.2f} rating points")
    print(f"  {'always the average':<18} {np.mean(np.abs(y - y.mean())):5.2f} rating points")
    print("The labelled players are chosen for variety, so real errors may differ.")
    print(f"\nGuessed overall rating for {len(guess)} new players:")
    for i, g in enumerate(guess):
        print(f"  new player {i:>3}: {g:5.1f}")
    print(json.dumps({"guesses": [round(float(g), 2) for g in guess]}))


if __name__ == "__main__":
    main()
