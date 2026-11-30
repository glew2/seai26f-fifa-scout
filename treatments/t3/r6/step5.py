"""Step 5: why are the low-rated players low-rated?

Labels a random sample of at most 50 outfield players, learns how rating (OVR+) goes
with the detailed stats, then asks for each stat: how many predicted rating points
would low-rated players gain if their shortfall in that stat alone were made up to the
typical level? The answer is averaged over resamples of the labels, to be less fragile.
"""
import json
import warnings

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import RidgeCV

from oracle import label, spent, BudgetSpent
from step2 import DATA, GK, read, matrix

BUDGET = 50
ROUNDS = 40
LOW_SHARE = 0.25
SEED = 1

# These six are summaries of other columns, so blaming them would explain little.
SUMMARIES = ["PAC", "SHO", "PAS", "DRI", "DEF", "PHY"]


def fit(X, y):
    """A blend of a linear model and a tree model."""
    centre, spread = X.mean(axis=0), X.std(axis=0) + 1e-9
    ridge = RidgeCV(alphas=np.logspace(0, 3, 20)).fit((X - centre) / spread, y)
    trees = ExtraTreesRegressor(
        n_estimators=50, max_features=0.5, random_state=SEED).fit(X, y)

    def predict(G):
        return (ridge.predict((G - centre) / spread) + trees.predict(G)) / 2

    return predict


def points_lost(model, low, typical):
    """Mean predicted gain when one stat at a time is raised to the typical value."""
    changed = [low]
    for j in range(low.shape[1]):
        G = low.copy()
        G[:, j] = np.maximum(G[:, j], typical[j])
        changed.append(G)
    pred = model(np.vstack(changed)).reshape(len(changed), len(low))
    return (pred[1:] - pred[0]).mean(axis=1)


def main():
    warnings.filterwarnings("ignore")
    header, body = read(DATA)
    names = [n for n in header if not n.endswith(("+", "-"))]
    raw = matrix(header, body, names)
    raw = np.where(np.isnan(raw), np.nanmedian(raw, axis=0), raw)
    col = {n: raw[:, k] for k, n in enumerate(names)}

    keeper = ((col["Finishing"] < 35) & (col["Standing Tackle"] < 35)
              & (col["Dribbling"] < 40))
    outfield = np.where(~keeper)[0]
    stats = [n for n in names if n not in SUMMARIES and n not in GK]
    X = np.column_stack([col[n] for n in stats])

    rng = np.random.default_rng(SEED)
    known = {}
    for i in rng.permutation(outfield)[:BUDGET]:
        try:
            known[int(i)] = label(int(i))["OVR+"]
        except BudgetSpent:
            break
    if len(known) < 10:
        print("Not enough labels available to explain the ratings.")
        print(json.dumps({"stats": []}))
        return

    ids = np.array(list(known))
    y = np.array([known[int(i)] for i in ids], dtype=float)

    full = fit(X[ids], y)
    guess = full(X[outfield])
    cut = np.quantile(guess, LOW_SHARE)
    low = X[outfield][guess <= cut]
    rest = X[outfield][guess > cut]
    typical = np.median(X[outfield], axis=0)

    lost = []
    for _ in range(ROUNDS):
        pick = rng.integers(0, len(ids), len(ids))
        lost.append(points_lost(fit(X[ids][pick], y[pick]), low, typical))
    lost = np.array(lost)
    mean_lost = lost.mean(axis=0)
    order = np.argsort(-mean_lost)
    in_top = np.zeros(len(stats))
    for row in lost:
        in_top[np.argsort(-row)[:3]] += 1
    in_top /= len(lost)

    print(f"Labelled {len(ids)} random outfield players (oracle count: {spent()}).")
    print(f"'Low-rated' means the bottom {LOW_SHARE:.0%} of outfield players by predicted "
          f"rating ({len(low)} players, predicted {cut:.1f} or less).")
    low_labels = y[full(X[ids]) <= cut]
    other_labels = y[full(X[ids]) > cut]
    if len(low_labels) and len(other_labels):
        print(f"True mean rating of labelled players: low group {low_labels.mean():.1f} "
              f"({len(low_labels)} players), others {other_labels.mean():.1f}.")

    print("\nStats most to blame:")
    print(f"{'stat':<20} {'low group':>9} {'others':>7} {'points lost':>12} "
          f"{'in top 3':>9} {'link to OVR':>12}")
    for j in order[:8]:
        link = np.corrcoef(X[ids, j], y)[0, 1] if np.std(X[ids, j]) > 0 else 0.0
        print(f"{stats[j]:<20} {low[:, j].mean():>9.1f} {rest[:, j].mean():>7.1f} "
              f"{mean_lost[j]:>12.2f} {in_top[j]:>8.0%} {link:>+12.2f}")

    top = [stats[j] for j in order[:3]]
    print(f"\nShort answer: low-rated outfield players are held back most by weak "
          f"{top[0]}, then {top[1]} and {top[2]}.")
    print("'Points lost' is the predicted gain from fixing that one stat. Stats overlap "
          "strongly, so credit is shared among them and the order can change.")
    print("'In top 3' shows how often the stat stayed there when the labels were resampled.")
    print("These are links in the data, not proof that training a stat raises a rating.")
    print(f"Goalkeepers ({int(keeper.sum())} players) are rated on different skills "
          "and are not covered here.")
    print(json.dumps({"stats": top}))


if __name__ == "__main__":
    main()
