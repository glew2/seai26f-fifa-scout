"""Step 4: as new scouting reports arrive one at a time, say at once who deserves a closer look.

"Worth a closer look" means the same as in step 1: a good and young player (high OVR+,
low Age-). Models learn both from at most 50 labelled players of scout1000.csv. A new
player is flagged if his predicted score reaches the level of the top tenth of the
1,000 known players. The bar is fixed before the first report, so no decision depends
on later reports.
"""
import csv
import json

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold

import step1
from step2 import features
from oracle import spent

STREAM = "../../../data/stream_reports.csv"
TOP_SHARE = 0.10
SEED = 1
GOALS = ("OVR+", "Age-")


def feature_names(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        header = next(csv.reader(f))
    return [n.strip() for n in header if not n.strip().endswith(("+", "-"))]


def reports(path, names, medians):
    """Yield one report at a time; gaps are filled from scout1000 medians only."""
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        where = {n.strip(): j for j, n in enumerate(next(reader))}
        for row in reader:
            if not row:
                continue
            x = medians.copy()
            for k, name in enumerate(names):
                text = row[where[name]].strip()
                if text not in ("", "?"):
                    x[k] = float(text)
            yield x


def fit(F, y):
    """A blend of a linear model and a tree model."""
    centre, spread = F.mean(axis=0), F.std(axis=0) + 1e-9
    ridge = RidgeCV(alphas=np.logspace(-1, 3, 25)).fit((F - centre) / spread, y)
    trees = ExtraTreesRegressor(
        n_estimators=60, max_features=0.5, random_state=SEED).fit(F, y)

    def predict(G):
        return (ridge.predict((G - centre) / spread) + trees.predict(G)) / 2

    return predict


def typical_error(F, y):
    pred = np.empty(len(y))
    folds = KFold(n_splits=min(10, len(y)), shuffle=True, random_state=SEED)
    for train, test in folds.split(F):
        pred[test] = fit(F[train], y[train])(F[test])
    return float(np.mean(np.abs(pred - y)))


def main():
    X = step1.load(step1.DATA)
    names = feature_names(step1.DATA)
    medians = np.median(X, axis=0)

    known = {}
    for i in step1.initial_rows(X):
        if not step1.buy(i, known):
            break
    if known:
        step1.acquire(X, known)
    if len(known) < 10:
        print("Not enough labels available to judge new players.")
        print(json.dumps({"flagged": []}))
        return

    ids = list(known)
    F = features(X, names)
    y = {g: np.array([known[i][g] for i in ids], dtype=float) for g in GOALS}
    model = {g: fit(F[ids], y[g]) for g in GOALS}

    pool = step1.scores(model["OVR+"](F), model["Age-"](F), known)
    bar = float(np.quantile(pool, 1 - TOP_SHARE))

    print(f"Learned from {len(ids)} labelled players (oracle count: {spent()}).")
    for g in GOALS:
        print(f"Typical error predicting {g} (cross-validation): "
              f"{typical_error(F[ids], y[g]):.1f}; always guessing the average: "
              f"{np.mean(np.abs(y[g] - y[g].mean())):.1f}")
    print(f"Bar: score {bar:.3f}, the top {TOP_SHARE:.0%} of predicted scores "
          f"among the {len(X)} known players.")
    print("\nDecisions, in arrival order (OVR and age are predictions, not facts):")

    flagged, total = [], 0
    for row, x in enumerate(reports(STREAM, names, medians)):
        f = features(x[None, :], names)
        ovr, age = model["OVR+"](f), model["Age-"](f)
        score = float(step1.scores(ovr, age, known)[0])
        look = score >= bar
        if look:
            flagged.append(row)
        total += 1
        print(f"  report {row:>3}: OVR ~{ovr[0]:4.1f}, age ~{age[0]:4.1f}, "
              f"score {score:.3f} -> {'CLOSER LOOK' if look else 'pass'}", flush=True)

    print(f"\nFlagged {len(flagged)} of {total} reports.")
    print("Treat a flag as a reason to check the player, not as proof that he is good. "
          "Players near the bar could fall on either side.")
    print(json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
