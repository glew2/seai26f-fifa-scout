"""Step 9: spot scouting reports that look like they contain a data entry error.

No labels are needed. The 1,000 known players show how the free stats normally fit
together. Each stat of a new report is predicted from his other stats, and a value far
from its prediction (compared with the usual miss for that stat) is suspicious.
Impossible values (outside the scale, unreadable, odd fractions) count first.
"""
import csv
import json

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold

DATA = "../../../data/scout1000.csv"
SUSPECTS = "../../../data/suspect_reports.csv"
TOP = 10
TREES = 60
SEED = 1
SMALL = ["Weak foot", "Skill moves"]  # 1 to 5 stars; all other stats run from 1 to 99


def read(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.reader(f))
    return [n.strip() for n in rows[0]], [row for row in rows[1:] if row]


def parse(header, body, names):
    """Numbers (NaN if missing or unreadable) and a list of unreadable cells."""
    where = {n: j for j, n in enumerate(header)}
    X = np.full((len(body), len(names)), np.nan)
    unreadable = []
    for i, row in enumerate(body):
        for k, name in enumerate(names):
            j = where.get(name)
            text = row[j].strip() if j is not None and j < len(row) else ""
            if text in ("", "?"):
                continue
            try:
                value = float(text)
            except ValueError:
                value = np.nan
            if np.isfinite(value):
                X[i, k] = value
            else:
                unreadable.append((i, k, text))
    return X, unreadable


def keepers(X, names):
    col = {n: X[:, k] for k, n in enumerate(names)}
    return ((col["Finishing"] < 35) & (col["Standing Tackle"] < 35)
            & (col["Dribbling"] < 40))


def learn(X, group, names):
    """For every stat: a predictor from the other stats and its usual miss per group."""
    models = []
    scale = np.zeros((2, X.shape[1]))
    for j, name in enumerate(names):
        others = np.delete(np.arange(X.shape[1]), j)
        A = np.column_stack([X[:, others], group])
        y = X[:, j]
        trees = ExtraTreesRegressor(
            n_estimators=TREES, max_features=0.7, min_samples_leaf=2,
            bootstrap=True, oob_score=True, random_state=SEED).fit(A, y)

        # A separate linear model for keepers and outfield players.
        linear, held = {}, np.zeros(len(y))
        for g in (False, True):
            rows = np.where(group == g)[0]
            if len(rows) < 20:
                rows_fit = np.arange(len(y))
                linear[g] = RidgeCV(alphas=np.logspace(-2, 3, 20)).fit(A[rows_fit], y)
                held[rows] = linear[g].predict(A[rows]) if len(rows) else 0
                continue
            folds = KFold(n_splits=5, shuffle=True, random_state=SEED)
            for train, test in folds.split(rows):
                model = RidgeCV(alphas=np.logspace(-2, 3, 20))
                model.fit(A[rows[train]], y[rows[train]])
                held[rows[test]] = model.predict(A[rows[test]])
            linear[g] = RidgeCV(alphas=np.logspace(-2, 3, 20)).fit(A[rows], y[rows])

        miss = np.abs(y - (trees.oob_prediction_ + held) / 2)
        floor = 0.6 if name in SMALL else 2.0
        for g in (0, 1):
            part = miss[group == bool(g)]
            if len(part) < 20:
                part = miss
            scale[g, j] = max(np.quantile(part, 0.9) / 1.645, floor)
        models.append((others, trees, linear, (trees.oob_prediction_ + held) / 2))
    return models, scale


def expect(models, X, group):
    """Predicted value of every stat of every row, from that row's other stats."""
    P = np.zeros_like(X)
    for j, (others, trees, linear, _) in enumerate(models):
        A = np.column_stack([X[:, others], group])
        lin = np.zeros(len(X))
        for g in (False, True):
            if np.any(group == g):
                lin[group == g] = linear[g].predict(A[group == g])
        P[:, j] = (trees.predict(A) + lin) / 2
    return P


def row_score(z):
    """Mostly the single worst cell, with a little weight on the next two."""
    top = np.sort(z, axis=1)[:, ::-1]
    return top[:, 0] + 0.25 * (top[:, 1] + top[:, 2])


def main():
    header, body = read(DATA)
    names = [n for n in header if not n.endswith(("+", "-"))]
    raw, _ = parse(header, body, names)
    medians = np.nanmedian(raw, axis=0)
    X = np.where(np.isnan(raw), medians, raw)
    group = keepers(X, names)
    models, scale = learn(X, group, names)

    new_header, new_body = read(SUSPECTS)
    raw_new, unreadable = parse(new_header, new_body, names)
    missing = np.isnan(raw_new)
    Y = np.where(missing, medians, raw_new)
    group_new = keepers(Y, names)

    P = expect(models, Y, group_new)
    S = scale[group_new.astype(int)]
    z = np.where(missing, 0.0, np.abs(Y - P) / S)

    # How unusual do the known players look? This sets the bar for "suspicious".
    known_P = np.column_stack([m[3] for m in models])
    reference = row_score(np.abs(X - known_P) / scale[group.astype(int)])
    bar = float(np.quantile(reference, 0.99))

    # Impossible values.
    low = np.ones(len(names))
    high = np.array([5.0 if n in SMALL else 99.0 for n in names])
    whole = np.mean(np.abs(X - np.rint(X)) < 1e-6, axis=0) > 0.995
    impossible = {}
    for i in range(len(Y)):
        for j in range(len(names)):
            if missing[i, j]:
                continue
            value = Y[i, j]
            if value < low[j] or value > high[j]:
                impossible.setdefault(i, []).append(
                    (j, f"{names[j]} = {value:g} is outside {low[j]:g} to {high[j]:g}"))
            elif whole[j] and abs(value - round(value)) > 1e-6:
                impossible.setdefault(i, []).append(
                    (j, f"{names[j]} = {value:g} is a fraction in a whole-number stat"))
    for i, j, text in unreadable:
        impossible.setdefault(i, []).append((j, f"{names[j]} = '{text}' is not a number"))

    score = row_score(z)
    hard = np.array([i in impossible for i in range(len(Y))])
    order = np.lexsort((-score, ~hard))
    suspects = [int(i) for i in order if hard[i] or score[i] > bar][:TOP]
    if not suspects and len(order):
        suspects = [int(order[0])]
        print("No report passes the bar; showing only the most unusual one.")

    # Which one cell explains the oddness? Replace candidates by their expected value
    # and see which repair makes the whole row look most normal.
    culprit = {}
    for i in suspects:
        cells = [int(j) for j in np.argsort(-z[i])[:6]]
        trial = np.repeat(Y[i:i + 1], len(cells), axis=0)
        for k, j in enumerate(cells):
            trial[k, j] = P[i, j]
        g = np.repeat(group_new[i], len(cells))
        zt = np.abs(trial - expect(models, trial, g)) / S[i]
        zt[:, missing[i]] = 0
        left = np.sum(np.maximum(zt - 2, 0) ** 2, axis=1)
        culprit[i] = cells[int(np.argmin(left))]

    print(f"Checked {len(Y)} new reports against {len(X)} known players (no labels bought).")
    print(f"Bar for suspicion: score {bar:.1f} (only 1% of known players score higher).")
    print("\nMost suspicious reports first:")
    for rank, i in enumerate(suspects, 1):
        print(f"\n{rank:>2}. row {i} (score {score[i]:.1f}, "
              f"{'goalkeeper' if group_new[i] else 'outfield'})")
        if i in impossible:
            for _, note in impossible[i]:
                print(f"    impossible value: {note}")
        else:
            j = culprit[i]
            print(f"    check {names[j]}: reported {Y[i, j]:g}, other stats suggest about "
                  f"{P[i, j]:.0f} ({z[i, j]:.1f} times the usual miss)")

    if suspects:
        print(f"\nStart with row {suspects[0]}.")
    print("An unusual value is not proof of an error: a rare but real player can look "
          "the same. Verify against the original report.")
    print("Small slips that still fit the other stats cannot be detected this way.")
    print(json.dumps({"suspects": suspects}))


if __name__ == "__main__":
    main()
