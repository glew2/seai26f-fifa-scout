"""Step 9: spot players whose stats look like a data entry error. No labels are needed.

Two kinds of check, both learned from scout1000.csv (assumed to be mostly correct):
1. Impossible values: blanks, text, numbers outside the scale, fractions where whole
   numbers are expected.
2. Values that clash with the rest of the player's stats: each stat is predicted from
   his other stats, and a miss far larger than usual is suspicious.
Goalkeepers and outfield players are checked separately.
"""
import csv
import json

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

DATA = "../../../data/scout1000.csv"
NEW = "../../../data/suspect_reports.csv"
SEED = 1
MAX_SUSPECTS = 10
MIN_THRESHOLD = 4.0   # a miss must be at least this many times the usual size
HARD = 1000.0         # score for an impossible value
SUMMARY = ["PAC", "SHO", "PAS", "DRI", "DEF", "PHY"]
SMALL = ["Weak foot", "Skill moves"]  # 1 to 5 scale, only range-checked
GK_COLS = ["GK Diving", "GK Handling", "GK Kicking", "GK Positioning", "GK Reflexes"]
OUTFIELD_SIGNS = ["Finishing", "Dribbling", "Standing Tackle", "Sliding Tackle",
                  "Crossing", "Volleys", "Positioning"]


def to_float(text):
    try:
        return float(text)
    except (TypeError, ValueError):
        return np.nan


def load(path, names=None):
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if names is None:
        names = [c for c in rows[0] if not c.endswith(("+", "-"))]
    return np.array([[to_float(r.get(c)) for c in names] for r in rows]), names


def keepers(M, names):
    """Keepers have very low outfield skills; the median resists a single wrong value."""
    S = M[:, [names.index(c) for c in OUTFIELD_SIGNS]]
    return np.nanmedian(S, axis=1) < 30


class Checker:
    """Predicts every stat of one group (keepers or outfield) from the other stats."""

    def __init__(self, R, names, keeper):
        self.names = names
        self.keeper = keeper
        self.fill = np.array([np.median(c[~np.isnan(c)]) if (~np.isnan(c)).any() else 50.0
                              for c in R.T])
        # Columns that are always present / always whole numbers in the reference data.
        self.required = ~np.isnan(R).any(axis=0)
        self.whole = np.array([np.all(c[~np.isnan(c)] == np.round(c[~np.isnan(c)]))
                               for c in R.T])
        X = self.clean(R)
        used = [j for j, c in enumerate(names) if keeper or c not in GK_COLS]
        self.targets = [j for j in used if names[j] not in SMALL]
        self.models, self.scale = {}, {}
        oof = np.zeros((len(R), len(names)))
        folds = list(KFold(5, shuffle=True, random_state=SEED).split(X))
        for j in self.targets:
            summary = names[j] in SUMMARY
            inputs = [k for k in used
                      if k != j and not (summary and names[k] in SUMMARY)]
            for train, test in folds:
                model = self.fit(X[np.ix_(train, inputs)], X[train, j], summary)
                oof[test, j] = self.apply(model, X[np.ix_(test, inputs)])
            miss = np.abs(X[:, j] - oof[:, j])
            self.scale[j] = max(1.0, float(np.quantile(miss, 0.95)) / 1.96)
            self.models[j] = (inputs, self.fit(X[:, inputs], X[:, j], summary))
        z = np.zeros_like(oof)
        for j in self.targets:
            z[:, j] = np.abs(X[:, j] - oof[:, j]) / self.scale[j]
        self.usual = z.max(axis=1)  # largest miss of each reference player

    def clean(self, M):
        X = np.where(np.isnan(M), self.fill, M)
        return np.clip(X, 1, 99)

    def fit(self, A, y, summary):
        models = [Ridge(alpha=1.0 if summary else 10.0).fit(A, y)]
        # Summary stats are near-exact formulas, so the linear model alone is best there.
        if not summary and not self.keeper:
            models.append(ExtraTreesRegressor(n_estimators=30, min_samples_leaf=2,
                                              max_features=0.5,
                                              random_state=SEED).fit(A, y))
        return models

    def apply(self, models, A):
        return np.mean([m.predict(A) for m in models], axis=0)

    def misses(self, M):
        """Size of each stat's miss (in usual-miss units) and the expected values."""
        X = self.clean(M)
        pred, z = X.copy(), np.zeros_like(X)
        for j in self.targets:
            inputs, model = self.models[j]
            pred[:, j] = self.apply(model, X[:, inputs])
            value = np.where(np.isnan(M[:, j]), pred[:, j], M[:, j])
            z[:, j] = np.abs(value - pred[:, j]) / self.scale[j]
        return z, pred

    def impossible(self, row):
        found = []
        for j, name in enumerate(self.names):
            v = row[j]
            if np.isnan(v):
                if self.required[j]:
                    found.append((j, "is blank or not a number"))
                continue
            top = 5 if name in SMALL else 99
            if v < 1 or v > top:
                found.append((j, f"= {v:g} is outside 1-{top}"))
            elif self.whole[j] and v != round(v):
                found.append((j, f"= {v:g} should be a whole number"))
        return found

    def blame(self, row):
        """Find the one stat whose correction best explains all the clashes in a row."""
        z, pred = self.misses(row[None, :])
        candidates = [int(j) for j in np.argsort(-z[0])[:5]]
        trials = np.repeat(row[None, :], len(candidates), axis=0)
        for t, j in enumerate(candidates):
            trials[t, j] = pred[0, j]
        after, fixed = self.misses(trials)
        left = (np.maximum(after - 2.0, 0.0) ** 2).sum(axis=1)
        t = int(np.argmin(left))
        j = candidates[t]
        return j, float(fixed[t, j]), float(after[t].max())


def main():
    R, names = load(DATA)
    M, _ = load(NEW, names)
    ref_keeper, new_keeper = keepers(R, names), keepers(M, names)

    checkers = {k: Checker(R[ref_keeper == k], names, k) for k in (False, True)}
    usual = np.concatenate([c.usual for c in checkers.values()])
    threshold = max(MIN_THRESHOLD, float(np.quantile(usual, 0.99)))

    scores = np.zeros(len(M))
    hard = {}
    for k, checker in checkers.items():
        where = np.flatnonzero(new_keeper == k)
        if len(where) == 0:
            continue
        z, _ = checker.misses(M[where])
        scores[where] = z.max(axis=1)
        for i in where:
            found = checker.impossible(M[i])
            if found:
                hard[int(i)] = found
                scores[i] += HARD * len(found)

    order = [int(i) for i in np.argsort(-scores, kind="stable")]
    suspects = [i for i in order if scores[i] > threshold][:MAX_SUSPECTS]
    clear = bool(suspects)
    if not clear:
        suspects = order[:1]

    print(f"Checked {len(M)} reports against {len(R)} reference players. No labels bought.")
    print(f"A stat is suspicious if it is impossible, or misses what the player's other "
          f"stats suggest by more than {threshold:.1f} times the usual miss.")
    if not clear:
        print("No report clearly stands out; the one shown is only the most unusual.")
    print(f"\n{'rank':>4} {'row':>4}  what looks wrong")
    for rank, i in enumerate(suspects, 1):
        checker = checkers[bool(new_keeper[i])]
        if i in hard:
            text = "; ".join(f"{names[j]} {why}" for j, why in hard[i][:3])
            text = "IMPOSSIBLE: " + text
        else:
            j, expected, remaining = checker.blame(M[i])
            text = (f"{names[j]} = {M[i, j]:g}, other stats suggest about {expected:.0f} "
                    f"(clash score {scores[i]:.1f})")
            if remaining > threshold:
                text += "; other stats clash too, check the whole report"
        print(f"{rank:>4} {i:>4}  {text}")

    print(f"\nPlayer to check first: row {suspects[0]} of suspect_reports.csv.")
    print("These are suspicions, not proof: an unusual player can look like a typo. "
          "Confirm against the original report. Small errors may go unnoticed.")
    print(json.dumps({"suspects": suspects}))


if __name__ == "__main__":
    main()
