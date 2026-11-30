"""Step 9: spot reports that look like they contain a data entry error.

A value is suspicious if it is impossible (outside the allowed scale, not a whole
number, not a number) or if it clashes with the same player's other stats. For
the second check, each stat is predicted from the player's other stats, learned
from scout1000.csv. A large miss, compared with the usual miss for that stat,
is a warning sign. Goalkeepers and outfield players are checked separately.
No labels are needed: only free columns are used.
"""
import csv
import json

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATA = "../../../data/scout1000.csv"
SUSPECTS = "../../../data/suspect_reports.csv"
GK_COLS = ["GK Diving", "GK Handling", "GK Kicking", "GK Positioning", "GK Reflexes"]
STARS = ["Weak foot", "Skill moves"]       # 1 to 5 scale
KEY = ["Dribbling", "Standing Tackle", "Finishing"]
TOP = 10
IMPOSSIBLE = 1000.0
SEED = 1


def read(path):
    """Free columns as numbers (NaN if unusable), plus any unreadable text."""
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = [r for r in csv.reader(f) if r]
    header, body = [h.strip() for h in rows[0]], rows[1:]
    names = [h for h in header if not h.endswith(("+", "-"))]
    X = np.full((len(body), len(names)), np.nan)
    bad_text = {}
    for i, row in enumerate(body):
        for j, name in enumerate(names):
            k = header.index(name)
            text = row[k].strip() if k < len(row) else ""
            try:
                X[i, j] = float(text)
            except ValueError:
                if text not in ("", "?"):
                    bad_text[(i, j)] = text
    return names, X, bad_text


def keepers(names, X):
    """Two of three very low outfield skills, so one typo cannot switch group."""
    low = sum((X[:, names.index(n)] < 35).astype(int) for n in KEY)
    return low >= 2


def limits(name):
    return (1, 5) if name in STARS else (1, 99)


class Checker:
    """Predicts each stat of one group of players from their other stats."""

    def __init__(self, names, pool, cols):
        self.cols = cols
        self.names = [names[j] for j in cols]
        P = pool[:, cols]
        self.whole = np.array([
            np.mean(c[~np.isnan(c)] == np.round(c[~np.isnan(c)])) > 0.99
            for c in P.T])
        for j, name in enumerate(self.names):
            lo, hi = limits(name)
            P[(P[:, j] < lo) | (P[:, j] > hi), j] = np.nan
        self.median = np.nanmedian(P, axis=0)
        P = np.where(np.isnan(P), self.median, P)

        self.models, scales, residuals = [], [], []
        folds = KFold(5, shuffle=True, random_state=SEED)
        for j, name in enumerate(self.names):
            A, y = np.delete(P, j, axis=1), P[:, j]
            trees = ExtraTreesRegressor(
                n_estimators=60, min_samples_leaf=2, max_features=0.6,
                bootstrap=True, oob_score=True, random_state=SEED).fit(A, y)
            ridge = make_pipeline(StandardScaler(),
                                  RidgeCV(alphas=np.logspace(-2, 3, 20)))
            held = cross_val_predict(ridge, A, y, cv=folds)
            ridge.fit(A, y)
            res = y - (trees.oob_prediction_ + held) / 2
            floor = 0.8 if name in STARS else 2.0
            scales.append(max(np.quantile(np.abs(res), 0.9) / 1.645, floor))
            residuals.append(res)
            self.models.append((trees, ridge))
        self.scale = np.array(scales)
        self.pool_worst = (np.abs(np.array(residuals).T) / self.scale).max(axis=1)

    def expected(self, rows):
        out = np.zeros_like(rows)
        for j, (trees, ridge) in enumerate(self.models):
            A = np.delete(rows, j, axis=1)
            out[:, j] = (trees.predict(A) + ridge.predict(A)) / 2
        return out

    def check(self, values):
        """Return (impossible cells, filled row values) for the players given."""
        V = values[:, self.cols]
        impossible = np.zeros(V.shape, dtype=bool)
        for j, name in enumerate(self.names):
            lo, hi = limits(name)
            v = V[:, j]
            impossible[:, j] = (v < lo) | (v > hi)
            if self.whole[j]:
                impossible[:, j] |= ~np.isnan(v) & (v != np.round(v))
        filled = np.where(np.isnan(V) | impossible, self.median, V)
        return impossible, filled

    def culprit(self, row, expected, usable):
        """Which single stat, if corrected, makes the whole report fit best?"""
        z = np.where(usable, np.abs(row - expected) / self.scale, 0)
        cand = np.argsort(-z)[:5]
        variants = np.tile(row, (len(cand), 1))
        for k, j in enumerate(cand):
            variants[k, j] = expected[j]
        new_z = np.abs(variants - self.expected(variants)) / self.scale
        new_z = np.where(usable, np.minimum(new_z, 15), 0)
        for k, j in enumerate(cand):
            new_z[k, j] = 0
        best = int(np.argmin((new_z ** 2).sum(axis=1)))
        return int(cand[best])


def main():
    names, pool, _ = read(DATA)
    new_names, new, bad_text = read(SUSPECTS)
    order = [new_names.index(n) for n in names]
    new = new[:, order]
    text_cells = {(i, order.index(j)): t for (i, j), t in bad_text.items()
                  if j in order}

    pool_gk, new_gk = keepers(names, pool), keepers(names, new)
    score = np.zeros(len(new))
    reason = [""] * len(new)
    pool_worst = []

    for is_gk in (False, True):
        # outfield keeper stats are filler, so they are not used for outfield
        cols = [j for j, n in enumerate(names) if is_gk or n not in GK_COLS]
        checker = Checker(names, pool[pool_gk == is_gk].copy(), cols)
        pool_worst.extend(checker.pool_worst)
        ids = np.flatnonzero(new_gk == is_gk)
        if len(ids) == 0:
            continue
        impossible, filled = checker.check(new[ids])
        expected = checker.expected(filled)
        usable = ~np.isnan(new[np.ix_(ids, cols)]) & ~impossible
        z = np.where(usable, np.abs(filled - expected) / checker.scale, 0)
        for k, i in enumerate(ids):
            score[i] = z[k].max()

        shortlist = np.argsort(-z.max(axis=1))[:2 * TOP]
        for k in shortlist:
            j = checker.culprit(filled[k], expected[k], usable[k])
            reason[ids[k]] = (
                f"{checker.names[j]} is {filled[k, j]:.0f}, other stats suggest "
                f"about {expected[k, j]:.0f}")

        for k, i in enumerate(ids):
            wrong = np.flatnonzero(impossible[k])
            if len(wrong):
                score[i] += IMPOSSIBLE * len(wrong)
                reason[i] = "impossible value: " + ", ".join(
                    f"{checker.names[j]} = {new[i, cols[j]]:g}" for j in wrong)

    for (i, j), text in text_cells.items():
        score[i] += IMPOSSIBLE
        reason[i] = f"not a number: {names[j]} = {text!r}"

    # unusual enough that only about 1 in 100 reference players reach it
    cut = float(np.quantile(pool_worst, 0.99))
    ranked = [int(i) for i in np.argsort(-score, kind="stable")]
    picks = [i for i in ranked if score[i] > cut][:TOP]
    clear = bool(picks)
    if not picks:
        picks = ranked[:1]

    print(f"Checked {len(new)} reports against {len(pool)} reference players "
          "(no labels used).")
    print(f"Misfit = miss divided by the usual miss for that stat. "
          f"Warning level: {cut:.1f}.\n")
    if not clear:
        print("No report is clearly wrong; the least consistent one is shown.\n")
    print("rank  row  misfit      what looks wrong")
    for rank, i in enumerate(picks, 1):
        shown = "impossible" if score[i] >= IMPOSSIBLE else f"{score[i]:.1f}"
        print(f"{rank:4d} {i:4d}  {shown:10s}  {reason[i]}")

    blanks = int(np.isnan(new[:, [n not in GK_COLS for n in names]]).any(axis=1).sum())
    print(f"\nReports with at least one missing or unreadable stat: {blanks}.")
    print("These are suspects to verify against the source, not proven errors. A "
          "rare but real\nplayer can look odd, and small typos can go unnoticed. "
          "The named stat is a best guess.")
    print(json.dumps({"suspects": picks}))


if __name__ == "__main__":
    main()
