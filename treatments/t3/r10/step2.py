"""
step2.py - "Guess a player's overall rating from his stats"

Approach:
  1. Read the free columns for the 1,000 labellable players and the 200 new
     players in guess_reports.csv. Add a few summary features that track how
     overall ratings are usually built: best face stats, top-3 average, and
     the goalkeeper block.
  2. Spend the 50 labels on a spread-out sample. Run k-means on the
     standardised features of the pool plus the guess set, then label the
     pool player nearest each cluster centre. This covers the kinds of
     players we must guess, including goalkeepers.
  3. Fit two models on those labels: a ridge regression and an extra-trees
     ensemble. Score each one, and a blend of both, with leave-one-out
     cross-validation. Keep whichever has the lowest error.
  4. Predict OVR+ for the 200 new players and print the predictions.
"""
import csv
import json
import os

import numpy as np
from sklearn.cluster import KMeans
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import LeaveOneOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from oracle import label, spent, BudgetSpent

BUDGET = 50
RNG = 42


def find_file(name):
    rel = os.path.join("..", "..", "..", "data", name)
    for base in (os.getcwd(), os.path.dirname(os.path.abspath(__file__))):
        p = os.path.normpath(os.path.join(base, rel))
        if os.path.exists(p):
            return p
    return rel


def load(path):
    with open(path, newline="") as f:
        rows = [r for r in csv.reader(f) if r]
    header = [h.strip() for h in rows[0]]
    data = rows[1:]
    goal_idx = [i for i, h in enumerate(header) if h.endswith("+") or h.endswith("-")]
    free_idx = [i for i in range(len(header)) if i not in goal_idx]
    X = np.array(
        [[float(r[i]) if i < len(r) and r[i].strip() not in ("", "?") else np.nan
          for i in free_idx] for r in data],
        dtype=float,
    )
    return [header[i] for i in free_idx], X


def impute(X, med):
    X = X.copy()
    r, c = np.where(np.isnan(X))
    X[r, c] = med[c]
    return X


def engineer(X, names):
    col = {n: i for i, n in enumerate(names)}
    face = [col[n] for n in ("PAC", "SHO", "PAS", "DRI", "DEF", "PHY") if n in col]
    gk = [col[n] for n in names if n.startswith("GK")]
    extra = []
    if face:
        F = np.sort(X[:, face], axis=1)[:, ::-1]
        extra += [F[:, 0], F[:, :3].mean(1), F.mean(1)]
    if gk:
        G = X[:, gk]
        extra += [G.mean(1), G.max(1)]
    if face and gk:
        extra += [np.maximum(F[:, :3].mean(1), G.mean(1))]
    outfield = [i for i in range(X.shape[1]) if i not in face + gk]
    if outfield:
        O = np.sort(X[:, outfield], axis=1)[:, ::-1]
        extra += [O[:, :5].mean(1), O[:, :10].mean(1)]
    return np.column_stack([X] + extra) if extra else X


def main():
    names, Xp = load(find_file("scout1000.csv"))
    gnames, Xg = load(find_file("guess_reports.csv"))
    # line up the guess columns with the pool columns by name
    gpos = {n: i for i, n in enumerate(gnames)}
    Xg = np.column_stack([Xg[:, gpos[n]] if n in gpos else np.full(len(Xg), np.nan)
                          for n in names])
    med = np.nanmedian(np.vstack([Xp, Xg]), axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    Xp, Xg = impute(Xp, med), impute(Xg, med)
    Fp, Fg = engineer(Xp, names), engineer(Xg, names)
    print(f"Pool: {len(Fp)} players, guess set: {len(Fg)} players, "
          f"{Fp.shape[1]} features")

    sc = StandardScaler().fit(np.vstack([Fp, Fg]))
    Sp, Sg = sc.transform(Fp), sc.transform(Fg)

    # ---- choose who to label: spread across pool + guess space ----
    k = BUDGET
    km = KMeans(n_clusters=k, n_init=4, random_state=RNG).fit(np.vstack([Sp, Sg]))
    chosen = []
    for c in km.cluster_centers_:
        for j in np.argsort(((Sp - c) ** 2).sum(1)):
            if int(j) not in chosen:
                chosen.append(int(j))
                break

    y = {}
    for j in chosen:
        if len(y) >= BUDGET:
            break
        try:
            y[j] = float(label(j)["OVR+"])
        except BudgetSpent:
            break
    idx = np.array(sorted(y))
    Y = np.array([y[i] for i in idx])
    print(f"Labels bought: {spent()} / {BUDGET}; "
          f"OVR range {Y.min():.0f}-{Y.max():.0f}")

    # ---- model selection by leave-one-out cross-validation ----
    def ridge():
        return make_pipeline(StandardScaler(),
                             RidgeCV(alphas=np.logspace(-2, 3, 30)))

    def trees():
        return ExtraTreesRegressor(n_estimators=200, random_state=RNG, n_jobs=-1)

    Xl = Fp[idx]
    pr, pt = np.zeros(len(idx)), np.zeros(len(idx))
    for tr, te in LeaveOneOut().split(Xl):
        pr[te] = ridge().fit(Xl[tr], Y[tr]).predict(Xl[te])
        pt[te] = trees().fit(Xl[tr], Y[tr]).predict(Xl[te])
    best_w, best_mae = 1.0, np.inf
    for w in np.linspace(0, 1, 11):
        mae = np.abs(w * pr + (1 - w) * pt - Y).mean()
        print(f"  ridge weight {w:.1f}: LOO MAE {mae:.2f}")
        if mae < best_mae:
            best_w, best_mae = w, mae
    print(f"Chosen blend: {best_w:.1f} ridge + {1 - best_w:.1f} trees "
          f"(LOO MAE {best_mae:.2f})")

    # ---- final fit and guesses ----
    mr, mt = ridge().fit(Xl, Y), trees().fit(Xl, Y)
    guesses = best_w * mr.predict(Fg) + (1 - best_w) * mt.predict(Fg)
    lo, hi = Y.min() - 10, Y.max() + 10
    guesses = np.clip(guesses, lo, hi)

    print("\nFirst 10 guesses (row: OVR+):")
    for i, g in enumerate(guesses[:10]):
        print(f"  {i:>3}: {g:.1f}")
    print(f"Mean guess {guesses.mean():.1f}, min {guesses.min():.1f}, "
          f"max {guesses.max():.1f}")
    print(json.dumps({"guesses": [round(float(g), 2) for g in guesses]}))


if __name__ == "__main__":
    main()
