"""step2.py - Guess a player's overall rating (OVR+) from his free stats.

Strategy (label budget: 50 players, no labels exist for the new players):
  1. Read the free columns of the 1,000-player pool and the 200 new players.
  2. Add a few summary features: best face stat, mean of the top 3 face stats,
     mean goalkeeper stat, and a "best role" score (outfield vs keeper).
  3. Choose 50 pool players that cover the data well. Run KMeans with 50
     centres on the pool and the new players together, then label the pool
     player nearest each centre. This way the labels also cover the players
     we must guess.
  4. Fit several candidate models: ridge regression, random forest, extra
     trees, and blends of them. Score each with leave-one-out error on the
     labelled players.
  5. Keep the model with the lowest error, refit it on all 50 labels, and
     predict OVR+ for the 200 new players.
"""
import csv
import json
import os

import numpy as np
from sklearn.cluster import KMeans
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from oracle import label, spent, BudgetSpent

PATH = os.path.join("..", "..", "..", "data", "scout1000.csv")
GUESS_PATH = os.path.join("..", "..", "..", "data", "guess_reports.csv")
BUDGET = 50
SEED = 0
FACE = ["PAC", "SHO", "PAS", "DRI", "DEF", "PHY"]
GK = ["GK Diving", "GK Handling", "GK Kicking", "GK Positioning", "GK Reflexes"]


def load(path):
    with open(path, newline="") as f:
        rows = [r for r in csv.reader(f) if r]
    header = [h.strip() for h in rows[0]]
    data = rows[1:]
    goals = [h for h in header if h.endswith("+") or h.endswith("-")]
    free_idx = [j for j, h in enumerate(header) if h not in goals]
    X = np.array(
        [[float(r[j]) if j < len(r) and r[j].strip() not in ("", "?") else np.nan
          for j in free_idx] for r in data],
        dtype=float,
    )
    return [header[j] for j in free_idx], X


def fill(X, med):
    X = X.copy()
    idx = np.where(np.isnan(X))
    X[idx] = np.take(med, idx[1])
    return X


def engineer(X, cols):
    """Add summary features that track how overall ratings are built."""
    ci = {c: j for j, c in enumerate(cols)}
    face = X[:, [ci[c] for c in FACE if c in ci]]
    gk = X[:, [ci[c] for c in GK if c in ci]]
    srt = np.sort(face, axis=1)[:, ::-1]
    best = srt[:, 0]
    top3 = srt[:, :3].mean(1)
    gk_mean = gk.mean(1) if gk.shape[1] else np.zeros(len(X))
    role = np.maximum(top3, gk_mean)
    extra = [best, top3, gk_mean, role]
    for c in ("Reactions", "Composure"):
        if c in ci:
            extra.append(X[:, ci[c]])
    return np.column_stack([X] + extra)


def main():
    cols, Xp_raw = load(PATH)
    gcols, Xg_raw = load(GUESS_PATH)
    if gcols != cols:  # put the new players' columns in the pool's order
        gi = {c: j for j, c in enumerate(gcols)}
        Xg_raw = np.column_stack(
            [Xg_raw[:, gi[c]] if c in gi else np.full(len(Xg_raw), np.nan)
             for c in cols])
    med = np.nanmedian(np.vstack([Xp_raw, Xg_raw]), axis=0)
    Xp = engineer(fill(Xp_raw, med), cols)
    Xg = engineer(fill(Xg_raw, med), cols)
    n = len(Xp)
    print(f"Pool: {n} players, new players to guess: {len(Xg)}, "
          f"features: {Xp.shape[1]}")

    # ---- 1. choose 50 players that cover pool + new players --------------
    sc = StandardScaler().fit(np.vstack([Xp, Xg]))
    Zp, Zg = sc.transform(Xp), sc.transform(Xg)
    km = KMeans(n_clusters=BUDGET, n_init=10, random_state=SEED).fit(np.vstack([Zp, Zg]))
    chosen = []
    for c in km.cluster_centers_:
        d = np.linalg.norm(Zp - c, axis=1)
        for i in np.argsort(d):
            if int(i) not in chosen:
                chosen.append(int(i))
                break

    labels = {}
    for i in chosen:
        if spent() >= BUDGET and i not in labels:
            break
        try:
            labels[i] = float(label(i)["OVR+"])
        except BudgetSpent:
            break
    L = np.array(sorted(labels))
    y = np.array([labels[i] for i in L])
    print(f"Labelled {len(L)} players (spent={spent()}); "
          f"OVR range {y.min():.0f}-{y.max():.0f}, mean {y.mean():.1f}")

    # ---- 2. compare models by leave-one-out error ------------------------
    XL = Xp[L]
    models = {
        "ridge": make_pipeline(StandardScaler(),
                               RidgeCV(alphas=np.logspace(-2, 4, 40))),
        "rf": RandomForestRegressor(n_estimators=300, random_state=SEED, n_jobs=-1),
        "et": ExtraTreesRegressor(n_estimators=300, random_state=SEED, n_jobs=-1),
    }
    loo = LeaveOneOut()
    preds = {k: cross_val_predict(m, XL, y, cv=loo) for k, m in models.items()}
    combos = {
        "ridge": ["ridge"], "rf": ["rf"], "et": ["et"],
        "ridge+et": ["ridge", "et"], "ridge+rf": ["ridge", "rf"],
        "all": ["ridge", "rf", "et"],
    }
    print("\nLeave-one-out error (MAE) on the labelled players:")
    best_name, best_mae = None, np.inf
    for name, parts in combos.items():
        p = np.mean([preds[k] for k in parts], axis=0)
        mae = float(np.mean(np.abs(p - y)))
        print(f"  {name:>9}: {mae:.3f}")
        if mae < best_mae:
            best_name, best_mae = name, mae
    print(f"Chosen model: {best_name} (LOO MAE {best_mae:.3f})")

    # ---- 3. refit on all labels and guess the new players ----------------
    out = []
    for k in combos[best_name]:
        out.append(models[k].fit(XL, y).predict(Xg))
    guesses = np.mean(out, axis=0)
    guesses = [round(float(v), 2) for v in guesses]

    print("\nFirst 10 guesses (row in guess_reports.csv, guessed OVR+):")
    for i, g in enumerate(guesses[:10]):
        print(f"  {i:>3}: {g:.1f}")
    print(f"Guesses: {len(guesses)}, mean {np.mean(guesses):.1f}, "
          f"min {min(guesses):.1f}, max {max(guesses):.1f}")
    print(f"Labels used: {spent()} / {BUDGET}")
    print(json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
