"""step2.py - Guess a player's overall rating (OVR) from his free stats.

Approach
1. Build FIFA-style position ratings (ST, winger, CAM, CM, CDM, full back,
   CB, GK) from the free attribute columns. A player's overall is close to
   his best position rating, so the best rating is a strong single feature.
2. Label up to 50 training players. To cover the kinds of players we must
   guess, cluster the training pool and the guess pool together, then
   label the training player nearest each cluster centre.
3. Fit a few small models on the labelled players and score each one with
   leave-one-out mean absolute error.
4. Average the two best models and predict OVR for the 200 new players.
"""
import csv
import json
import os

import numpy as np
from sklearn.cluster import KMeans
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from oracle import label, spent, BudgetSpent

DATA = os.path.join("..", "..", "..", "data", "scout1000.csv")
GUESS = os.path.join("..", "..", "..", "data", "guess_reports.csv")
BUDGET = 50
SEED = 0

POSITIONS = {
    "ST": {"Finishing": .18, "Positioning": .13, "Heading Accuracy": .10, "Shot Power": .10,
           "Reactions": .08, "Dribbling": .07, "Ball Control": .10, "Volleys": .02,
           "Long Shots": .03, "Acceleration": .04, "Sprint Speed": .05, "Strength": .05,
           "Short Passing": .05},
    "W": {"Crossing": .09, "Dribbling": .16, "Ball Control": .14, "Short Passing": .09,
          "Acceleration": .07, "Sprint Speed": .06, "Finishing": .10, "Positioning": .07,
          "Reactions": .07, "Agility": .03, "Vision": .06, "Long Shots": .04},
    "CAM": {"Short Passing": .16, "Vision": .14, "Ball Control": .15, "Dribbling": .13,
            "Reactions": .07, "Positioning": .09, "Agility": .03, "Acceleration": .04,
            "Long Shots": .05, "Finishing": .07, "Shot Power": .05},
    "CM": {"Short Passing": .17, "Long Passing": .13, "Vision": .13, "Ball Control": .14,
           "Dribbling": .07, "Reactions": .08, "Interceptions": .05, "Positioning": .06,
           "Standing Tackle": .05, "Long Shots": .04, "Stamina": .06},
    "CDM": {"Short Passing": .14, "Interceptions": .14, "Def Awareness": .14,
            "Standing Tackle": .12, "Long Passing": .10, "Ball Control": .10,
            "Reactions": .07, "Strength": .06, "Aggression": .05, "Sliding Tackle": .05,
            "Stamina": .06, "Vision": .04},
    "FB": {"Sliding Tackle": .14, "Standing Tackle": .11, "Interceptions": .12,
           "Def Awareness": .08, "Crossing": .09, "Stamina": .08, "Reactions": .08,
           "Ball Control": .07, "Short Passing": .07, "Sprint Speed": .07,
           "Heading Accuracy": .04, "Acceleration": .05},
    "CB": {"Def Awareness": .14, "Standing Tackle": .17, "Sliding Tackle": .14,
           "Heading Accuracy": .10, "Strength": .10, "Interceptions": .13,
           "Aggression": .07, "Reactions": .05, "Jumping": .03, "Short Passing": .05,
           "Ball Control": .04},
    "GK": {"GK Diving": .21, "GK Handling": .21, "GK Kicking": .05,
           "GK Positioning": .21, "GK Reflexes": .21, "Reactions": .11},
}


def to_float(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return np.nan


def read(path):
    with open(path, newline="") as f:
        rows = [r for r in csv.reader(f) if r]
    header = [h.strip() for h in rows[0]]
    return header, rows[1:]


def matrix(header, rows, cols):
    idx = {h: k for k, h in enumerate(header)}
    return np.array([[to_float(r[idx[c]]) if idx[c] < len(r) else np.nan for c in cols]
                     for r in rows], dtype=float)


def position_features(X, cols):
    """Return the position ratings plus the best, second best and spread."""
    fi = {c: k for k, c in enumerate(cols)}
    feats, names = [], []
    for pos, w in POSITIONS.items():
        use = {c: v for c, v in w.items() if c in fi}
        if not use:
            continue
        tot = sum(use.values())
        feats.append(sum(X[:, fi[c]] * v for c, v in use.items()) / tot)
        names.append(pos)
    P = np.stack(feats, axis=1)
    srt = np.sort(P, axis=1)
    extra = np.stack([srt[:, -1], srt[:, -2], srt[:, -1] - srt[:, -2]], axis=1)
    return np.hstack([P, extra]), names + ["best", "second", "gap"]


def loo_mae(model, F, y):
    pred = cross_val_predict(model, F, y, cv=LeaveOneOut())
    return float(np.mean(np.abs(pred - y))), pred


def main():
    header, rows = read(DATA)
    goals = [h for h in header if h.endswith("+") or h.endswith("-")]
    free = [h for h in header if h not in goals]
    gheader, grows = read(GUESS)
    X = matrix(header, rows, free)
    G = matrix(gheader, grows, free)

    # Fill missing values with the column means of both files together.
    means = np.nanmean(np.vstack([X, G]), axis=0)
    means = np.where(np.isnan(means), 0.0, means)
    for M in (X, G):
        bad = np.where(np.isnan(M))
        M[bad] = np.take(means, bad[1])

    PX, pnames = position_features(X, free)
    PG, _ = position_features(G, free)
    FX = np.hstack([PX, X])  # full feature set: position ratings + raw stats
    FG = np.hstack([PG, G])

    # Pick whom to label: cluster both pools together on the position
    # features, then label the training player nearest each centre.
    cap = max(0, BUDGET - spent())
    labels = {}

    def buy(i):
        i = int(i)
        if i in labels:
            return True
        if len(labels) >= cap:
            return False
        try:
            r = label(i)
        except BudgetSpent:
            return False
        labels[i] = float(r["OVR+"])
        return True

    sc = StandardScaler().fit(np.vstack([PX, PG]))
    ZX, ZG = sc.transform(PX), sc.transform(PG)
    k = min(cap, len(X)) if cap > 0 else 0
    if k > 0:
        km = KMeans(n_clusters=k, n_init=3, random_state=SEED).fit(np.vstack([ZX, ZG]))
        d = np.linalg.norm(ZX[:, None, :] - km.cluster_centers_[None, :, :], axis=2)
        used = set()
        # Biggest clusters first, so the most common player types are covered.
        sizes = np.bincount(km.labels_, minlength=k)
        for c in np.argsort(-sizes):
            for i in np.argsort(d[:, c]):
                if int(i) not in used:
                    used.add(int(i))
                    buy(i)
                    break
            if len(labels) >= cap:
                break

    L = np.array(sorted(labels))
    y = np.array([labels[i] for i in L])
    print(f"Training players: {len(X)}, guess players: {len(G)}, "
          f"labelled: {len(L)} (oracle spent={spent()})")
    print(f"Labelled OVR range {y.min():.0f}-{y.max():.0f}, mean {y.mean():.1f}")

    alphas = np.logspace(-2, 3, 20)
    best_cols = [pnames.index("best"), pnames.index("second")]
    candidates = {
        "ridge(best+second)": (make_pipeline(StandardScaler(), RidgeCV(alphas=alphas)),
                               PX[:, best_cols], PG[:, best_cols]),
        "ridge(position ratings)": (make_pipeline(StandardScaler(), RidgeCV(alphas=alphas)),
                                    PX, PG),
        "ridge(all features)": (make_pipeline(StandardScaler(), RidgeCV(alphas=alphas)),
                                FX, FG),
        "boosting(position ratings)": (GradientBoostingRegressor(
            n_estimators=150, max_depth=2, learning_rate=0.05, subsample=0.8,
            random_state=SEED), PX, PG),
    }

    print("\nLeave-one-out mean absolute error on labelled players:")
    results = []
    for name, (model, FXc, FGc) in candidates.items():
        mae, _ = loo_mae(model, FXc[L], y)
        results.append((mae, name))
        print(f"  {name:<28} {mae:5.2f}")
    results.sort()
    top = [name for _, name in results[:2]]

    preds = []
    for name in top:
        model, FXc, FGc = candidates[name]
        model.fit(FXc[L], y)
        preds.append(model.predict(FGc))
    guess = np.mean(preds, axis=0)
    guess = np.clip(guess, y.min() - 10, y.max() + 10)

    # Error estimate for the blend.
    blend_loo = np.mean([loo_mae(candidates[n][0], candidates[n][1][L], y)[1] for n in top], axis=0)
    print(f"\nUsing the average of: {', '.join(top)} "
          f"(blend leave-one-out MAE {np.mean(np.abs(blend_loo - y)):.2f})")

    print("\nFirst 10 guesses:")
    for j in range(min(10, len(G))):
        print(f"  guess row {j:>3}: best position rating {PG[j, pnames.index('best')]:.1f} "
              f"-> guessed OVR {guess[j]:.1f}")
    print(f"Guessed OVR range {guess.min():.1f}-{guess.max():.1f}, mean {guess.mean():.1f}")

    print(json.dumps({"guesses": [round(float(v), 2) for v in guess]}))


if __name__ == "__main__":
    main()
