"""step8.py - Which one stat should each youngster work on to raise his rating most?

Ask: "Which one stat should this youngster work on to raise his rating the most?"
Youngsters: scout1000.csv rows 8, 263, 311, 398, 433, 443, 466, 477, 501, 899.

Approach
1. Features: the detailed attribute columns (Finishing, Short Passing, ...)
   plus FIFA-style position ratings built from them (as in steps 2, 4, 6, 7).
   The headline stats (PAC, SHO, PAS, DRI, DEF, PHY) are summaries of the
   detailed stats, so they are not used as features or advice. Training one
   detailed stat should move them anyway. Weak foot and Skill moves are on a
   1-5 scale, so they are kept as features but never given as advice.
2. Spend up to 50 oracle labels:
   - the 10 youngsters themselves, so each one's current OVR is verified;
   - their nearest look-alikes, so the models are accurate where it matters;
   - diverse players (nearest each k-means centre) for the rest of the pool.
3. Three estimates of the OVR gain from training one stat by +5 points
   (capped at 99), with everything else unchanged:
   a. Structural: the change in the player's best position rating, scaled
      by the slope of OVR on that rating, fitted on the labelled players.
   b. Ridge regression on position ratings plus detailed stats.
   c. Random forest on the same features.
   The position ratings are recomputed after each change.
   The three gains are averaged, and the stat with the largest gain is the
   advice.
4. Goalkeepers are advised only on GK skills and Reactions. Outfield players
   are advised only on outfield skills.
"""
import csv
import json
import os

import numpy as np
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from oracle import label, spent, BudgetSpent

DATA = os.path.join("..", "..", "..", "data", "scout1000.csv")
YOUNGSTERS = [8, 263, 311, 398, 433, 443, 466, 477, 501, 899]
BUDGET = 50
N_NEIGH = 2          # look-alikes per youngster
BUMP = 5.0           # training gain in stat points
SEED = 0

HEADLINE = ["PAC", "SHO", "PAS", "DRI", "DEF", "PHY"]
NOT_ADVICE = ["Weak foot", "Skill moves"]
GK_COLS = ["GK Diving", "GK Handling", "GK Kicking", "GK Positioning", "GK Reflexes"]
FIELD_CHECK = ["Finishing", "Standing Tackle", "Short Passing", "Dribbling",
               "Crossing", "Interceptions"]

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


def load():
    with open(DATA, newline="") as f:
        rows = [r for r in csv.reader(f) if r]
    header = [h.strip() for h in rows[0]]
    goals = [h for h in header if h.endswith("+") or h.endswith("-")]
    free = [h for h in header if h not in goals]
    idx = {h: k for k, h in enumerate(header)}
    X = np.array([[to_float(r[idx[c]]) if idx[c] < len(r) else np.nan for c in free]
                  for r in rows[1:]], dtype=float)
    means = np.nanmean(X, axis=0)
    means = np.where(np.isnan(means), 0.0, means)
    bad = np.where(np.isnan(X))
    X[bad] = np.take(means, bad[1])
    return free, X


def position_ratings(X, cols):
    """Position ratings (n, k) and their names."""
    fi = {c: k for k, c in enumerate(cols)}
    feats, names = [], []
    for pos, w in POSITIONS.items():
        use = {c: v for c, v in w.items() if c in fi}
        if use:
            tot = sum(use.values())
            feats.append(sum(X[:, fi[c]] * v for c, v in use.items()) / tot)
            names.append(pos)
    return np.stack(feats, axis=1), names


def features(X, cols, feat_idx):
    P, _ = position_ratings(X, cols)
    srt = np.sort(P, axis=1)
    extra = np.stack([srt[:, -1], srt[:, -2], srt[:, -1] - srt[:, -2]], axis=1)
    return np.hstack([P, extra, X[:, feat_idx]])


def main():
    free, X = load()
    n = len(X)
    fi = {c: k for k, c in enumerate(free)}
    young = [i for i in YOUNGSTERS if 0 <= i < n]

    feat_cols = [c for c in free if c not in HEADLINE]
    feat_idx = [fi[c] for c in feat_cols]
    F = features(X, free, feat_idx)

    gk_in = [c for c in GK_COLS if c in fi]
    fc_in = [c for c in FIELD_CHECK if c in fi]
    if gk_in and fc_in:
        is_gk = (X[:, [fi[c] for c in gk_in]].mean(1)
                 > X[:, [fi[c] for c in fc_in]].mean(1) + 15)
    else:
        is_gk = np.zeros(n, dtype=bool)

    # ---------------- Labelling ----------------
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

    ages = {}
    for i in young:
        if not buy(i):
            break
    # Age is free once labelled; re-query costs nothing.
    for i in young:
        if i in labels:
            try:
                ages[i] = float(label(i)["Age-"])
            except Exception:
                pass

    Z = StandardScaler().fit_transform(F)
    for i in young:
        d = np.linalg.norm(Z - Z[i], axis=1)
        d[list(labels)] = np.inf
        for j in np.argsort(d)[:N_NEIGH]:
            if not buy(j):
                break

    k = cap - len(labels)
    if k > 0:
        km = KMeans(n_clusters=k, n_init=3, random_state=SEED).fit(Z)
        sizes = np.bincount(km.labels_, minlength=k)
        for c in np.argsort(-sizes):
            members = np.where(km.labels_ == c)[0]
            members = np.array([m for m in members if int(m) not in labels])
            if len(members) == 0:
                continue
            d = np.linalg.norm(Z[members] - km.cluster_centers_[c], axis=1)
            if not buy(members[np.argmin(d)]):
                break

    if len(labels) < 6:
        raise SystemExit("Not enough oracle budget left to give advice.")

    L = np.array(sorted(labels))
    y = np.array([labels[i] for i in L])
    print(f"Players: {n}, labelled: {len(L)} (oracle spent={spent()}), "
          f"OVR range {y.min():.0f}-{y.max():.0f}")

    # ---------------- Models ----------------
    P_all, pnames = position_ratings(X, free)
    best_all = P_all.max(1)
    slope, icpt = np.polyfit(best_all[L], y, 1)
    slope = float(np.clip(slope, 0.3, 1.5))
    struct_mae = float(np.mean(np.abs(slope * best_all[L] + icpt - y)))

    ridge = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 30)))
    rg_loo = cross_val_predict(ridge, F[L], y, cv=LeaveOneOut())
    ridge.fit(F[L], y)
    rf = RandomForestRegressor(n_estimators=400, min_samples_leaf=2, max_features=0.5,
                               oob_score=True, random_state=SEED, n_jobs=-1).fit(F[L], y)
    print(f"Model check (MAE): structural {struct_mae:.2f}, "
          f"ridge leave-one-out {np.mean(np.abs(rg_loo - y)):.2f}, "
          f"forest out-of-bag {np.mean(np.abs(rf.oob_prediction_ - y)):.2f}")
    print(f"Structural slope: {slope:.2f} OVR per point of best position rating")

    # ---------------- Counterfactual advice ----------------
    out_cands = [c for c in free if c not in HEADLINE + NOT_ADVICE + GK_COLS]
    gk_cands = [c for c in GK_COLS + ["Reactions"] if c in fi]

    advice = {}
    print(f"\nGain in OVR from +{BUMP:.0f} points in one stat (capped at 99), "
          "average of structural, ridge and forest:")
    for i in young:
        cands = gk_cands if is_gk[i] else out_cands
        if not cands:
            cands = [c for c in free if c not in HEADLINE + NOT_ADVICE]
        x = X[i]
        Xc = np.repeat(x[None, :], len(cands), axis=0)
        room = np.zeros(len(cands))
        for r, c in enumerate(cands):
            j = fi[c]
            Xc[r, j] = min(99.0, x[j] + BUMP)
            room[r] = Xc[r, j] - x[j]
        Fc = features(Xc, free, feat_idx)
        f0 = F[i:i + 1]
        g_struct = slope * (position_ratings(Xc, free)[0].max(1) - best_all[i])
        g_ridge = ridge.predict(Fc) - ridge.predict(f0)[0]
        g_rf = rf.predict(Fc) - rf.predict(f0)[0]
        gain = (g_struct + g_ridge + g_rf) / 3.0
        gain[room <= 0] = -np.inf
        order = np.argsort(-gain)
        pick = cands[order[0]]
        advice[str(i)] = pick

        pos = pnames[int(np.argmax(P_all[i]))]
        ovr = labels.get(i)
        age = ages.get(i)
        head = f"row {i:>4}: best position {pos}"
        head += f", OVR {ovr:.0f}" if ovr is not None else ""
        head += f", Age {age:.0f}" if age is not None else ""
        head += " (goalkeeper)" if is_gk[i] else ""
        print(f"\n{head}")
        print(f"  {'stat':<20} {'now':>4} {'gain':>6} {'struct':>7} {'ridge':>6} {'forest':>7}")
        for r in order[:3]:
            if not np.isfinite(gain[r]):
                continue
            c = cands[r]
            print(f"  {c:<20} {x[fi[c]]:>4.0f} {gain[r]:>+6.2f} {g_struct[r]:>+7.2f} "
                  f"{g_ridge[r]:>+6.2f} {g_rf[r]:>+7.2f}")
        print(f"  -> work on: {pick}")

    print("\nNote: gains are model estimates from 50 labels; they show which stat "
          "counts most for each player's best role, not a guaranteed rise.")
    print(json.dumps({"advice": advice}))


if __name__ == "__main__":
    main()
