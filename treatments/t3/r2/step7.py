"""step7.py - The best trade-offs between how good a player is and how young he is.

Ask: "Show me the best trade-offs between how good a player is and how young
he is."

Answer: the Pareto front of the 1,000-player pool on two goals,
    OVR+ (higher is better) and Age- (younger is better).
A player is on the front when no other player is at least as good on both
goals and strictly better on one. For example, nobody of the same age or
younger has a higher rating. Every player on the front is a fair "best buy"
at his own age. The scout picks the point that suits him.

Approach
1. Build FIFA-style position ratings from the free columns (as in steps 2, 4
   and 6). A player's OVR is close to his best position rating.
2. Spend up to 50 oracle labels:
   - 15 diverse players, one nearest each k-means centre, so the models
     cover all player types;
   - 35 more, in batches of 5, chosen by the expected improvement of the
     front. For each unlabelled player we draw (OVR, Age) samples from the
     forest trees, shifted to the forest + ridge blend. In each sample we
     measure how many OVR points the player would add above the best
     labelled player of the same age or younger. Within a batch, each pick
     is added to the front at its predicted values, so the next pick is
     not a near copy of it.
3. The answer is the front of the labelled players, so every point on it is
   verified. Unlabelled players who still have a fair chance of beating the
   front are listed separately as "worth labelling next".
"""
import csv
import json
import os

import numpy as np
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from oracle import label, spent, BudgetSpent

DATA = os.path.join("..", "..", "..", "data", "scout1000.csv")
BUDGET = 50
N_DIVERSE = 15
BATCH = 5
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


def position_features(X, cols):
    fi = {c: k for k, c in enumerate(cols)}
    feats = []
    for w in POSITIONS.values():
        use = {c: v for c, v in w.items() if c in fi}
        if use:
            tot = sum(use.values())
            feats.append(sum(X[:, fi[c]] * v for c, v in use.items()) / tot)
    P = np.stack(feats, axis=1)
    srt = np.sort(P, axis=1)
    extra = np.stack([srt[:, -1], srt[:, -2], srt[:, -1] - srt[:, -2]], axis=1)
    return np.hstack([P, extra])


def pareto_mask(o, a):
    """True where (o, a) is not dominated: no one has o' >= o and a' <= a, one strict."""
    o, a = np.asarray(o), np.asarray(a)
    keep = np.ones(len(o), dtype=bool)
    for i in range(len(o)):
        dom = (o >= o[i]) & (a <= a[i]) & ((o > o[i]) | (a < a[i]))
        if dom.any():
            keep[i] = False
    return keep


def best_ovr_at_or_below(front_o, front_a, A, floor):
    """For each age in A: best front OVR among players of that age or younger."""
    order = np.argsort(front_a, kind="mergesort")
    fa = np.asarray(front_a)[order]
    cm = np.maximum.accumulate(np.asarray(front_o)[order])
    idx = np.searchsorted(fa, A, side="right") - 1
    out = np.full(A.shape, floor, dtype=float)
    ok = idx >= 0
    out[ok] = cm[idx[ok]]
    return out


def main():
    free, X = load()
    n = len(X)
    PX = position_features(X, free)
    FX = np.hstack([PX, X])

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
        labels[i] = (float(r["OVR+"]), float(r["Age-"]))
        return True

    Z = StandardScaler().fit_transform(FX)
    k = min(N_DIVERSE, cap)
    if k > 0:
        km = KMeans(n_clusters=k, n_init=3, random_state=SEED).fit(Z)
        sizes = np.bincount(km.labels_, minlength=k)
        for c in np.argsort(-sizes):
            members = np.where(km.labels_ == c)[0]
            d = np.linalg.norm(Z[members] - km.cluster_centers_[c], axis=1)
            buy(members[np.argmin(d)])

    if len(labels) < 4:
        raise SystemExit("Not enough oracle budget left to map the trade-offs.")

    alphas = np.logspace(-2, 3, 20)

    def fit_predict():
        L = np.array(sorted(labels))
        yo = np.array([labels[i][0] for i in L])
        ya = np.array([labels[i][1] for i in L])
        rf_o = RandomForestRegressor(n_estimators=200, min_samples_leaf=2,
                                     random_state=SEED, n_jobs=-1).fit(FX[L], yo)
        rf_a = RandomForestRegressor(n_estimators=200, min_samples_leaf=2,
                                     random_state=SEED + 1, n_jobs=-1).fit(FX[L], ya)
        rg_o = make_pipeline(StandardScaler(), RidgeCV(alphas=alphas)).fit(PX[L], yo)
        rg_a = make_pipeline(StandardScaler(), RidgeCV(alphas=alphas)).fit(FX[L], ya)
        to = np.stack([t.predict(FX) for t in rf_o.estimators_])
        ta = np.stack([t.predict(FX) for t in rf_a.estimators_])
        o = np.clip(0.5 * (to.mean(0) + rg_o.predict(PX)), yo.min() - 5, yo.max() + 5)
        a = np.clip(0.5 * (ta.mean(0) + rg_a.predict(FX)), ya.min() - 3, ya.max() + 3)
        # Samples: tree spread around the blended mean.
        so = to - to.mean(0) + o
        sa = ta - ta.mean(0) + a
        return o, a, so, sa

    def front_arrays():
        L = np.array(sorted(labels))
        lo = np.array([labels[i][0] for i in L])
        la = np.array([labels[i][1] for i in L])
        m = pareto_mask(lo, la)
        return L[m], lo[m], la[m], lo.min() - 1.0

    rounds = 0
    while len(labels) < cap:
        rounds += 1
        o, a, so, sa = fit_predict()
        _, fo, fa, floor = front_arrays()
        fo, fa = list(fo), list(fa)
        added = 0
        while added < BATCH and len(labels) < cap:
            best = best_ovr_at_or_below(np.array(fo), np.array(fa), sa, floor)
            ei = np.maximum(0.0, so - best).mean(0)
            ei[list(labels)] = -np.inf
            i = int(np.argmax(ei))
            if not np.isfinite(ei[i]):
                break
            if not buy(i):
                break
            # Batch diversity: pretend the pick sits at its predicted values.
            fo.append(o[i])
            fa.append(a[i])
            added += 1
        if added == 0:
            break

    # ---------------- Final front ----------------
    o, a, so, sa = fit_predict()
    L = np.array(sorted(labels))
    lo = np.array([labels[i][0] for i in L])
    la = np.array([labels[i][1] for i in L])
    fmask = pareto_mask(lo, la)
    F = L[fmask]
    F = F[np.argsort([labels[i][1] for i in F], kind="mergesort")]
    # Drop exact duplicates in (OVR, Age), keep the first row.
    seen, front = set(), []
    for i in F:
        key = labels[i]
        if key not in seen:
            seen.add(key)
            front.append(int(i))

    print(f"Players: {n}, free columns: {len(free)}, labelled: {len(L)} "
          f"(oracle spent={spent()}, {rounds} active rounds)")
    print("Goals: OVR (higher is better) and Age (younger is better).")
    print(f"Labelled OVR range {lo.min():.0f}-{lo.max():.0f}, Age range {la.min():.0f}-{la.max():.0f}")

    print("\nBest trade-offs (verified Pareto front, youngest first):")
    print("No other labelled player is both at least as young and at least as good.")
    print(f"{'row':>5} {'Age':>5} {'OVR':>5}   note")
    prev = None
    for i in front:
        ov, ag = labels[i]
        note = "youngest top pick" if prev is None else \
            f"+{ov - prev[0]:.0f} OVR for +{ag - prev[1]:.0f} yr"
        print(f"{i:>5} {ag:>5.0f} {ov:>5.0f}   {note}")
        prev = (ov, ag)

    # Unlabelled players with a fair chance of beating the front.
    best = best_ovr_at_or_below(np.array([labels[i][0] for i in front]),
                                np.array([labels[i][1] for i in front]), sa, lo.min() - 1.0)
    p_beat = (so > best).mean(0)
    p_beat[L] = -1
    cand = np.argsort(-p_beat)[:5]
    cand = [i for i in cand if p_beat[i] > 0]
    if cand:
        print("\nWorth labelling next (predicted only, not on the list):")
        for i in cand:
            print(f"  row {i:>4}: pred OVR {o[i]:.1f}, pred Age {a[i]:.1f}, "
                  f"chance to join the front {p_beat[i]:.0%}")

    print("\nNote: the front uses verified labels only; with 50 labels some front "
          "players may still be undiscovered.")
    print(json.dumps({"front": front}))


if __name__ == "__main__":
    main()
