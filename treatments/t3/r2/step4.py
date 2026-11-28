"""step4.py - Flag new scouting reports worth a closer look, one at a time.

Ask: "As new scouting reports come in one at a time, tell me right away if
each player is worth a closer look."

What "worth a closer look" means here (same idea as step1): an unusually
good young player, scored as

    score = z(OVR) - z(Age)    (higher rating is better, younger is better)

and a report is flagged when its predicted score is in the top 10% of
players seen so far.

Approach
1. Build FIFA-style position ratings from the free columns (as in step2).
   A player's overall is close to his best position rating.
2. Spend up to 50 oracle labels on scout1000.csv only:
   - 30 diverse players (nearest each k-means centre), so the models cover
     all player types;
   - 20 more, in batches, chosen where the models are least sure whether a
     player is above or below the flag line. That is where a wrong call is
     most likely.
3. Fit models for OVR and Age (random forest + ridge, averaged). Estimate
   the score for all 1,000 pool players; this fixes the z-score scale and
   gives the starting distribution for the flag line.
4. Stream: read stream_reports.csv row by row, in file order. For each
   report: predict its score, compare it with the 90th percentile of the
   pool plus the reports seen so far (never later ones), and decide
   immediately. The stream players are never labelled.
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
STREAM = os.path.join("..", "..", "..", "data", "stream_reports.csv")
BUDGET = 50
N_DIVERSE = 30
BATCH = 5
FLAG_PCT = 90.0  # flag the top 10% by predicted score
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


def read_header(path):
    with open(path, newline="") as f:
        for r in csv.reader(f):
            if r:
                return [h.strip() for h in r]
    return []


def read_matrix(path, cols):
    header = read_header(path)
    idx = {h: k for k, h in enumerate(header)}
    out = []
    with open(path, newline="") as f:
        reader = csv.reader(f)
        next(reader, None)
        for r in reader:
            if not r:
                continue
            out.append([to_float(r[idx[c]]) if c in idx and idx[c] < len(r) else np.nan
                        for c in cols])
    return np.array(out, dtype=float)


def iter_reports(path, cols):
    """Yield (row number, feature vector) one report at a time, in file order."""
    header = read_header(path)
    idx = {h: k for k, h in enumerate(header)}
    with open(path, newline="") as f:
        reader = csv.reader(f)
        next(reader, None)
        j = 0
        for r in reader:
            if not r:
                continue
            yield j, np.array([to_float(r[idx[c]]) if c in idx and idx[c] < len(r)
                               else np.nan for c in cols], dtype=float)
            j += 1


def position_features(X, cols):
    fi = {c: k for k, c in enumerate(cols)}
    feats = []
    for w in POSITIONS.values():
        use = {c: v for c, v in w.items() if c in fi}
        if not use:
            continue
        tot = sum(use.values())
        feats.append(sum(X[:, fi[c]] * v for c, v in use.items()) / tot)
    P = np.stack(feats, axis=1)
    srt = np.sort(P, axis=1)
    extra = np.stack([srt[:, -1], srt[:, -2], srt[:, -1] - srt[:, -2]], axis=1)
    return np.hstack([P, extra])


class Models:
    """OVR and Age models: average of a random forest and a ridge model."""

    def __init__(self, F, P, yo, ya):
        alphas = np.logspace(-2, 3, 20)
        self.rf_o = RandomForestRegressor(n_estimators=200, min_samples_leaf=2,
                                          random_state=SEED, n_jobs=-1).fit(F, yo)
        self.rf_a = RandomForestRegressor(n_estimators=200, min_samples_leaf=2,
                                          random_state=SEED + 1, n_jobs=-1).fit(F, ya)
        self.rg_o = make_pipeline(StandardScaler(), RidgeCV(alphas=alphas)).fit(P, yo)
        self.rg_a = make_pipeline(StandardScaler(), RidgeCV(alphas=alphas)).fit(F, ya)
        self.o_rng = (yo.min() - 5, yo.max() + 5)
        self.a_rng = (ya.min() - 3, ya.max() + 3)

    def predict(self, F, P):
        to = np.stack([t.predict(F) for t in self.rf_o.estimators_])
        ta = np.stack([t.predict(F) for t in self.rf_a.estimators_])
        o = 0.5 * (to.mean(0) + self.rg_o.predict(P))
        a = 0.5 * (ta.mean(0) + self.rg_a.predict(F))
        o = np.clip(o, *self.o_rng)
        a = np.clip(a, *self.a_rng)
        return o, a, to.std(0), ta.std(0)


def main():
    header = read_header(DATA)
    goals = [h for h in header if h.endswith("+") or h.endswith("-")]
    free = [h for h in header if h not in goals]

    X = read_matrix(DATA, free)
    means = np.nanmean(X, axis=0)
    means = np.where(np.isnan(means), 0.0, means)
    bad = np.where(np.isnan(X))
    X[bad] = np.take(means, bad[1])
    n = len(X)

    PX = position_features(X, free)
    FX = np.hstack([PX, X])

    # ---------------- Labelling (scout1000 only) ----------------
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

    if len(labels) < 3:
        raise SystemExit("Not enough oracle budget left to train the models.")

    def fit():
        L = np.array(sorted(labels))
        yo = np.array([labels[i][0] for i in L])
        ya = np.array([labels[i][1] for i in L])
        return Models(FX[L], PX[L], yo, ya)

    def pool_scores(m):
        o, a, so, sa = m.predict(FX, PX)
        for i, (oo, aa) in labels.items():
            o[i], a[i], so[i], sa[i] = oo, aa, 0.0, 0.0
        stats = (o.mean(), o.std() + 1e-9, a.mean(), a.std() + 1e-9)
        s = (o - stats[0]) / stats[1] - (a - stats[2]) / stats[3]
        s_sd = np.sqrt((so / stats[1]) ** 2 + (sa / stats[3]) ** 2)
        return s, s_sd, o, a, stats

    # Boundary-focused labelling: players whose flag decision is most uncertain.
    while len(labels) < cap:
        m = fit()
        s, s_sd, _, _, _ = pool_scores(m)
        thr = np.percentile(s, FLAG_PCT)
        acq = -np.abs(s - thr) / (s_sd + 1e-6)
        acq[list(labels)] = -np.inf
        added = 0
        for i in np.argsort(-acq):
            if added >= BATCH or len(labels) >= cap:
                break
            if not buy(i):
                break
            added += 1
        if added == 0:
            break

    model = fit()
    pool_s, _, pool_o, pool_a, (mo, so_, ma, sa_) = pool_scores(model)
    pool_thr = np.percentile(pool_s, FLAG_PCT)

    print(f"Pool players: {n}, labelled: {len(labels)} (oracle spent={spent()})")
    print("Score = z(OVR) - z(Age): high rating AND young age.")
    print(f"Pool scale: OVR mean {mo:.1f} sd {so_:.1f}, Age mean {ma:.1f} sd {sa_:.1f}")
    print(f"Flag line: top {100 - FLAG_PCT:.0f}% of pool + reports seen so far "
          f"(starting at score {pool_thr:.2f})")

    # ---------------- Streaming decisions ----------------
    flagged = []
    seen_scores = []
    n_seen = 0
    print("\nStreaming reports (flagged ones shown):")
    print(f"{'row':>5} {'pred OVR':>9} {'pred Age':>9} {'score':>7} {'line':>7}")
    for j, x in iter_reports(STREAM, free):
        n_seen += 1
        x = x.copy()
        miss = np.isnan(x)
        x[miss] = means[miss]
        xr = x[None, :]
        p = position_features(xr, free)
        f = np.hstack([p, xr])
        o, a, _, _ = model.predict(f, p)
        s = float((o[0] - mo) / so_ - (a[0] - ma) / sa_)
        # Line uses the pool and only reports already seen (including this one).
        seen_scores.append(s)
        thr = float(np.percentile(np.concatenate([pool_s, seen_scores]), FLAG_PCT))
        if s >= thr:
            flagged.append(j)
            print(f"{j:>5} {o[0]:>9.1f} {a[0]:>9.1f} {s:>7.2f} {thr:>7.2f}  <- worth a closer look")

    print(f"\nReports read: {n_seen}, flagged: {len(flagged)} "
          f"({100.0 * len(flagged) / max(1, n_seen):.1f}%)")
    print("Each decision was made on arrival, using only scout1000.csv, our labels "
          "and earlier reports.")
    print(json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
