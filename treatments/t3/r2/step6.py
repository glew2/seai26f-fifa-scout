"""step6.py - A simple rule of thumb for spotting a future star.

Ask: "Give me a simple rule of thumb for spotting a future star."

What a "future star" means here (same idea as steps 1 and 4): a player who
is unusually good for his age, scored as

    score = z(OVR) - z(Age)    (higher rating is better, younger is better)

A future star is a player in the top 10% of the 1,000-player pool by this
score.

The rule has at most 3 conditions. All of them must hold. Each one compares a
free column with a whole number using <= or >=, so a scout can check it by
hand on a new report. OVR+ and Age- are never used, because they are hidden.

Approach
1. Build FIFA-style position ratings from the free columns (as in steps 2
   and 4). These are used only to help the models.
2. Spend up to 50 oracle labels:
   - 20 diverse players, one nearest each k-means centre, so all player
     types are covered;
   - 30 more, in batches, chosen by an upper confidence bound on the score.
     This finds likely stars, so the models see enough of them.
3. Fit models for OVR and Age (random forest plus ridge, averaged). Each
   pool player gets an estimated score. Labelled players keep their true
   values. The top 10% are marked as stars.
4. Rule search: build candidate conditions from each free column, using
   whole-number thresholds at its deciles, in both directions. A beam search
   then builds rules of 1 to 3 conditions and keeps the ones with the best
   F0.5. F0.5 rewards precision more than recall, because a rule of thumb
   should mostly point at real stars. A rule must cover at least 10
   players. Conditions that change nothing are dropped.
5. Report how the rule does on the pool estimates and on the labelled
   players alone, whose answers are verified.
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
N_DIVERSE = 20
BATCH = 5
KAPPA = 1.0
STAR_PCT = 90.0
MAX_CONDS = 3
BEAM = 25
MIN_SUPPORT = 10
BETA = 0.5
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


def fbeta(tp, n_pred, n_pos, beta=BETA):
    if tp == 0:
        return 0.0
    prec = tp / n_pred
    rec = tp / n_pos
    b2 = beta * beta
    return (1 + b2) * prec * rec / (b2 * prec + rec)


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

    if len(labels) < 5:
        raise SystemExit("Not enough oracle budget left to build a rule.")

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
        so, sa = to.std(0), ta.std(0)
        for i, (oo, aa) in labels.items():
            o[i], a[i], so[i], sa[i] = oo, aa, 0.0, 0.0
        stats = (o.mean(), o.std() + 1e-9, a.mean(), a.std() + 1e-9)
        s = (o - stats[0]) / stats[1] - (a - stats[2]) / stats[3]
        s_sd = np.sqrt((so / stats[1]) ** 2 + (sa / stats[3]) ** 2)
        return s, s_sd, o, a, stats

    while len(labels) < cap:
        s, s_sd, _, _, _ = fit_predict()
        ucb = s + KAPPA * s_sd
        ucb[list(labels)] = -np.inf
        added = 0
        for i in np.argsort(-ucb):
            if added >= BATCH or len(labels) >= cap:
                break
            if not buy(i):
                break
            added += 1
        if added == 0:
            break

    score, _, o_hat, a_hat, (mo, so_, ma, sa_) = fit_predict()
    star_line = float(np.percentile(score, STAR_PCT))
    star = score >= star_line
    n_star = int(star.sum())

    L = np.array(sorted(labels))
    print(f"Players: {n}, free columns: {len(free)}, labelled: {len(L)} (oracle spent={spent()})")
    print("Score = z(OVR) - z(Age): high rating AND young age.")
    print(f"Pool scale: OVR mean {mo:.1f} sd {so_:.1f}, Age mean {ma:.1f} sd {sa_:.1f}")
    print(f"Future star = top {100 - STAR_PCT:.0f}% by score (score >= {star_line:.2f}): "
          f"{n_star} players in the pool, {int(star[L].sum())} of them verified by label")

    # ---------------- Candidate conditions ----------------
    cands, masks = [], []
    for j, c in enumerate(free):
        col = X[:, j]
        ths = sorted(set(int(round(v)) for v in np.percentile(col, np.arange(10, 100, 10))))
        for t in ths:
            for op in (">=", "<="):
                m = col >= t if op == ">=" else col <= t
                cnt = int(m.sum())
                if cnt < MIN_SUPPORT or cnt == n:
                    continue
                cands.append((j, op, t))
                masks.append(m)
    M = np.array(masks, dtype=bool)
    Mi = M.astype(np.int32)
    star_i = star.astype(np.int32)
    print(f"Candidate conditions: {len(cands)}")

    # ---------------- Beam search ----------------
    def evaluate(mask):
        cnt = int(mask.sum())
        if cnt < MIN_SUPPORT:
            return -1.0
        return fbeta(int((mask & star).sum()), cnt, n_star)

    best = {}  # key (sorted cond ids) -> (f, mask)
    beam = [((), np.ones(n, dtype=bool))]
    for depth in range(MAX_CONDS):
        new = {}
        for conds, mask in beam:
            used = {(cands[c][0], cands[c][1]) for c in conds}
            mi = mask.astype(np.int32)
            cnt = Mi @ mi
            tp = Mi @ (mi * star_i)
            for ci in range(len(cands)):
                if (cands[ci][0], cands[ci][1]) in used:
                    continue
                if cnt[ci] < MIN_SUPPORT or tp[ci] == 0:
                    continue
                key = tuple(sorted(conds + (ci,)))
                if key in new:
                    continue
                f = fbeta(int(tp[ci]), int(cnt[ci]), n_star)
                new[key] = (f, mask & M[ci])
        if not new:
            break
        ranked = sorted(new.items(), key=lambda kv: -kv[1][0])[:BEAM]
        for key, val in ranked:
            best[key] = val
        beam = [(key, val[1]) for key, val in ranked]

    if not best:
        raise SystemExit("No rule found.")

    # Pick the best rule; prefer fewer conditions when nearly as good.
    items = sorted(best.items(), key=lambda kv: (-round(kv[1][0], 3), len(kv[0])))
    top_f = items[0][1][0]
    chosen = min((kv for kv in items if kv[1][0] >= top_f - 0.005),
                 key=lambda kv: (len(kv[0]), -kv[1][0]))
    conds = list(chosen[0])

    # Drop redundant conditions (that do not change who the rule picks).
    changed = True
    while changed and len(conds) > 1:
        changed = False
        full = np.all(M[conds], axis=0)
        for c in conds:
            rest = [d for d in conds if d != c]
            if np.array_equal(np.all(M[rest], axis=0), full):
                conds = rest
                changed = True
                break

    rule_mask = np.all(M[conds], axis=0)
    rule = [[free[cands[c][0]], cands[c][1], int(cands[c][2])] for c in conds]
    rule.sort(key=lambda r: r[0])

    cnt = int(rule_mask.sum())
    tp = int((rule_mask & star).sum())
    prec = tp / max(1, cnt)
    rec = tp / max(1, n_star)
    base = n_star / n

    print("\nRule of thumb (all must hold):")
    for c, op, t in rule:
        print(f"  {c} {op} {t}")

    print(f"\nOn the pool (model estimates, true values where labelled):")
    print(f"  players matching the rule: {cnt} ({100.0 * cnt / n:.1f}%)")
    print(f"  of these, future stars: {tp} -> precision {prec:.0%} "
          f"(base rate {base:.0%}, lift x{prec / max(base, 1e-9):.1f})")
    print(f"  share of all future stars caught: {rec:.0%}  (F0.5 = {evaluate(rule_mask):.2f})")

    lm = rule_mask[L]
    ls = star[L]
    print(f"\nOn the {len(L)} labelled players only (verified answers):")
    print(f"  matching the rule: {int(lm.sum())}, verified stars among them: "
          f"{int((lm & ls).sum())}")
    print(f"  verified stars not matching: {int((~lm & ls).sum())}, "
          f"non-stars matching: {int((lm & ~ls).sum())}")
    if lm.any():
        print("  matching labelled players:")
        for i in L[lm]:
            print(f"    row {i:>4}: OVR {labels[i][0]:.0f}, Age {labels[i][1]:.0f}, "
                  f"score {score[i]:+.2f}{'  STAR' if star[i] else ''}")

    print("\nOther strong rules found:")
    shown = 0
    for key, (f, mask) in items:
        if list(key) == conds or shown >= 4:
            continue
        txt = " AND ".join(f"{free[cands[c][0]]} {cands[c][1]} {cands[c][2]}" for c in key)
        print(f"  F0.5 {f:.2f}, covers {int(mask.sum()):>3}: {txt}")
        shown += 1

    print("\nNote: the rule is fitted to model estimates built from 50 labels; "
          "treat it as a quick screen, not a guarantee.")
    print(json.dumps({"rule": rule}))


if __name__ == "__main__":
    main()
