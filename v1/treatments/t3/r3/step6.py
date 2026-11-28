"""Step 6: "Give me a simple rule of thumb for spotting a future star".

Reading of the ask:
  * We have no future data, so "future star" has to be defined from today's data.
    It reuses the age-curve idea from steps 1 and 4:
      - Fit OVR ~ quadratic(Age) on all 1,000 players (least squares).
      - Expected growth for a player = (curve value at the peak age) - (curve value
        at his age), floored at 0. This is how much a typical player still gains.
      - Projected peak OVR = OVR + expected growth.
      - A "future star" is a YOUNG player (age <= 23, or the youngest 25% of the
        pool if that is stricter, as in step 1) whose projected peak OVR reaches
        the pool's top 10% of current ratings (90th percentile of OVR+).
  * The rule a scout can use by hand:
      - It has at most 3 conditions, and all of them must hold.
      - Each condition compares one column to a whole number with <= or >=.
      - It may use Age- but never OVR+.
  * How the rule is searched:
      - Candidate thresholds are the rounded 5th..95th percentiles of each column,
        in both directions.
      - Every 1- and 2-condition rule is scored exactly, using matrix products.
        The best 2-condition rules are then extended with a third condition.
      - The score is F1, which balances catching stars (recall) against false
        alarms (precision). A rule with more conditions is only preferred if it
        raises F1 by at least 0.005. Simpler rules win near-ties.
  * Honesty check: the same search is run on a random 70% of players, and the
    rule it finds is scored on the other 30%.
"""
import csv
import json
import os
import time

import numpy as np

DATA_PATH = os.path.join("..", "..", "..", "data", "fifa1000.csv")
TARGET = "OVR+"
AGE = "Age-"
YOUNG_MAX_AGE = 23
STAR_PCT = 90
SEED = 0
BEAM = 60
MIN_GAIN = 0.005
PCTS = np.arange(5, 96, 5)


def to_float(v):
    try:
        x = float(v)
        return x if np.isfinite(x) else np.nan
    except (TypeError, ValueError):
        return np.nan


def load(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = [h.strip() for h in next(reader)]
        rows = []
        for r in reader:
            if not r or not any(c.strip() for c in r):
                continue
            vals = [to_float(v.strip()) for v in r[:len(header)]]
            vals += [np.nan] * (len(header) - len(vals))
            rows.append(vals)
    return header, np.array(rows, dtype=float).reshape(-1, len(header))


def build_conds(X, feats):
    """Candidate conditions (feature index, op, threshold) and their truth matrix."""
    conds, mats = [], []
    for j, _ in enumerate(feats):
        v = X[:, j]
        ths = sorted(set(int(round(t)) for t in np.percentile(v, PCTS)))
        for t in ths:
            for op in (">=", "<="):
                m = v >= t if op == ">=" else v <= t
                s = m.sum()
                if s == 0 or s == len(v):
                    continue
                conds.append((j, op, t))
                mats.append(m)
    return conds, np.array(mats, dtype=np.float32)


def f1_from(tp, sup, P):
    return np.where(sup + P > 0, 2 * tp / np.maximum(sup + P, 1e-9), 0.0)


def search(C, y):
    """Return the best rule as a list of condition indices, plus its F1."""
    yf = y.astype(np.float32)
    P = float(yf.sum())
    Cy = C * yf
    tp1 = Cy.sum(axis=1)
    sup1 = C.sum(axis=1)
    f1_1 = f1_from(tp1, sup1, P)
    b1 = int(np.argmax(f1_1))
    best_rule, best_f1 = [b1], float(f1_1[b1])

    TP2 = Cy @ C.T
    SUP2 = C @ C.T
    F2 = f1_from(TP2, SUP2, P)
    np.fill_diagonal(F2, 0)
    iu = np.triu_indices(len(C), 1)
    flat = F2[iu]
    top = np.argsort(-flat, kind="stable")[:BEAM]
    if flat[top[0]] >= best_f1 + MIN_GAIN:
        best_rule, best_f1 = [int(iu[0][top[0]]), int(iu[1][top[0]])], float(flat[top[0]])

    best3, best3_f1 = None, -1.0
    for k in top:
        a, b = int(iu[0][k]), int(iu[1][k])
        m = C[a] * C[b]
        tp = Cy @ m
        sup = C @ m
        f = f1_from(tp, sup, P)
        f[[a, b]] = 0
        c = int(np.argmax(f))
        if f[c] > best3_f1:
            best3, best3_f1 = [a, b, c], float(f[c])
    if best3 is not None and best3_f1 >= best_f1 + MIN_GAIN:
        best_rule, best_f1 = best3, best3_f1
    return best_rule, best_f1


def apply_rule(rule, X):
    m = np.ones(len(X), dtype=bool)
    for j, op, t in rule:
        m &= (X[:, j] >= t) if op == ">=" else (X[:, j] <= t)
    return m


def scores(pred, y):
    tp = int((pred & y).sum())
    prec = tp / pred.sum() if pred.sum() else 0.0
    rec = tp / y.sum() if y.sum() else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return tp, int(pred.sum()), prec, rec, f1


def main():
    t0 = time.time()
    header, D = load(DATA_PATH)
    col = {n: i for i, n in enumerate(header)}
    keep = ~np.isnan(D[:, col[TARGET]]) & ~np.isnan(D[:, col[AGE]])
    D = D[keep]
    ovr = D[:, col[TARGET]]
    age = D[:, col[AGE]]
    feats = [n for n in header if n != TARGET]
    X = D[:, [col[n] for n in feats]]
    med = np.nanmedian(X, axis=0)
    X = np.where(np.isnan(X), np.where(np.isnan(med), 0.0, med), X)

    # Label: young player whose projected peak OVR reaches today's top 10%.
    coefs = np.polyfit(age, ovr, 2)
    grid = np.linspace(age.min(), age.max(), 500)
    peak_age = grid[np.argmax(np.polyval(coefs, grid))]
    peak_val = np.polyval(coefs, peak_age)
    growth = np.maximum(0.0, peak_val - np.polyval(coefs, age))
    projected = ovr + growth
    age_cut = min(YOUNG_MAX_AGE, np.percentile(age, 25))
    star_ovr = np.percentile(ovr, STAR_PCT)
    pct = STAR_PCT
    y = (age <= age_cut) & (projected >= star_ovr)
    while y.sum() < 15 and pct > 50:
        pct -= 5
        star_ovr = np.percentile(ovr, pct)
        y = (age <= age_cut) & (projected >= star_ovr)

    print(f"Loaded {len(ovr)} players from {DATA_PATH}")
    print(f"Age curve peaks at age {peak_age:.1f} (expected OVR {peak_val:.1f})")
    print(f"'Future star' = age <= {age_cut:g} and projected peak OVR >= {star_ovr:g} "
          f"(pool p{pct}) -> {int(y.sum())} players ({y.mean():.1%})")
    print()

    # Honesty check: search on 70%, score on 30%.
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(y))
    ntr = int(0.7 * len(y))
    tr, te = perm[:ntr], perm[ntr:]
    conds_tr, C_tr = build_conds(X[tr], feats)
    r_tr, _ = search(C_tr, y[tr])
    rule_tr = [conds_tr[k] for k in r_tr]
    _, _, p_te, r_te, f_te = scores(apply_rule(rule_tr, X[te]), y[te])
    print("Holdout check (rule found on 70%, scored on the other 30%):")
    print("  rule: " + "  AND  ".join(f"{feats[j]} {op} {t}" for j, op, t in rule_tr))
    print(f"  holdout precision {p_te:.1%}, recall {r_te:.1%}, F1 {f_te:.3f}")
    print()

    # Final rule on all players.
    conds, C = build_conds(X, feats)
    print(f"Searching {len(conds)} candidate conditions (1-3 per rule)...")
    r_all, _ = search(C, y)
    rule = [conds[k] for k in r_all]
    pred = apply_rule(rule, X)
    tp, n_flag, prec, rec, f1 = scores(pred, y)

    print("Rule of thumb - flag a player as a future star if ALL hold:")
    for j, op, t in rule:
        print(f"  * {feats[j]} {op} {t}")
    print(f"On all players: flags {n_flag}, of which {tp} are future stars "
          f"(precision {prec:.1%}, recall {rec:.1%}, F1 {f1:.3f})")
    print(f"Baseline: {y.mean():.1%} of all players are future stars")
    idx = np.where(pred)[0][:10]
    if len(idx):
        print()
        print(f"{'row':>5} {'age':>4} {'OVR':>4} {'proj':>5} {'star':>5}")
        for i in idx:
            print(f"{i:>5} {age[i]:>4.0f} {ovr[i]:>4.0f} {projected[i]:>5.1f} {str(bool(y[i])):>5}")
    print(f"(done in {time.time() - t0:.1f}s)")
    print()
    print(json.dumps({"rule": [[feats[j], op, int(t)] for j, op, t in rule]}))


if __name__ == "__main__":
    main()
