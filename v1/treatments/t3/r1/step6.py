"""Step 6: A simple rule of thumb for spotting a future star.

Approach:
  1. Load the 1,000 players.
  2. Define a "future star" as in steps 1 and 4: a young player (age <= 23)
     whose rating is unusually high for his age. That means an age-adjusted
     surprise z-score (quadratic OVR-on-age fit) in the top 10% of young
     players. OVR+ is only used to set this label. The rule itself never
     uses OVR+.
  3. A rule may have at most 3 conditions, all of which must hold. Each
     condition compares one column to a whole number with <= or >=.
     Candidate numbers are the rounded 5%, 10%, ..., 95% points of each column.
  4. Search for the rule with beam search. Start with the best single
     conditions, then add a second and a third condition (each on a
     different column). Rules are scored by F1, which balances catching
     stars (recall) against avoiding false alarms (precision). A shorter
     rule is preferred unless the longer one is clearly better (+0.01 F1).
  5. Check that the search procedure is honest with 5-fold
     cross-validation: find the rule on 4/5 of the players, then score it
     on the unseen 1/5.
  6. Find the final rule on all players, show how it performs, and print it.
"""
import csv
import json
import os

import numpy as np

DATA = os.path.join("..", "..", "..", "data", "fifa1000.csv")
TARGET = "OVR+"
AGE = "Age-"
YOUNG_MAX_AGE = 23
STAR_PERCENTILE = 90
MAX_CONDS = 3
BEAM = 25
SIMPLER_MARGIN = 0.01
SEED = 0


def to_float(x):
    x = x.strip()
    if x in ("", "?"):
        return np.nan
    try:
        v = float(x)
    except ValueError:
        return np.nan
    return v if np.isfinite(v) else np.nan


def load(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = [h.strip() for h in next(reader)]
        rows = []
        for r in reader:
            if r and any(c.strip() for c in r):
                vals = [to_float(x) for x in r] + [np.nan] * max(0, len(header) - len(r))
                rows.append(vals[:len(header)])
    return header, np.array(rows, dtype=float)


def star_labels(age, ovr):
    good = ~np.isnan(age) & ~np.isnan(ovr)
    coefs = np.polyfit(age[good], ovr[good], deg=2)
    resid = ovr - np.polyval(coefs, age)
    sd = resid[good].std() or 1.0
    z = resid / sd
    young = good & (age <= YOUNG_MAX_AGE)
    bar = float(np.percentile(z[young], STAR_PERCENTILE))
    star = young & (z >= bar)
    return star, z, bar, coefs


def build_conditions(X, feats):
    """Return the list of (feature, op, threshold) and a boolean matrix (n x M)."""
    conds, cols = [], []
    for j, h in enumerate(feats):
        v = X[:, j]
        vv = v[~np.isnan(v)]
        if vv.size == 0:
            continue
        ths = np.unique(np.round(np.percentile(vv, np.arange(5, 100, 5))))
        with np.errstate(invalid="ignore"):
            for t in ths:
                t = int(t)
                conds.append((h, "<=", t))
                cols.append(v <= t)
                conds.append((h, ">=", t))
                cols.append(v >= t)
    return conds, np.array(cols).T  # NaN compares False


def f1_all(C, base, y):
    """F1 for every condition AND-ed with the base mask (vectorized)."""
    M = C & base[:, None]
    pred = M.sum(axis=0).astype(float)
    tp = M[y].sum(axis=0).astype(float)
    pos = float(y.sum())
    denom = pred + pos
    return np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0)


def f1_of(mask, y):
    tp = float((mask & y).sum())
    d = float(mask.sum() + y.sum())
    return 2 * tp / d if d > 0 else 0.0


def search(C, conds, y):
    """Beam search for the best AND-rule with up to MAX_CONDS conditions."""
    n = C.shape[0]
    feat_of = np.array([c[0] for c in conds])
    beam = [((), np.ones(n, dtype=bool))]
    best_by_len = {}
    for depth in range(1, MAX_CONDS + 1):
        cands = {}
        for rule, mask in beam:
            scores = f1_all(C, mask, y)
            used = {conds[k][0] for k in rule}
            if used:
                scores = np.where(np.isin(feat_of, list(used)), -1.0, scores)
            top = np.argsort(-scores, kind="mergesort")[:BEAM]
            for k in top:
                if scores[k] < 0:
                    continue
                key = tuple(sorted(rule + (int(k),)))
                if key not in cands:
                    cands[key] = float(scores[k])
        ranked = sorted(cands.items(), key=lambda kv: (-kv[1], kv[0]))[:BEAM]
        if not ranked:
            break
        beam = []
        for key, _ in ranked:
            m = np.ones(n, dtype=bool)
            for k in key:
                m &= C[:, k]
            beam.append((key, m))
        best_by_len[depth] = (ranked[0][0], ranked[0][1])
    # Prefer shorter rules unless the longer one is clearly better.
    best_rule, best_f1 = None, -1.0
    for d in sorted(best_by_len):
        r, f = best_by_len[d]
        if best_rule is None or f > best_f1 + SIMPLER_MARGIN:
            best_rule, best_f1 = r, f
    return best_rule, best_f1


def apply_rule(X, feats, rule):
    col = {h: j for j, h in enumerate(feats)}
    m = np.ones(X.shape[0], dtype=bool)
    with np.errstate(invalid="ignore"):
        for h, op, t in rule:
            v = X[:, col[h]]
            m &= (v <= t) if op == "<=" else (v >= t)
    return m


def describe(rule):
    return " AND ".join(f"{h} {op} {t}" for h, op, t in rule)


def main():
    header, D = load(DATA)
    col = {h: i for i, h in enumerate(header)}
    ovr = D[:, col[TARGET]]
    age = D[:, col[AGE]]
    keep = ~np.isnan(ovr)
    D, ovr, age = D[keep], ovr[keep], age[keep]

    star, z, bar, coefs = star_labels(age, ovr)
    feats = [h for h in header if h != TARGET]
    X = D[:, [col[h] for h in feats]]

    print(f"Loaded {len(ovr)} players from {DATA}")
    print(f"Future star = age <= {YOUNG_MAX_AGE} and age-adjusted surprise z >= {bar:.2f} "
          f"(top {100 - STAR_PERCENTILE}% of young players)")
    print(f"Future stars in the data: {int(star.sum())} of {len(ovr)}")
    print()

    # Honest check of the search procedure with 5-fold cross-validation.
    rng = np.random.default_rng(SEED)
    idx = rng.permutation(len(ovr))
    folds = np.array_split(idx, 5)
    print("5-fold check (rule found on 4/5 of players, scored on the unseen 1/5):")
    print(f"{'fold':>4} {'test F1':>8} {'precision':>10} {'recall':>7}  rule")
    test_f1s = []
    tp_all = pred_all = pos_all = 0
    for fi, te in enumerate(folds):
        tr = np.setdiff1d(idx, te)
        conds_tr, C_tr = build_conditions(X[tr], feats)
        r, _ = search(C_tr, conds_tr, star[tr])
        rule = [conds_tr[k] for k in r]
        m = apply_rule(X[te], feats, rule)
        yt = star[te]
        tp = int((m & yt).sum())
        prec = tp / m.sum() if m.sum() else 0.0
        rec = tp / yt.sum() if yt.sum() else 0.0
        f = f1_of(m, yt)
        test_f1s.append(f)
        tp_all += tp
        pred_all += int(m.sum())
        pos_all += int(yt.sum())
        print(f"{fi:>4} {f:>8.2f} {prec * 100:>9.1f}% {rec * 100:>6.1f}%  {describe(rule)}")
    pooled = 2 * tp_all / (pred_all + pos_all) if (pred_all + pos_all) else 0.0
    print(f"Pooled unseen-data F1: {pooled:.2f} (mean per fold {np.mean(test_f1s):.2f})")
    print()

    # Final rule on all players.
    conds, C = build_conditions(X, feats)
    r, f = search(C, conds, star)
    rule = [list(conds[k]) for k in r]
    # Keep Age- first if present, for readability.
    rule.sort(key=lambda c: (c[0] != AGE, c[0]))
    m = apply_rule(X, feats, rule)
    tp = int((m & star).sum())
    prec = tp / m.sum() if m.sum() else 0.0
    rec = tp / star.sum() if star.sum() else 0.0
    base_rate = star.mean()

    print(f"Final rule (all players): {describe(rule)}")
    print(f"  players matching: {int(m.sum())}, of which future stars: {tp}")
    print(f"  precision {prec * 100:.1f}% (vs {base_rate * 100:.1f}% for a random player), "
          f"recall {rec * 100:.1f}%, F1 {f1_of(m, star):.2f}")
    print()
    print("Each condition on its own:")
    print(f"{'condition':>28} {'players':>8} {'stars':>6} {'precision':>10}")
    for h, op, t in rule:
        mm = apply_rule(X, feats, [[h, op, t]])
        s = int((mm & star).sum())
        p = s / mm.sum() * 100 if mm.sum() else 0.0
        print(f"{h + ' ' + op + ' ' + str(t):>28} {int(mm.sum()):>8} {s:>6} {p:>9.1f}%")
    print()

    hits = np.where(m)[0]
    if hits.size:
        print("Players the rule picks out (first 10 by row):")
        print(f"{'row':>5} {'age':>4} {'OVR':>4} {'z':>6} {'star?':>6}")
        for i in hits[:10]:
            print(f"{int(np.where(keep)[0][i]):>5} {int(age[i]):>4} {int(ovr[i]):>4} "
                  f"{z[i]:>6.2f} {('yes' if star[i] else 'no'):>6}")
        print()

    print("Answer: a report is worth a closer look if " + describe(rule) + ".")
    print()
    print(json.dumps({"rule": [[h, op, int(t)] for h, op, t in rule]}))


if __name__ == "__main__":
    main()
