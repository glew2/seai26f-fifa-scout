"""Step 6: a simple rule of thumb for spotting a future star.

The scout wants a rule he can apply by hand to a new report: at most 3
conditions, all must hold, each one column compared to a number with <= or
>=. Age- may be used, OVR+ may not.

How it works:
  1. "Future star" uses the same idea as steps 1 and 4. A player is a star
     if he is young (age <= 23) and his OVR+ is far above normal for his age
     (z >= 1.0 on the quadratic OVR-by-age curve).
  2. Candidate conditions:
       - Age- <= a, for a = 17..23
       - any other stat (not OVR+) >= or <= a round number, taken from the
         10%..90% quantiles of that stat
  3. Every rule with an optional age condition plus up to two stat
     conditions is scored by F1 (the balance of precision and recall).
     Each extra condition costs 0.01, so a shorter rule wins a near tie.
     Bitmasks keep the search fast.
  4. Honesty check: the whole search is repeated in 5-fold cross-validation.
     The rule is found on 4/5 of the players and scored on the held-out
     1/5. The final rule is then found on all 1,000 players.
"""
import csv
import json
import os

DATA_PATH = os.path.join("..", "..", "..", "data", "fifa1000.csv")
TARGET = "OVR+"
AGE = "Age-"
YOUNG_MAX_AGE = 23
Z_CUT = 1.0
AGE_CUTS = list(range(17, YOUNG_MAX_AGE + 1))
QUANTS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
COND_PENALTY = 0.01
FOLDS = 5


def to_float(v):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    if x != x or x in (float("inf"), float("-inf")):
        return None
    return x


def load(path):
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = [h.strip() for h in next(reader)]
        rows = []
        for r in reader:
            if not r or all(not c.strip() for c in r):
                continue
            r = r + [""] * (len(header) - len(r))
            rows.append({h: to_float(r[j]) for j, h in enumerate(header)})
    return header, rows


try:
    (0).bit_count()

    def popcount(x):
        return x.bit_count()
except AttributeError:
    def popcount(x):
        return bin(x).count("1")


def solve3(a, b):
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for c in range(3):
        p = max(range(c, 3), key=lambda r: abs(m[r][c]))
        m[c], m[p] = m[p], m[c]
        if abs(m[c][c]) < 1e-12:
            m[c][c] = 1e-12
        for r in range(3):
            if r != c:
                f = m[r][c] / m[c][c]
                for k in range(c, 4):
                    m[r][k] -= f * m[c][k]
    return [m[i][3] / m[i][i] for i in range(3)]


def fit_quadratic(xs, ys):
    mx = sum(xs) / len(xs)
    s = [[0.0] * 3 for _ in range(3)]
    t = [0.0] * 3
    for x, y in zip(xs, ys):
        d = x - mx
        v = [1.0, d, d * d]
        for i in range(3):
            t[i] += v[i] * y
            for j in range(3):
                s[i][j] += v[i] * v[j]
    c = solve3(s, t)
    return lambda x: c[0] + c[1] * (x - mx) + c[2] * (x - mx) ** 2


def quantile(sorted_vals, q):
    k = min(max(int(round(q * (len(sorted_vals) - 1))), 0),
            len(sorted_vals) - 1)
    return sorted_vals[k]


def build_conditions(rows, feats):
    """Return (age_conds, stat_conds); each is a list of (cond, bitmask)."""
    n = len(rows)

    def mask_of(test):
        m = 0
        for i in range(n):
            if test(rows[i]):
                m |= 1 << i
        return m

    age_conds = []
    for a in AGE_CUTS:
        m = mask_of(lambda r, a=a: r.get(AGE) is not None and r[AGE] <= a)
        age_conds.append(((AGE, "<=", a), m))

    stat_conds = []
    seen = set()
    for c in feats:
        if c in (TARGET, AGE):
            continue
        vals = sorted(r[c] for r in rows if r.get(c) is not None)
        if not vals:
            continue
        cuts = sorted({int(round(quantile(vals, q))) for q in QUANTS})
        for t in cuts:
            for op in (">=", "<="):
                if op == ">=":
                    m = mask_of(lambda r, c=c, t=t:
                                r.get(c) is not None and r[c] >= t)
                else:
                    m = mask_of(lambda r, c=c, t=t:
                                r.get(c) is not None and r[c] <= t)
                if m == 0 or m in seen:
                    continue
                seen.add(m)
                stat_conds.append(((c, op, t), m))
    return age_conds, stat_conds


def f1_of(tp, pred, P):
    return 2.0 * tp / (pred + P) if (pred + P) else 0.0


def search(age_conds, stat_conds, pos, sub):
    """Best rule (score, f1, conds) on the players in bitmask `sub`."""
    P = popcount(pos & sub)
    best = (-1.0, 0.0, [])
    if P == 0:
        return best
    stats = [(c, m & sub) for c, m in stat_conds]
    stats = [(c, m) for c, m in stats if m & pos]
    for age_c, age_m in [(None, sub)] + [(c, m & sub) for c, m in age_conds]:
        base = [] if age_c is None else [age_c]
        nb = len(base)
        # Age alone.
        if nb:
            tp = popcount(age_m & pos)
            f = f1_of(tp, popcount(age_m), P)
            s = f - COND_PENALTY * 1
            if s > best[0]:
                best = (s, f, base)
        for i in range(len(stats)):
            ci, mi = stats[i]
            m1 = age_m & mi
            tp1 = popcount(m1 & pos)
            if tp1 == 0:
                continue
            f = f1_of(tp1, popcount(m1), P)
            s = f - COND_PENALTY * (nb + 1)
            if s > best[0]:
                best = (s, f, base + [ci])
            if nb + 2 > 3:
                continue
            # Upper bound: adding a condition can at best keep all tp1.
            if f1_of(tp1, tp1, P) - COND_PENALTY * (nb + 2) <= best[0]:
                continue
            m1p = m1 & pos
            for j in range(i + 1, len(stats)):
                cj, mj = stats[j]
                if cj[0] == ci[0]:
                    continue
                tp = popcount(m1p & mj)
                if tp == 0:
                    continue
                f = f1_of(tp, popcount(m1 & mj), P)
                s = f - COND_PENALTY * (nb + 2)
                if s > best[0]:
                    best = (s, f, base + [ci, cj])
    return best


def evaluate(rule, rows, labels, idx):
    tp = fp = fn = 0
    for i in idx:
        r = rows[i]
        hit = True
        for c, op, t in rule:
            v = r.get(c)
            if v is None or (v < t if op == ">=" else v > t):
                hit = False
                break
        if hit and labels[i]:
            tp += 1
        elif hit:
            fp += 1
        elif labels[i]:
            fn += 1
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return tp, fp, fn, prec, rec, f1


def rule_text(rule):
    return " AND ".join(f"{c} {op} {t}" for c, op, t in rule)


def main():
    header, rows = load(DATA_PATH)
    rows = [r for r in rows
            if r.get(TARGET) is not None and r.get(AGE) is not None]
    n = len(rows)
    feats = [c for c in header if c not in (TARGET, AGE)]
    ages = [r[AGE] for r in rows]
    ovrs = [r[TARGET] for r in rows]

    expected = fit_quadratic(ages, ovrs)
    resid = [o - expected(a) for o, a in zip(ovrs, ages)]
    mr = sum(resid) / n
    sd = (sum((x - mr) ** 2 for x in resid) / (n - 1)) ** 0.5 or 1.0
    z = [(x - mr) / sd for x in resid]
    labels = [ages[i] <= YOUNG_MAX_AGE and z[i] >= Z_CUT for i in range(n)]
    pos = 0
    for i in range(n):
        if labels[i]:
            pos |= 1 << i

    print(f"Loaded {n} players from {DATA_PATH}")
    print(f"Future star = age <= {YOUNG_MAX_AGE} and OVR z-score for age "
          f">= {Z_CUT}: {sum(labels)} players ({sum(labels) / n:.1%})")

    age_conds, stat_conds = build_conditions(rows, feats)
    print(f"Candidate conditions: {len(age_conds)} on age, "
          f"{len(stat_conds)} on other stats (OVR+ not used)\n")

    # Honest estimate: search on 4/5, score on the held-out 1/5.
    print(f"{FOLDS}-fold cross-validation of the rule search:")
    cv_tp = cv_fp = cv_fn = 0
    for f in range(FOLDS):
        train_idx = [i for i in range(n) if i % FOLDS != f]
        test_idx = [i for i in range(n) if i % FOLDS == f]
        sub = 0
        for i in train_idx:
            sub |= 1 << i
        _, _, rule = search(age_conds, stat_conds, pos, sub)
        tp, fp, fn, p, r, f1 = evaluate(rule, rows, labels, test_idx)
        cv_tp, cv_fp, cv_fn = cv_tp + tp, cv_fp + fp, cv_fn + fn
        print(f"  fold {f}: {rule_text(rule):<55} held-out "
              f"precision={p:.2f} recall={r:.2f} F1={f1:.2f}")
    cp = cv_tp / (cv_tp + cv_fp) if cv_tp + cv_fp else 0.0
    cr = cv_tp / (cv_tp + cv_fn) if cv_tp + cv_fn else 0.0
    cf = 2 * cp * cr / (cp + cr) if cp + cr else 0.0
    print(f"  pooled held-out: precision={cp:.2f} recall={cr:.2f} "
          f"F1={cf:.2f}\n")

    full = (1 << n) - 1
    _, _, rule = search(age_conds, stat_conds, pos, full)
    tp, fp, fn, p, r, f1 = evaluate(rule, rows, labels, range(n))
    print("Rule of thumb (found on all players):")
    print(f"  A player is a likely future star if {rule_text(rule)}")
    print(f"  Matches {tp + fp} players: {tp} real stars, {fp} false alarms; "
          f"misses {fn} stars")
    print(f"  precision={p:.2f} recall={r:.2f} F1={f1:.2f} "
          f"(base rate {sum(labels) / n:.2f})")

    hits = [i for i in range(n)
            if all(rows[i].get(c) is not None and
                   (rows[i][c] >= t if op == ">=" else rows[i][c] <= t)
                   for c, op, t in rule)]
    hits.sort(key=lambda i: -z[i])
    print("\nExample matches (row, age, OVR, z, star?):")
    for i in hits[:10]:
        print(f"  {i:>4} {ages[i]:>4.0f} {ovrs[i]:>4.0f} {z[i]:>+6.2f} "
              f"{'yes' if labels[i] else 'no'}")
    print("(A rule of thumb, not a guarantee: use it to decide whom to "
          "watch more closely.)")

    out = [[c, op, int(t) if float(t).is_integer() else t]
           for c, op, t in rule]
    print(json.dumps({"rule": out}))


if __name__ == "__main__":
    main()
