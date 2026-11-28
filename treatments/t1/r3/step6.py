"""Step 6: A simple rule of thumb for spotting a future star.

Approach:
  1. Load fifa1000.csv. Row numbers count data rows from 0.
  2. Define "future star" the same way as steps 1 and 4. A player is a star
     when he is young (age <= 23) and his overall rating (OVR+) sits far above
     the typical rating for his age. "Far above" means a z-score at or above
     the 90th percentile of young players' z-scores, and at least 1.0.
     OVR+ is used only to label the stars. The rule itself never uses it.
  3. Build candidate conditions:
       - Age- <= a, for a = 17..23. This condition is always part of the rule.
       - <stat> >= t, for every other column except OVR+. The cut-offs t are
         rounded quantiles of that column (50th to 97th percentile).
  4. Try every rule with the age condition plus 0, 1 or 2 stat conditions.
     Bitsets keep the search fast. Score each rule by F1, which balances:
       - precision: how many of the flagged players are stars;
       - recall: how many of the stars get flagged.
     A rule must flag at least MIN_FLAG players. Ties go to fewer conditions.
  5. Check honesty: pick the rule on a 70% split, then score it on the other
     30%. Then pick the final rule on all the data.
"""
import csv
import json
import os
import random
import statistics

DATA = os.path.join("..", "..", "..", "data", "fifa1000.csv")
TARGET = "OVR+"
AGE = "Age-"
YOUNG_MAX_AGE = 23
TOP_SHARE = 0.10
Z_MIN = 1.0
AGE_CUTS = list(range(17, YOUNG_MAX_AGE + 1))
QUANTS = [0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.93, 0.95, 0.97]
MIN_FLAG = 5
SEED = 0


def load(path):
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        cols = [c.strip() for c in reader.fieldnames if c is not None]
        rows = []
        for r in reader:
            row = {}
            for k, v in r.items():
                if k is None or v is None:
                    continue
                try:
                    row[k.strip()] = float(v.strip())
                except ValueError:
                    pass
            rows.append(row)
    return cols, rows


def solve3(A, b):
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for col in range(3):
        piv = max(range(col, 3), key=lambda r: abs(M[r][col]))
        M[col], M[piv] = M[piv], M[col]
        if abs(M[col][col]) < 1e-12:
            raise ValueError("singular system")
        for r in range(3):
            if r != col:
                f = M[r][col] / M[col][col]
                for c in range(col, 4):
                    M[r][c] -= f * M[col][c]
    return [M[i][3] / M[i][i] for i in range(3)]


def fit_quadratic(xs, ys):
    mx = statistics.fmean(xs)
    zs = [x - mx for x in xs]
    S = [sum(z ** k for z in zs) for k in range(5)]
    A = [[S[0], S[1], S[2]], [S[1], S[2], S[3]], [S[2], S[3], S[4]]]
    b = [sum(ys), sum(z * y for z, y in zip(zs, ys)),
         sum(z * z * y for z, y in zip(zs, ys))]
    try:
        a0, a1, a2 = solve3(A, b)
    except ValueError:
        vz = sum(z * z for z in zs) or 1.0
        a1 = sum(z * y for z, y in zip(zs, ys)) / vz
        a0, a2 = statistics.fmean(ys), 0.0
    return lambda x: a0 + a1 * (x - mx) + a2 * (x - mx) ** 2


def quantile(vals, q):
    s = sorted(vals)
    if not s:
        return float("inf")
    pos = q * (len(s) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def popcount(x):
    try:
        return x.bit_count()
    except AttributeError:
        return bin(x).count("1")


def f1(tp, flagged, npos):
    if tp == 0 or flagged == 0 or npos == 0:
        return 0.0
    p = tp / flagged
    r = tp / npos
    return 2 * p * r / (p + r)


def holds(r, rule):
    for col, op, t in rule:
        v = r.get(col)
        if v is None:
            return False
        if op == "<=" and not v <= t:
            return False
        if op == ">=" and not v >= t:
            return False
    return True


def candidate_conditions(rows, idx, stat_cols):
    conds = []
    for c in stat_cols:
        vals = [rows[i][c] for i in idx]
        seen = set()
        for q in QUANTS:
            t = int(round(quantile(vals, q)))
            if t in seen:
                continue
            seen.add(t)
            conds.append((c, ">=", t))
    return conds


def mask_of(rows, idx, cond):
    m = 0
    for k, i in enumerate(idx):
        if holds(rows[i], [cond]):
            m |= 1 << k
    return m


def search(rows, idx, star, stat_cols):
    """Best rule on rows idx. Returns (score, rule, tp, flagged, npos)."""
    pos = 0
    for k, i in enumerate(idx):
        if star[i]:
            pos |= 1 << k
    npos = popcount(pos)
    conds = candidate_conditions(rows, idx, stat_cols)
    cmask = [mask_of(rows, idx, c) for c in conds]
    nc = len(conds)
    best = None

    def consider(score, ncond, rule, tp, fl):
        nonlocal best
        key = (score, -ncond)
        if best is None or key > best[0]:
            best = (key, rule, tp, fl)

    for a in AGE_CUTS:
        acond = (AGE, "<=", a)
        am = mask_of(rows, idx, acond)
        fl = popcount(am)
        tp = popcount(am & pos)
        if fl >= MIN_FLAG:
            consider(f1(tp, fl, npos), 1, [acond], tp, fl)
        xm = [m & am for m in cmask]
        xp = [m & pos for m in xm]
        fls = [popcount(m) for m in xm]
        for j in range(nc):
            if fls[j] < MIN_FLAG:
                continue
            tpj = popcount(xp[j])
            if tpj == 0:
                continue
            consider(f1(tpj, fls[j], npos), 2, [acond, conds[j]], tpj, fls[j])
            mj, pj = xm[j], xp[j]
            cj = conds[j][0]
            for k in range(j + 1, nc):
                if conds[k][0] == cj or fls[k] < MIN_FLAG:
                    continue
                pk = pj & xp[k]
                if pk == 0:
                    continue
                tpk = popcount(pk)
                flk = popcount(mj & xm[k])
                if flk < MIN_FLAG:
                    continue
                s = f1(tpk, flk, npos)
                if best is None or s > best[0][0]:
                    consider(s, 3, [acond, conds[j], conds[k]], tpk, flk)
    (score, _), rule, tp, fl = best
    return score, rule, tp, fl, npos


def evaluate(rows, idx, star, rule):
    fl = [i for i in idx if holds(rows[i], rule)]
    tp = sum(1 for i in fl if star[i])
    npos = sum(1 for i in idx if star[i])
    return tp, len(fl), npos


def fmt_rule(rule):
    return " AND ".join(f"{c} {op} {t}" for c, op, t in rule)


def main():
    cols, rows = load(DATA)
    rows = [r for r in rows if r.get(TARGET) is not None and r.get(AGE) is not None]
    n = len(rows)
    stat_cols = [c for c in cols if c not in (TARGET, AGE)
                 and all(r.get(c) is not None for r in rows)]
    print(f"Loaded {n} players from {DATA}")

    ages = [r[AGE] for r in rows]
    ovrs = [r[TARGET] for r in rows]
    expected = fit_quadratic(ages, ovrs)
    resid = [o - expected(a) for o, a in zip(ovrs, ages)]
    sd = statistics.pstdev(resid) or 1.0
    z = [e / sd for e in resid]
    young_z = [z[i] for i in range(n) if ages[i] <= YOUNG_MAX_AGE]
    bar = max(Z_MIN, quantile(young_z, 1.0 - TOP_SHARE))
    star = [ages[i] <= YOUNG_MAX_AGE and z[i] >= bar for i in range(n)]
    print(f"'Future star' = age <= {YOUNG_MAX_AGE} and OVR at least {bar:.2f} sd above "
          f"the age curve (top {int(TOP_SHARE * 100)}% of young players)")
    print(f"Stars in the data: {sum(star)} of {n} "
          f"({sum(1 for a in ages if a <= YOUNG_MAX_AGE)} young players)")

    # Honesty check: choose on 70%, test on 30%.
    idx = list(range(n))
    random.Random(SEED).shuffle(idx)
    cut = int(0.7 * n)
    tr, te = sorted(idx[:cut]), sorted(idx[cut:])
    s_tr, rule_tr, tp, fl, npos = search(rows, tr, star, stat_cols)
    ttp, tfl, tnpos = evaluate(rows, te, star, rule_tr)
    print("\nHonesty check (rule chosen on 70% of players, tested on the other 30%):")
    print(f"  rule: {fmt_rule(rule_tr)}")
    print(f"  train: F1={s_tr:.2f}, flags {fl}, catches {tp}/{npos} stars")
    tprec = ttp / tfl if tfl else 0.0
    trec = ttp / tnpos if tnpos else 0.0
    print(f"  test : F1={f1(ttp, tfl, tnpos):.2f}, flags {tfl}, catches {ttp}/{tnpos} stars"
          f" (precision {tprec:.0%}, recall {trec:.0%})")

    # Final rule on all data.
    score, rule, tp, fl, npos = search(rows, list(range(n)), star, stat_cols)
    young = sum(1 for a in ages if a <= YOUNG_MAX_AGE)
    base = npos / young if young else 0.0
    prec = tp / fl if fl else 0.0
    print("\nRule of thumb (chosen on all players):")
    for c, op, t in rule:
        print(f"  {c} {op} {t}")
    print(f"  F1={score:.2f}. It flags {fl} players; {tp} are stars "
          f"(precision {prec:.0%}, vs {base:.0%} for a random young player).")
    print(f"  It catches {tp} of {npos} stars (recall {tp / npos if npos else 0:.0%}).")

    flagged = [i for i in range(n) if holds(rows[i], rule)]
    print("\nPlayers the rule flags (first 15):")
    print(f"{'row':>5} {'age':>4} {'OVR':>4} {'z':>5} {'star':>5}  "
          + " ".join(f"{c[:10]:>10}" for c, _, _ in rule[1:]))
    for i in flagged[:15]:
        print(f"{i:>5} {int(ages[i]):>4} {int(ovrs[i]):>4} {z[i]:>5.2f} "
              f"{'yes' if star[i] else '':>5}  "
              + " ".join(f"{rows[i][c]:>10.0f}" for c, _, _ in rule[1:]))
    print("\nNote: OVR+ is used only to label stars, never in the rule.")

    out = [[c, op, int(t)] for c, op, t in rule]
    print(json.dumps({"rule": out}))


if __name__ == "__main__":
    main()
