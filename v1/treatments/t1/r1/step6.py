"""Step 6: a simple rule of thumb for spotting a future star.

What counts as a "future star" (same idea as steps 1 and 4):
  * The player is young (age <= 23), and
  * his OVR+ is clearly above that of players of a similar age:
        z = (OVR - mean OVR of age peers) / std of age peers >= 1.0
    Age peers are players within one year of his age. The window widens
    if there are fewer than 15 peers.

The rule the scout gets:
  * At most 3 conditions, and all of them must hold.
  * Each condition is one column compared to a whole number.
  * The first condition is always "Age- <= a". The other one or two use the
    detailed stats with ">=", so they read as "at least this good".
  * OVR+ is not used. The GK columns are also not used, because for outfield
    players they are filled-in values and not real ratings.

How the rule is chosen (standard library only):
  * Candidate thresholds are the 5%, 10%, ..., 95% percentiles of each
    column, rounded to whole numbers.
  * Each candidate condition is stored as a bitmask over the players.
  * A beam search tries combinations of conditions:
      - For each age cut, the best single stat conditions are kept.
      - Each kept condition is then tried together with every other one.
    The score is F1, which balances catching stars (recall) against not
    raising false alarms (precision).
  * To check that the rule is not just fitted to noise, the same search is
    run on the even rows only and then scored on the odd rows.
"""
import csv
import json
import math
import os

DATA = os.path.join("..", "..", "..", "data", "fifa1000.csv")
TARGET = "OVR+"
AGE = "Age-"
YOUNG_MAX_AGE = 23
Z_MIN = 1.0
WINDOW = 1.0
MIN_PEERS = 15
GKS = ["GK Diving", "GK Handling", "GK Kicking", "GK Positioning", "GK Reflexes"]
PCTS = list(range(5, 100, 5))
BEAM = 40


def to_float(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def load(path):
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = [h.strip() for h in next(reader)]
        rows = []
        for r in reader:
            if not r or all(not c.strip() for c in r):
                continue
            vals = [to_float(c.strip()) for c in r]
            vals += [None] * (len(header) - len(vals))
            rows.append(vals[:len(header)])
    return header, rows


def popcount(x):
    return bin(x).count("1")


def peer_stats(age, ages, ovrs):
    w = WINDOW
    peers = [o for a, o in zip(ages, ovrs) if abs(a - age) <= w]
    while len(peers) < MIN_PEERS and w < 10:
        w += 1
        peers = [o for a, o in zip(ages, ovrs) if abs(a - age) <= w]
    m = sum(peers) / len(peers)
    var = sum((p - m) ** 2 for p in peers) / max(1, len(peers) - 1)
    return m, math.sqrt(var) or 1.0


def percentile(sorted_vals, p):
    if not sorted_vals:
        return None
    k = (len(sorted_vals) - 1) * p / 100.0
    lo = int(math.floor(k))
    hi = min(lo + 1, len(sorted_vals) - 1)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (k - lo)


def mask_of(rows, j, op, t, subset):
    m = 0
    for i in subset:
        v = rows[i][j]
        if v is None:
            continue
        if (op == ">=" and v >= t) or (op == "<=" and v <= t):
            m |= 1 << i
    return m


def stats(mask, target_mask):
    tp = popcount(mask & target_mask)
    flagged = popcount(mask)
    pos = popcount(target_mask)
    prec = tp / flagged if flagged else 0.0
    rec = tp / pos if pos else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return f1, prec, rec, tp, flagged


def search(rows, header, idx, star, subset):
    """Find the best rule using only the rows in subset."""
    target = 0
    all_mask = 0
    for i in subset:
        all_mask |= 1 << i
        if star[i]:
            target |= 1 << i
    ja = idx[AGE]
    skill_cols = [h for h in header if h not in set([TARGET, AGE] + GKS)]

    # Candidate stat conditions ("column >= threshold").
    conds = []
    for h in skill_cols:
        j = idx[h]
        vals = sorted(rows[i][j] for i in subset if rows[i][j] is not None)
        seen = set()
        for p in PCTS:
            t = round(percentile(vals, p))
            if t in seen:
                continue
            seen.add(t)
            m = mask_of(rows, j, ">=", t, subset)
            if m and m != all_mask:
                conds.append(((h, ">=", t), m))

    ages = sorted(set(int(round(rows[i][ja])) for i in subset
                      if rows[i][ja] is not None and rows[i][ja] <= YOUNG_MAX_AGE))
    best = None
    for a in ages:
        am = mask_of(rows, ja, "<=", a, subset)
        age_cond = (AGE, "<=", a)

        # Age cut on its own.
        sc = stats(am, target)
        cand = (sc[0], -1, [age_cond])
        if best is None or cand[:2] > best[0][:2]:
            best = (cand, sc)

        # Age cut plus one stat.
        singles = []
        for c, m in conds:
            mm = am & m
            sc = stats(mm, target)
            singles.append((sc[0], c, mm))
            cand = (sc[0], -2, [age_cond, c])
            if cand[:2] > best[0][:2]:
                best = (cand, sc)

        # Age cut plus two stats (beam over the best single stats).
        singles.sort(key=lambda t: -t[0])
        for f1, c1, m1 in singles[:BEAM]:
            for c2, m2 in conds:
                if c2[0] == c1[0]:
                    continue
                mm = m1 & m2
                sc = stats(mm, target)
                # Use a third condition only if it improves F1 by a clear margin.
                if sc[0] > best[0][0] + 0.005:
                    best = ((sc[0], -3, [age_cond, c1, c2]), sc)
    return best[0][2], best[1]


def apply_rule(rows, idx, rule, subset):
    m = 0
    for i in subset:
        ok = True
        for col, op, t in rule:
            v = rows[i][idx[col]]
            if v is None or (op == ">=" and v < t) or (op == "<=" and v > t):
                ok = False
                break
        if ok:
            m |= 1 << i
    return m


def main():
    header, rows = load(DATA)
    idx = {h: j for j, h in enumerate(header)}
    io, ia = idx[TARGET], idx[AGE]
    rows = [r for r in rows if r[io] is not None and r[ia] is not None]
    n = len(rows)
    ovrs = [r[io] for r in rows]
    ages = [r[ia] for r in rows]

    star = []
    for o, a in zip(ovrs, ages):
        m, s = peer_stats(a, ages, ovrs)
        star.append(a <= YOUNG_MAX_AGE and (o - m) / s >= Z_MIN)
    n_star = sum(star)

    print(f"Loaded {n} players from {DATA}")
    print(f"Future star = age <= {YOUNG_MAX_AGE} and OVR at least {Z_MIN:g} std "
          f"above players of the same age: {n_star} players\n")

    # Honest check: search on even rows, then score on the odd rows.
    even = list(range(0, n, 2))
    odd = list(range(1, n, 2))
    rule_e, sc_e = search(rows, header, idx, star, even)
    tmask_odd = sum(1 << i for i in odd if star[i])
    sc_o = stats(apply_rule(rows, idx, rule_e, odd), tmask_odd)
    txt = lambda rule: " AND ".join(f"{c} {op} {t}" for c, op, t in rule)
    print("Check: rule found on even rows only:")
    print(f"  {txt(rule_e)}")
    print(f"  even rows (fit) : F1 {sc_e[0]:.2f}, precision {sc_e[1]:.0%}, recall {sc_e[2]:.0%}")
    print(f"  odd rows (new)  : F1 {sc_o[0]:.2f}, precision {sc_o[1]:.0%}, "
          f"recall {sc_o[2]:.0%}\n")

    # Final rule: search on all players.
    rule, sc = search(rows, header, idx, star, list(range(n)))
    f1, prec, rec, tp, flagged = sc
    print("Rule of thumb (all conditions must hold):")
    for c, op, t in rule:
        print(f"  {c} {op} {t}")
    print(f"\nOn all {n} players: flags {flagged}, of which {tp} are future stars")
    print(f"  precision {prec:.0%} (flagged players who are stars), "
          f"recall {rec:.0%} (stars caught of {n_star}), F1 {f1:.2f}")

    hits = [i for i in range(n) if (apply_rule(rows, idx, rule, [i]) >> i) & 1]
    print("\nExample flagged players:")
    print(f"{'row':>5} {'age':>5} {'OVR':>5} {'star':>5}")
    for i in hits[:10]:
        print(f"{i:>5} {ages[i]:>5.0f} {ovrs[i]:>5.0f} {'yes' if star[i] else '':>5}")
    print("\nThis is a quick screening rule, not a guarantee of a star.")
    print()
    print(json.dumps({"rule": [[c, op, int(t)] for c, op, t in rule]}))


if __name__ == "__main__":
    main()
