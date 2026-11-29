"""Step 5: why are the low-rated players low-rated?

Approach:
  1. Use the free columns to build a rough rating proxy for every player.
     Split the pool into 10 strata by this proxy and label 5 random players
     from each stratum, for 50 labels in total. The labelled sample then
     covers the full range from weak to strong players.
  2. Explain low ratings among outfield players. Goalkeepers are judged on
     different stats, so they are reported separately. Every outfield
     player in the sample is a pool player with a bought OVR+.
     "Low-rated" means the bottom third of labelled OVR.
  3. For every free stat (goalkeeper columns excluded), measure:
       - gap: how far the low-rated players fall below the rest, in pool
         standard deviations (rest mean - low mean) / pool sd;
       - Spearman rho between the stat and OVR over all labelled outfielders;
       - a one-sided permutation p-value for the gap.
     A stat is "to blame" when low-rated players are clearly behind on it
     (positive gap, positive rho, p < 0.05). Blame = gap * rho, so a stat
     must both separate the groups and track rating across the whole range.
  4. Print the ranked table and the 3 stats most to blame.
"""
import csv
import json
import os
import random

from oracle import label, spent, BudgetSpent

PATH = os.path.join("..", "..", "..", "data", "scout1000.csv")
BUDGET = 50
STRATA = 10
SEED = 5
N_PERM = 2000
ALPHA = 0.05
LOW_FRAC = 1.0 / 3.0

FACE = ["PAC", "SHO", "PAS", "DRI", "DEF", "PHY"]
GK = ["GK Diving", "GK Handling", "GK Kicking", "GK Positioning", "GK Reflexes"]


def load():
    with open(PATH, newline="") as f:
        r = csv.reader(f)
        header = [h.strip() for h in next(r)]
        rows = []
        for line in r:
            if not line or all(not v.strip() for v in line):
                continue
            vals = []
            for v in line:
                v = v.strip()
                try:
                    vals.append(None if v in ("?", "") else float(v))
                except ValueError:
                    vals.append(None)
            rows.append(vals)
    return header, rows


def mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def std(xs):
    if len(xs) < 2:
        return 1.0
    m = mean(xs)
    return (sum((x - m) ** 2 for x in xs) / (len(xs) - 1)) ** 0.5 or 1.0


def ranks(xs):
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1
        for k in range(i, j + 1):
            r[order[k]] = avg
        i = j + 1
    return r


def pearson(x, y):
    mx, my = mean(x), mean(y)
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    sxx = sum((a - mx) ** 2 for a in x)
    syy = sum((b - my) ** 2 for b in y)
    if sxx <= 0 or syy <= 0:
        return 0.0
    return sxy / (sxx * syy) ** 0.5


def main():
    header, rows = load()
    col = {h: i for i, h in enumerate(header)}
    n = len(rows)
    goals = [h for h in header if h.endswith("+") or h.endswith("-")]

    def g(r, c):
        v = r[col[c]]
        return 0.0 if v is None else v

    def is_keeper(r):
        fs = sorted((g(r, c) for c in FACE), reverse=True)
        return mean([g(r, c) for c in GK]) > mean(fs[:4])

    def rating_proxy(r):
        fs = sorted((g(r, c) for c in FACE), reverse=True)
        return max(mean(fs[:4]), mean([g(r, c) for c in GK])) * 0.7 \
            + g(r, "Reactions") * 0.3

    keeper = [is_keeper(r) for r in rows]
    rp = [rating_proxy(r) for r in rows]

    # Stratified sample across the rating-proxy range.
    order = sorted(range(n), key=lambda i: rp[i])
    rng = random.Random(SEED)
    per = BUDGET // STRATA
    sample = []
    for s in range(STRATA):
        lo, hi = s * n // STRATA, (s + 1) * n // STRATA
        sample += rng.sample(order[lo:hi], min(per, hi - lo))

    labels = {}
    for i in sample:
        if i in labels:
            continue
        if spent() >= BUDGET:
            break
        try:
            labels[i] = label(i)
        except BudgetSpent:
            break
    print(f"Labelled {len(labels)} players across {STRATA} rating-proxy strata "
          f"(spent {spent()}/{BUDGET})")

    L = list(labels)
    out = [i for i in L if not keeper[i]]
    gks = [i for i in L if keeper[i]]
    if len(out) < 8:
        out = L  # fall back to everyone if too few outfielders
    y = [labels[i]["OVR+"] for i in out]
    cut = sorted(y)[max(0, int(round(LOW_FRAC * len(y))) - 1)]
    low = [k for k in range(len(out)) if y[k] <= cut]
    rest = [k for k in range(len(out)) if y[k] > cut]
    print(f"Outfield players labelled: {len(out)}; low-rated (OVR <= {cut:.0f}): "
          f"{len(low)}, rest: {len(rest)}")
    print(f"  mean OVR low {mean([y[k] for k in low]):.1f}, "
          f"rest {mean([y[k] for k in rest]):.1f}")
    if gks:
        gy = sorted(labels[i]["OVR+"] for i in gks)
        print(f"Goalkeepers labelled: {len(gks)} (OVR {gy[0]:.0f}-{gy[-1]:.0f}); "
              f"judged on GK stats, left out of the outfield analysis.")

    stats = [h for h in header if h not in goals and h not in GK]
    pool_sd = {c: std([g(r, c) for r in rows if not keeper[r and 0 or 0] or True])
               for c in stats}
    pool_sd = {c: std([g(rows[i], c) for i in range(n) if not keeper[i]])
               for c in stats}

    prng = random.Random(SEED + 1)
    ry = ranks(y)
    results = []
    nl = len(low)
    for c in stats:
        x = [g(rows[i], c) for i in out]
        gap = (mean([x[k] for k in rest]) - mean([x[k] for k in low])) / pool_sd[c]
        rho = pearson(ranks(x), ry)
        # permutation p-value: shuffle which players are "low"
        idx = list(range(len(x)))
        tot = sum(x)
        obs = mean([x[k] for k in rest]) - mean([x[k] for k in low])
        hits = 0
        for _ in range(N_PERM):
            prng.shuffle(idx)
            sl = sum(x[k] for k in idx[:nl])
            d = (tot - sl) / (len(x) - nl) - sl / nl
            if d >= obs - 1e-12:
                hits += 1
        p = (hits + 1) / (N_PERM + 1)
        blame = gap * rho if (gap > 0 and rho > 0) else 0.0
        results.append((c, gap, rho, p, blame,
                        mean([x[k] for k in low]), mean([x[k] for k in rest])))

    sig = [r for r in results if r[3] < ALPHA and r[4] > 0]
    sig.sort(key=lambda r: -r[4])
    others = sorted((r for r in results if r not in sig), key=lambda r: -r[4])
    ranked = sig + others

    print()
    print("Where low-rated outfield players fall behind (most to blame first):")
    print(f"{'stat':<20} {'low':>6} {'rest':>6} {'gap(sd)':>8} {'rho':>6} "
          f"{'p':>7} {'blame':>6}")
    for c, gap, rho, p, blame, ml, mr in ranked[:15]:
        mark = "*" if (p < ALPHA and blame > 0) else " "
        print(f"{c:<20} {ml:>6.1f} {mr:>6.1f} {gap:>+8.2f} {rho:>+6.2f} "
              f"{p:>7.4f} {blame:>6.2f}{mark}")
    print("(* = low-rated players significantly behind, p < 0.05)")

    top = [r[0] for r in ranked[:3]]
    print()
    print("Answer: low-rated players are low-rated mainly because they are weak in "
          + ", ".join(f"{c} ({r[1]:+.2f} sd behind)" for c, r in
                      zip(top, ranked[:3])) + ".")
    print(json.dumps({"stats": top}))


if __name__ == "__main__":
    main()
