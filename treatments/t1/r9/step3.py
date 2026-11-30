"""step3.py - Do players with more skill moves really have higher ratings?

Approach (standard library only):
1. Read "Skill moves" (free) for all 1,000 players.
2. Spend the 50-label budget on a stratified random sample. Each skill-move
   level gets a near-equal share, capped by its size, so every level is
   represented.
3. Buy OVR+ for the sampled players. Report the mean OVR per level, weighted
   back to the pool's level sizes.
4. Test the association with:
   - Spearman rank correlation between skill moves and OVR,
   - a permutation test (one-sided: higher skill moves -> higher OVR),
   - a weighted least-squares slope (OVR points per extra skill-move star),
     with a bootstrap 95% interval.
5. As context, check how skill moves relate to the free face-stat average
   across all 1,000 players.
Verdict "yes" if the rank correlation is positive and the permutation
p-value is below 0.05 and the bootstrap slope interval is above 0.
"""
import csv
import json
import math
import os
import random

from oracle import label, spent, BudgetSpent

PATH = os.path.join("..", "..", "..", "data", "scout1000.csv")
BUDGET = 50
N_PERM = 5000
N_BOOT = 2000
ALPHA = 0.05
random.seed(12345)


def to_float(s):
    try:
        v = float(s)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def load(path):
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = [h.strip() for h in next(reader)]
        rows = [r for r in reader if r and any(c.strip() for c in r)]
    return header, rows


def ranks(v):
    order = sorted(range(len(v)), key=lambda i: v[i])
    r = [0.0] * len(v)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            r[order[k]] = avg
        i = j + 1
    return r


def pearson(x, y):
    n = len(x)
    if n < 3:
        return 0.0
    mx, my = sum(x) / n, sum(y) / n
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    sxx = sum((a - mx) ** 2 for a in x)
    syy = sum((b - my) ** 2 for b in y)
    if sxx <= 0 or syy <= 0:
        return 0.0
    return sxy / math.sqrt(sxx * syy)


def spearman(x, y):
    return pearson(ranks(x), ranks(y))


def wls_slope(x, y, w):
    sw = sum(w)
    if sw <= 0:
        return 0.0
    mx = sum(wi * a for wi, a in zip(w, x)) / sw
    my = sum(wi * b for wi, b in zip(w, y)) / sw
    sxx = sum(wi * (a - mx) ** 2 for wi, a in zip(w, x))
    sxy = sum(wi * (a - mx) * (b - my) for wi, a, b in zip(w, x, y))
    return sxy / sxx if sxx > 1e-12 else 0.0


def main():
    header, rows = load(PATH)
    idx = {h: k for k, h in enumerate(header)}
    if "Skill moves" not in idx:
        raise SystemExit("Column 'Skill moves' not found.")
    sm_col = idx["Skill moves"]
    n = len(rows)

    sm = []
    for r in rows:
        v = to_float(r[sm_col]) if sm_col < len(r) else None
        sm.append(None if v is None else int(round(v)))
    print(f"Loaded {n} players.")

    # strata by skill-move level
    strata = {}
    for i, v in enumerate(sm):
        if v is not None:
            strata.setdefault(v, []).append(i)
    levels = sorted(strata)
    print("\nPool size per skill-move level:")
    for L in levels:
        print(f"  {L} stars: {len(strata[L])}")

    # free context: skill moves vs face-stat average across the whole pool
    face = [c for c in ["PAC", "SHO", "PAS", "DRI", "DEF", "PHY"] if c in idx]
    if face:
        xs, fs = [], []
        for i, r in enumerate(rows):
            vals = [to_float(r[idx[c]]) for c in face if idx[c] < len(r)]
            vals = [v for v in vals if v is not None]
            if sm[i] is not None and vals:
                xs.append(sm[i])
                fs.append(sum(vals) / len(vals))
        print(f"\n(Free context) Spearman(skill moves, face-stat mean) over pool: "
              f"{spearman(xs, fs):.3f}")

    # near-equal allocation of the budget across levels, capped by stratum size
    alloc = {L: 0 for L in levels}
    remaining = BUDGET
    open_levels = [L for L in levels if strata[L]]
    while remaining > 0 and open_levels:
        progressed = False
        for L in list(open_levels):
            if remaining == 0:
                break
            if alloc[L] < len(strata[L]):
                alloc[L] += 1
                remaining -= 1
                progressed = True
            else:
                open_levels.remove(L)
        if not progressed:
            break

    chosen = []
    for L in levels:
        chosen += random.sample(strata[L], alloc[L])

    ovr = {}
    for i in chosen:
        if spent() >= BUDGET:
            break
        try:
            lab = label(i)
        except BudgetSpent:
            break
        v = to_float(lab.get("OVR+"))
        if v is not None:
            ovr[i] = v
    print(f"\nLabels used: {spent()} / {BUDGET}")

    ids = list(ovr)
    x = [sm[i] for i in ids]
    y = [ovr[i] for i in ids]
    # design weights: pool stratum size / sampled count in that stratum
    got = {}
    for i in ids:
        got[sm[i]] = got.get(sm[i], 0) + 1
    w = [len(strata[sm[i]]) / got[sm[i]] for i in ids]

    print(f"\n{'stars':>5} {'pool':>5} {'labelled':>8} {'mean OVR':>9} {'sd':>6}")
    level_means = {}
    for L in levels:
        ys = [ovr[i] for i in ids if sm[i] == L]
        if not ys:
            print(f"{L:>5} {len(strata[L]):>5} {0:>8} {'-':>9} {'-':>6}")
            continue
        m = sum(ys) / len(ys)
        s = math.sqrt(sum((a - m) ** 2 for a in ys) / max(len(ys) - 1, 1))
        level_means[L] = m
        print(f"{L:>5} {len(strata[L]):>5} {len(ys):>8} {m:>9.2f} {s:>6.2f}")

    rho = spearman(x, y)
    # permutation test (one-sided, positive association), permuting within the sample
    ry = ranks(y)
    rx = ranks(x)
    obs = pearson(rx, ry)
    count = 0
    yp = ry[:]
    for _ in range(N_PERM):
        random.shuffle(yp)
        if pearson(rx, yp) >= obs - 1e-12:
            count += 1
    p_perm = (count + 1) / (N_PERM + 1)

    slope = wls_slope(x, y, w)
    # stratified bootstrap of the weighted slope
    by_level = {}
    for k, i in enumerate(ids):
        by_level.setdefault(sm[i], []).append(k)
    boots = []
    for _ in range(N_BOOT):
        bx, by, bw = [], [], []
        for L, ks in by_level.items():
            for _ in range(len(ks)):
                k = random.choice(ks)
                bx.append(x[k]); by.append(y[k]); bw.append(w[k])
        boots.append(wls_slope(bx, by, bw))
    boots.sort()
    lo = boots[int(0.025 * len(boots))]
    hi = boots[min(int(0.975 * len(boots)), len(boots) - 1)]

    # pool-weighted mean OVR among low (<=2) vs high (>=4) skill movers
    def wmean(sel):
        num = sum(w[k] * y[k] for k in range(len(ids)) if sel(x[k]))
        den = sum(w[k] for k in range(len(ids)) if sel(x[k]))
        return num / den if den > 0 else float("nan")
    low_m, high_m = wmean(lambda v: v <= 2), wmean(lambda v: v >= 4)

    print(f"\nSpearman rho (skill moves vs OVR): {rho:.3f}")
    print(f"Permutation p-value (one-sided, {N_PERM} perms): {p_perm:.4f}")
    print(f"Weighted slope: {slope:+.2f} OVR per extra star "
          f"(95% bootstrap CI {lo:+.2f} to {hi:+.2f})")
    print(f"Pool-weighted mean OVR: <=2 stars {low_m:.2f}, >=4 stars {high_m:.2f}")

    yes = rho > 0 and p_perm < ALPHA and lo > 0
    if yes:
        print("\nAnswer: Yes - players with more skill moves have clearly higher ratings.")
    else:
        print("\nAnswer: No - the data do not show reliably higher ratings for "
              "players with more skill moves.")
    print(json.dumps({"verdict": "yes" if yes else "no"}))


if __name__ == "__main__":
    main()
