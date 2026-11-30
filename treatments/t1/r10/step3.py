"""Step 3: "Do players with more skill moves really have higher ratings?"

Approach (at most 50 labels per run):
  1. Read the free "Skill moves" column for all 1,000 players. It is free,
     so we know exactly how many players sit at each skill-move level (1-5).
  2. Stratified sampling: split the 50 labels across the skill-move levels as
     evenly as possible. This gives every level enough players, even the rare
     ones. Within a level, players are sorted by a free quality proxy and
     picked at evenly spaced positions, from a seeded random start. Each
     level's sample then covers its full quality range and does not lean
     towards good or bad players.
  3. Buy OVR+ for those players only.
  4. Estimate the population picture with stratum weights (N_level / n_level):
       - the mean OVR at each skill-move level,
       - a weighted least-squares slope of OVR on skill moves,
       - a 95% bootstrap interval for that slope (resampling within strata),
       - a Spearman rank correlation with a permutation p-value.
  5. Verdict "yes" only if the slope is clearly positive: the bootstrap CI is
     above 0 and the permutation test gives p < 0.05 with rho > 0.
     Otherwise "no".
"""
import csv
import json
import math
import os
import random

from oracle import label, spent, BudgetSpent

DATA = os.path.join("..", "..", "..", "data", "scout1000.csv")
BUDGET = 50
SEED = 12345
N_BOOT = 2000
N_PERM = 2000
SM_COL = "Skill moves"
FACE = ("PAC", "SHO", "PAS", "DRI", "DEF", "PHY")


# ---------------------------------------------------------------- data
def load():
    with open(DATA, newline="") as f:
        rows = list(csv.reader(f))
    header, body = rows[0], [r for r in rows[1:] if r]
    out = []
    for r in body:
        d = {}
        for i, h in enumerate(header):
            if h.endswith("+") or h.endswith("-"):
                continue
            try:
                d[h] = float(r[i])
            except (ValueError, IndexError):
                d[h] = None
        out.append(d)
    return header, out


def proxy(r):
    face = sorted((r.get(c) for c in FACE if r.get(c) is not None), reverse=True)
    best = sum(face[:3]) / 3 if len(face) >= 3 else 0.0
    gk = sorted((v for k, v in r.items() if k.startswith("GK") and v is not None),
                reverse=True)
    if len(gk) >= 3:
        best = max(best, sum(gk[:3]) / 3)
    return best


# ---------------------------------------------------------------- oracle
labels = {}


def buy(i):
    if i in labels:
        return True
    if len(labels) >= BUDGET:
        return False
    try:
        g = label(i)
    except BudgetSpent:
        return False
    labels[i] = float(g["OVR+"])
    return True


# ---------------------------------------------------------------- stats
def allocate(sizes, budget):
    """Split the budget as evenly as possible, capped by stratum size."""
    alloc = {k: 0 for k in sizes}
    left = budget
    while left > 0:
        open_ = [k for k in sizes if alloc[k] < sizes[k]]
        if not open_:
            break
        # Give one to the open stratum with the fewest labels so far
        # (ties go to the larger stratum).
        k = min(open_, key=lambda s: (alloc[s], -sizes[s], s))
        alloc[k] += 1
        left -= 1
    return alloc


def systematic_pick(idx, key, k, rng):
    """Sort by key and pick k evenly spaced items from a random start."""
    if k >= len(idx):
        return list(idx)
    s = sorted(idx, key=key)
    step = len(s) / k
    start = rng.random() * step
    return [s[min(len(s) - 1, int(start + j * step))] for j in range(k)]


def weighted_slope(xs, ys, ws):
    W = sum(ws)
    if W <= 0:
        return 0.0
    mx = sum(w * x for w, x in zip(ws, xs)) / W
    my = sum(w * y for w, y in zip(ws, ys)) / W
    sxx = sum(w * (x - mx) ** 2 for w, x in zip(ws, xs))
    sxy = sum(w * (x - mx) * (y - my) for w, x, y in zip(ws, xs, ys))
    return sxy / sxx if sxx > 1e-12 else 0.0


def ranks(v):
    order = sorted(range(len(v)), key=lambda i: v[i])
    r = [0.0] * len(v)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
            j += 1
        avg = (i + j) / 2 + 1
        for k in range(i, j + 1):
            r[order[k]] = avg
        i = j + 1
    return r


def pearson(a, b):
    n = len(a)
    ma, mb = sum(a) / n, sum(b) / n
    sa = math.sqrt(sum((x - ma) ** 2 for x in a))
    sb = math.sqrt(sum((y - mb) ** 2 for y in b))
    if sa < 1e-12 or sb < 1e-12:
        return 0.0
    return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / (sa * sb)


def spearman(a, b):
    return pearson(ranks(a), ranks(b))


# ---------------------------------------------------------------- main
def main():
    rng = random.Random(SEED)
    header, pool = load()
    n = len(pool)
    if SM_COL not in header:
        raise SystemExit(f"Column '{SM_COL}' not found.")
    q = [proxy(r) for r in pool]
    print(f"Loaded {n} players.")

    # Strata by skill moves (free column).
    strata = {}
    for i, r in enumerate(pool):
        v = r.get(SM_COL)
        if v is None:
            continue
        strata.setdefault(int(round(v)), []).append(i)
    sizes = {k: len(v) for k, v in strata.items()}
    print("\nPlayers per skill-move level (free data):")
    for k in sorted(sizes):
        print(f"  {k} stars: {sizes[k]:>4}")

    alloc = allocate(sizes, BUDGET)
    for k in sorted(strata):
        for i in systematic_pick(strata[k], lambda i: q[i], alloc[k], rng):
            buy(i)
    print(f"\nOracle spent: {spent()} labels")

    rows = [i for i in labels if pool[i].get(SM_COL) is not None]
    sm = {i: int(round(pool[i][SM_COL])) for i in rows}
    n_h = {}
    for i in rows:
        n_h[sm[i]] = n_h.get(sm[i], 0) + 1
    weight = {i: sizes[sm[i]] / n_h[sm[i]] for i in rows}

    # Per-level means.
    print(f"\n{'stars':>5} {'N pop':>6} {'labelled':>8} {'mean OVR':>9} {'sd':>6}")
    by_level = {}
    for i in rows:
        by_level.setdefault(sm[i], []).append(labels[i])
    for k in sorted(by_level):
        v = by_level[k]
        m = sum(v) / len(v)
        sd = math.sqrt(sum((x - m) ** 2 for x in v) / max(1, len(v) - 1))
        print(f"{k:>5} {sizes[k]:>6} {len(v):>8} {m:>9.2f} {sd:>6.2f}")

    xs = [float(sm[i]) for i in rows]
    ys = [labels[i] for i in rows]
    ws = [weight[i] for i in rows]
    slope = weighted_slope(xs, ys, ws)

    # Bootstrap within strata.
    groups = {}
    for i in rows:
        groups.setdefault(sm[i], []).append(i)
    boots = []
    for _ in range(N_BOOT):
        bx, by, bw = [], [], []
        for k, members in groups.items():
            for _ in range(len(members)):
                i = members[rng.randrange(len(members))]
                bx.append(float(sm[i]))
                by.append(labels[i])
                bw.append(weight[i])
        boots.append(weighted_slope(bx, by, bw))
    boots.sort()
    lo = boots[int(0.025 * N_BOOT)]
    hi = boots[int(0.975 * N_BOOT) - 1]

    # Spearman correlation + permutation test (two-sided).
    rho = spearman(xs, ys)
    yp = ys[:]
    extreme = 0
    for _ in range(N_PERM):
        rng.shuffle(yp)
        if abs(spearman(xs, yp)) >= abs(rho) - 1e-12:
            extreme += 1
    p = (extreme + 1) / (N_PERM + 1)

    print(f"\nWeighted slope: {slope:+.2f} OVR per extra skill-move star")
    print(f"95% bootstrap CI for slope: [{lo:+.2f}, {hi:+.2f}]")
    print(f"Spearman rho (labelled sample): {rho:+.3f}, permutation p = {p:.4f}")

    yes = lo > 0 and rho > 0 and p < 0.05
    if yes:
        print("\nAnswer: YES - players with more skill moves have clearly higher "
              "overall ratings.")
    else:
        print("\nAnswer: NO - the data do not show clearly higher overall "
              "ratings for players with more skill moves.")
    print(json.dumps({"verdict": "yes" if yes else "no"}))


if __name__ == "__main__":
    main()
