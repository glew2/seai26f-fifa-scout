"""
step3.py - "Do players with more skill moves really have higher ratings?"

Approach:
  1. Read the free columns for all 1,000 players. "Skill moves" is free to read.
     OVR+ is hidden and costs one label per player.
  2. Spend the 50 labels as a stratified random sample over the skill-move
     levels (1..5 stars). Each level gets about the same number of labels.
     Rare levels give up their unused share to the other levels. Within a
     level, players are drawn at random, so each level's mean rating is a
     fair estimate.
  3. Measure the link between skill moves and true OVR in three ways:
       - mean OVR per skill-move level (with standard errors)
       - Spearman rank correlation, with a one-sided permutation p-value
       - least-squares slope (OVR points per extra star), with a 95%
         bootstrap confidence interval
  4. Verdict "yes" if the relationship is positive and significant:
     rho > 0, permutation p < 0.05, and the bootstrap CI for the slope
     lies above 0. Otherwise "no".
"""
import csv
import json
import os

import numpy as np

from oracle import label, spent, BudgetSpent

BUDGET = 50
RNG = 42
N_PERM = 20000
N_BOOT = 5000


def find_csv():
    rel = os.path.join("..", "..", "..", "data", "scout1000.csv")
    for base in (os.getcwd(), os.path.dirname(os.path.abspath(__file__))):
        p = os.path.normpath(os.path.join(base, rel))
        if os.path.exists(p):
            return p
    return rel


def load(path):
    with open(path, newline="") as f:
        rows = [r for r in csv.reader(f) if r]
    header = [h.strip() for h in rows[0]]
    data = rows[1:]
    col = {h: i for i, h in enumerate(header)}
    sm_name = next((h for h in header if h.lower().replace("_", " ") == "skill moves"),
                   None)
    if sm_name is None:
        raise SystemExit("No 'Skill moves' column found")
    j = col[sm_name]
    sm = []
    for r in data:
        v = r[j].strip() if j < len(r) else ""
        sm.append(float(v) if v not in ("", "?") else np.nan)
    return np.array(sm, dtype=float)


def rankdata(a):
    a = np.asarray(a, dtype=float)
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(len(a), dtype=float)
    sa = a[order]
    i = 0
    while i < len(a):
        k = i
        while k + 1 < len(a) and sa[k + 1] == sa[i]:
            k += 1
        ranks[order[i:k + 1]] = (i + k) / 2.0 + 1
        i = k + 1
    return ranks


def pearson(x, y):
    x = x - x.mean()
    y = y - y.mean()
    d = np.sqrt((x ** 2).sum() * (y ** 2).sum())
    return float((x * y).sum() / d) if d > 0 else 0.0


def allocate(counts, budget):
    """Spread the budget evenly over levels, capped by each level's size."""
    levels = sorted(counts)
    alloc = {L: 0 for L in levels}
    left = budget
    open_lv = [L for L in levels if counts[L] > 0]
    while left > 0 and open_lv:
        share = max(left // len(open_lv), 1)
        for L in list(open_lv):
            if left == 0:
                break
            add = min(share, counts[L] - alloc[L], left)
            alloc[L] += add
            left -= add
            if alloc[L] >= counts[L]:
                open_lv.remove(L)
    return alloc


def main():
    path = find_csv()
    sm = load(path)
    n = len(sm)
    rng = np.random.default_rng(RNG)
    valid = np.where(~np.isnan(sm))[0]
    levels = sorted(set(int(v) for v in sm[valid]))
    counts = {L: int((sm[valid] == L).sum()) for L in levels}
    print(f"Loaded {n} players from {path}")
    print("Players per skill-move level: "
          + ", ".join(f"{L}*: {counts[L]}" for L in levels))

    alloc = allocate(counts, BUDGET)
    print("Labels allocated per level:   "
          + ", ".join(f"{L}*: {alloc[L]}" for L in levels))

    # ---- stratified random labelling ----
    y = {}
    for L in levels:
        members = valid[sm[valid] == L]
        pick = rng.choice(members, size=alloc[L], replace=False) if alloc[L] else []
        for i in pick:
            if len(y) >= BUDGET:
                break
            try:
                y[int(i)] = float(label(int(i))["OVR+"])
            except BudgetSpent:
                break
    idx = np.array(sorted(y))
    O = np.array([y[i] for i in idx])
    S = sm[idx]
    print(f"Labels spent: {spent()} / {BUDGET}")

    # ---- per-level summary ----
    print(f"\n{'stars':>5} {'n':>3} {'mean OVR':>9} {'s.e.':>6} {'min':>5} {'max':>5}")
    means = {}
    for L in levels:
        o = O[S == L]
        if len(o) == 0:
            continue
        se = o.std(ddof=1) / np.sqrt(len(o)) if len(o) > 1 else float("nan")
        means[L] = o.mean()
        print(f"{L:>5} {len(o):>3} {o.mean():>9.1f} {se:>6.1f} "
              f"{o.min():>5.0f} {o.max():>5.0f}")

    # ---- Spearman correlation + permutation test ----
    rS, rO = rankdata(S), rankdata(O)
    rho = pearson(rS, rO)
    perm = np.empty(N_PERM)
    for b in range(N_PERM):
        perm[b] = pearson(rS, rng.permutation(rO))
    p_one = (1 + (perm >= rho).sum()) / (N_PERM + 1)
    print(f"\nSpearman rho (skill moves vs OVR): {rho:+.3f}")
    print(f"One-sided permutation p-value (rho > 0): {p_one:.4f}")

    # ---- slope with bootstrap CI ----
    def slope(s, o):
        v = np.var(s)
        return float(np.cov(s, o, bias=True)[0, 1] / v) if v > 0 else 0.0

    b0 = slope(S, O)
    boots = []
    m = len(S)
    for _ in range(N_BOOT):
        k = rng.integers(0, m, m)
        boots.append(slope(S[k], O[k]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    print(f"Slope: {b0:+.2f} OVR points per extra skill-move star "
          f"(95% bootstrap CI {lo:+.2f} to {hi:+.2f})")

    yes = rho > 0 and p_one < 0.05 and lo > 0
    if yes:
        print("\nAnswer: YES - players with more skill moves have clearly "
              "higher overall ratings in this data.")
    else:
        print("\nAnswer: NO - the labelled sample does not show a reliable "
              "rise in overall rating with more skill moves.")
    print(json.dumps({"verdict": "yes" if yes else "no"}))


if __name__ == "__main__":
    main()
