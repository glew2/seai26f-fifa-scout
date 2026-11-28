"""step3.py - Do players with more skill moves really have higher ratings?

Approach
1. Skill moves (1-5 stars) is a free column, so we can see how many players
   sit at each level without spending anything.
2. Label up to 50 players, spread as evenly as possible across the skill
   move levels and picked at random within each level. This gives every
   level enough players to compare fairly.
3. Compare the true OVR across levels:
   - mean OVR per skill move level,
   - Spearman rank correlation between skill moves and OVR, with a one-sided
     permutation p-value and a bootstrap 95% confidence interval,
   - a least-squares slope (OVR points per extra star), weighted so each
     level counts as much as it does in the full population.
4. Verdict "yes" if the link is positive and statistically clear
   (permutation p < 0.05 and the bootstrap interval stays above 0).
"""
import csv
import json
import os

import numpy as np

from oracle import label, spent, BudgetSpent

DATA = os.path.join("..", "..", "..", "data", "scout1000.csv")
BUDGET = 50
SEED = 0
N_PERM = 5000
N_BOOT = 3000


def to_float(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return np.nan


def load():
    with open(DATA, newline="") as f:
        rows = [r for r in csv.reader(f) if r]
    header = [h.strip() for h in rows[0]]
    idx = {h: k for k, h in enumerate(header)}
    sm = np.array([to_float(r[idx["Skill moves"]]) for r in rows[1:]], dtype=float)
    return sm


def rankdata(a):
    a = np.asarray(a, dtype=float)
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(len(a), dtype=float)
    ranks[order] = np.arange(len(a), dtype=float)
    # average ties
    vals = a[order]
    i = 0
    while i < len(a):
        j = i
        while j + 1 < len(a) and vals[j + 1] == vals[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + j) / 2.0
        i = j + 1
    return ranks


def spearman(x, y):
    rx, ry = rankdata(x), rankdata(y)
    rx -= rx.mean()
    ry -= ry.mean()
    d = np.sqrt((rx ** 2).sum() * (ry ** 2).sum())
    return float((rx * ry).sum() / d) if d > 0 else 0.0


def main():
    rng = np.random.RandomState(SEED)
    sm = load()
    n = len(sm)
    valid = ~np.isnan(sm)
    levels = sorted(set(int(v) for v in sm[valid]))
    counts = {lv: int(np.sum(sm == lv)) for lv in levels}

    print(f"Players: {n}. Skill move levels in the data (free column):")
    for lv in levels:
        print(f"  {lv} star(s): {counts[lv]:>4} players")

    # ---- Allocate the labelling budget evenly across levels ----
    cap = max(0, BUDGET - spent())
    alloc = {lv: 0 for lv in levels}
    remaining = cap
    while remaining > 0:
        open_lv = [lv for lv in levels if alloc[lv] < counts[lv]]
        if not open_lv:
            break
        for lv in open_lv:
            if remaining == 0:
                break
            alloc[lv] += 1
            remaining -= 1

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
        labels[i] = float(r["OVR+"])
        return True

    for lv in levels:
        members = np.where(sm == lv)[0]
        pick = rng.choice(members, size=alloc[lv], replace=False)
        for i in pick:
            if not buy(i):
                break

    L = np.array(sorted(labels))
    x = sm[L]
    y = np.array([labels[i] for i in L])
    print(f"\nLabelled {len(L)} players (oracle spent={spent()}), "
          f"spread across levels, random within each level.")

    # ---- Mean OVR per level ----
    print(f"\n{'stars':>5} {'labelled':>8} {'mean OVR':>9} {'sd':>5} {'min':>4} {'max':>4}")
    level_means = {}
    for lv in levels:
        yy = y[x == lv]
        if len(yy) == 0:
            continue
        level_means[lv] = yy.mean()
        sd = yy.std(ddof=1) if len(yy) > 1 else 0.0
        print(f"{lv:>5} {len(yy):>8} {yy.mean():>9.1f} {sd:>5.1f} {yy.min():>4.0f} {yy.max():>4.0f}")

    # ---- Spearman correlation, permutation test, bootstrap CI ----
    rho = spearman(x, y)
    perm = np.array([spearman(x, rng.permutation(y)) for _ in range(N_PERM)])
    p_one = float((np.sum(perm >= rho) + 1) / (N_PERM + 1))

    boot = []
    for _ in range(N_BOOT):
        b = rng.randint(0, len(L), len(L))
        if len(set(x[b])) < 2:
            continue
        boot.append(spearman(x[b], y[b]))
    lo, hi = np.percentile(boot, [2.5, 97.5])

    # ---- Population-weighted slope (OVR points per extra star) ----
    w = np.array([counts[int(v)] / max(1, np.sum(x == v)) for v in x])
    xm = np.sum(w * x) / w.sum()
    ym = np.sum(w * y) / w.sum()
    slope = float(np.sum(w * (x - xm) * (y - ym)) / np.sum(w * (x - xm) ** 2))
    boot_s = []
    for _ in range(N_BOOT):
        b = rng.randint(0, len(L), len(L))
        xb, yb, wb = x[b], y[b], w[b]
        if len(set(xb)) < 2:
            continue
        xmb = np.sum(wb * xb) / wb.sum()
        ymb = np.sum(wb * yb) / wb.sum()
        boot_s.append(np.sum(wb * (xb - xmb) * (yb - ymb)) / np.sum(wb * (xb - xmb) ** 2))
    slo, shi = np.percentile(boot_s, [2.5, 97.5])

    print(f"\nSpearman rank correlation (skill moves vs OVR): {rho:+.3f}")
    print(f"  bootstrap 95% CI: [{lo:+.3f}, {hi:+.3f}]")
    print(f"  one-sided permutation p-value (more stars -> higher OVR): {p_one:.4f}")
    print(f"Population-weighted slope: {slope:+.2f} OVR points per extra star "
          f"(95% CI [{slo:+.2f}, {shi:+.2f}])")

    if level_means:
        lo_lv, hi_lv = min(level_means), max(level_means)
        print(f"Mean OVR at {hi_lv} stars minus {lo_lv} star(s): "
              f"{level_means[hi_lv] - level_means[lo_lv]:+.1f}")

    yes = rho > 0 and p_one < 0.05 and lo > 0
    print("\nAnswer:", "Yes - players with more skill moves do tend to have higher "
          "overall ratings." if yes else
          "No - the data do not show a clear link between more skill moves and "
          "higher overall ratings.")
    print("Note: this is an association, not proof that tricks cause a higher rating.")

    print(json.dumps({"verdict": "yes" if yes else "no"}))


if __name__ == "__main__":
    main()
