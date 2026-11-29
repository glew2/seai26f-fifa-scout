"""step3.py - Do players with more skill moves really have higher ratings?

Approach (label budget: 50 players):
  1. Read the free column "Skill moves" for all 1,000 players (no labels needed).
  2. Spend the 50 labels on a stratified random sample: split the budget as evenly
     as possible across skill-move levels, then pick players at random within each
     level. Random picks avoid biasing OVR within a level; even strata give every
     level enough players to compare.
  3. Measure the link between skill moves and OVR+ on the labelled players:
       - mean OVR per skill-move level,
       - Spearman rank correlation with a permutation-test p-value,
       - a bootstrap 95% confidence interval for the correlation,
       - the mean OVR gap between high (4-5 stars) and low (1-2 stars) players.
  4. Verdict "yes" if the correlation is positive and significant
     (p < 0.05 and the bootstrap interval lies above 0), otherwise "no".
"""
import csv
import json
import os
import numpy as np
from oracle import label, spent, BudgetSpent

PATH = os.path.join("..", "..", "..", "data", "scout1000.csv")
BUDGET = 50
RNG = np.random.default_rng(0)
N_PERM = 5000
N_BOOT = 5000


def load(path):
    with open(path, newline="") as f:
        rows = [r for r in csv.reader(f) if r]
    header = rows[0]
    k = header.index("Skill moves")

    def num(v):
        try:
            return float(v)
        except ValueError:
            return np.nan

    sm = np.array([num(r[k]) if k < len(r) else np.nan for r in rows[1:]], dtype=float)
    return sm


labels = {}


def buy(i):
    i = int(i)
    if i in labels:
        return True
    if spent() >= BUDGET:
        return False
    try:
        labels[i] = label(i)
        return True
    except BudgetSpent:
        return False


def rankdata(a):
    a = np.asarray(a, dtype=float)
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(len(a))
    sa = a[order]
    i = 0
    while i < len(a):
        j = i
        while j + 1 < len(a) and sa[j + 1] == sa[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1
        i = j + 1
    return ranks


def spearman(x, y):
    rx, ry = rankdata(x), rankdata(y)
    rx, ry = rx - rx.mean(), ry - ry.mean()
    d = np.sqrt((rx ** 2).sum() * (ry ** 2).sum())
    return float((rx * ry).sum() / d) if d > 0 else 0.0


def main():
    sm = load(PATH)
    valid = np.where(~np.isnan(sm))[0]
    levels = sorted(set(int(v) for v in sm[valid]))
    print(f"Loaded {len(sm)} players; skill-move levels present: {levels}")
    for lv in levels:
        print(f"  {lv} star(s): {int(np.sum(sm == lv))} players")

    # Stratified allocation: as even as possible, capped by availability.
    pools = {lv: list(RNG.permutation(np.where(sm == lv)[0])) for lv in levels}
    alloc = {lv: 0 for lv in levels}
    left = min(BUDGET, len(valid))
    while left > 0:
        open_lv = [lv for lv in levels if alloc[lv] < len(pools[lv])]
        if not open_lv:
            break
        for lv in open_lv:
            if left == 0:
                break
            alloc[lv] += 1
            left -= 1
    print("Labels planned per level:", {lv: alloc[lv] for lv in levels})

    for lv in levels:
        for i in pools[lv][:alloc[lv]]:
            if not buy(i):
                break
    print(f"Labels bought: {spent()} / {BUDGET}")

    idx = np.array(sorted(labels))
    x = sm[idx]
    y = np.array([labels[i]["OVR+"] for i in idx], dtype=float)

    print("\nMean OVR by skill moves (labelled sample):")
    print(f"{'stars':>5} {'n':>3} {'mean OVR':>9} {'sd':>6}")
    for lv in levels:
        m = x == lv
        if m.any():
            sd = y[m].std(ddof=1) if m.sum() > 1 else 0.0
            print(f"{lv:>5} {int(m.sum()):>3} {y[m].mean():>9.1f} {sd:>6.1f}")

    rho = spearman(x, y)
    perm = np.array([spearman(RNG.permutation(x), y) for _ in range(N_PERM)])
    p_one = (np.sum(perm >= rho) + 1) / (N_PERM + 1)
    boots = []
    n = len(y)
    for _ in range(N_BOOT):
        b = RNG.integers(0, n, n)
        if len(set(x[b])) > 1:
            boots.append(spearman(x[b], y[b]))
    lo, hi = np.percentile(boots, [2.5, 97.5])

    slope = np.polyfit(x, y, 1)[0] if len(set(x)) > 1 else 0.0
    hi_m, lo_m = x >= 4, x <= 2
    gap = (y[hi_m].mean() - y[lo_m].mean()) if hi_m.any() and lo_m.any() else float("nan")

    print(f"\nSpearman correlation (skill moves vs OVR): {rho:.3f}")
    print(f"Permutation p-value (one-sided, positive): {p_one:.4f}")
    print(f"Bootstrap 95% CI for correlation: [{lo:.3f}, {hi:.3f}]")
    print(f"Linear slope: {slope:+.2f} OVR per extra skill-move star")
    print(f"Mean OVR gap, 4-5 stars minus 1-2 stars: {gap:+.1f}")

    yes = rho > 0 and p_one < 0.05 and lo > 0
    if yes:
        print("\nAnswer: yes - players with more skill moves have clearly higher ratings.")
    else:
        print("\nAnswer: no - the data do not show a clear rise in rating with skill moves.")
    print(json.dumps({"verdict": "yes" if yes else "no"}))


if __name__ == "__main__":
    main()
