"""Step 3: do players with more skill moves really have higher ratings?

Approach:
1. Read the free columns. "Skill moves" is free, so we know how many players
   are at each level (1-5 stars) without spending labels.
2. Spend the 50-label budget as a stratified random sample. Labels are dealt
   round-robin across the skill-move levels, so every level gets about the
   same number. Players inside each level are picked at random, so each
   level's mean OVR is unbiased.
3. Measure the link on the labelled players:
   - mean OVR per skill-move level, with a 95% bootstrap interval
   - Spearman rank correlation, with a permutation p-value
   - population-weighted least-squares slope (OVR points per extra star).
     Each level is weighted by its share of the 1,000 players.
     A stratified bootstrap gives a 95% interval for the slope.
4. As context, also check the same link restricted to outfield players.
   Goalkeepers nearly all have 1 star, which could hide or mimic a trend.
5. Verdict "yes" only if the correlation is positive and significant
   (p < 0.05) AND the slope's 95% interval lies above zero.
"""
import csv
import json
import os

import numpy as np

from oracle import label, spent, BudgetSpent

PATH = os.path.join("..", "..", "..", "data", "scout1000.csv")
BUDGET = 50
SEED = 0
N_PERM = 5000
N_BOOT = 3000
GK = ["GK Diving", "GK Handling", "GK Kicking", "GK Positioning", "GK Reflexes"]
MAIN = ["PAC", "SHO", "PAS", "DRI", "DEF", "PHY"]


def num(s):
    try:
        return float(str(s).strip())
    except ValueError:
        return np.nan


def load(path):
    with open(path, newline="") as f:
        rows = [r for r in csv.reader(f) if r]
    header = [h.strip() for h in rows[0]]
    data = rows[1:]
    cols = {h: np.array([num(r[i]) if i < len(r) else np.nan for r in data])
            for i, h in enumerate(header)}
    return header, cols, len(data)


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
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1
        i = j + 1
    return ranks


def spearman(x, y):
    rx, ry = rankdata(x), rankdata(y)
    if rx.std() == 0 or ry.std() == 0:
        return 0.0
    return float(np.corrcoef(rx, ry)[0, 1])


def wslope(x, y, w):
    w = w / w.sum()
    mx, my = np.sum(w * x), np.sum(w * y)
    vx = np.sum(w * (x - mx) ** 2)
    return float(np.sum(w * (x - mx) * (y - my)) / vx) if vx > 0 else 0.0


def is_outfield(cols, i):
    g = [cols[c][i] for c in GK if c in cols]
    m = [cols[c][i] for c in MAIN if c in cols]
    if not g or not m:
        return True
    return np.nanmean(g) < np.nanmean(m)


def main():
    rng = np.random.default_rng(SEED)
    header, cols, n = load(PATH)
    sm = cols["Skill moves"].copy()
    med = np.nanmedian(sm)
    sm[np.isnan(sm)] = med
    sm = np.round(sm).astype(int)

    levels, counts = np.unique(sm, return_counts=True)
    pop_share = {int(l): c / n for l, c in zip(levels, counts)}
    print(f"Loaded {n} players. Skill-move levels in the pool (free column):")
    for l, c in zip(levels, counts):
        print(f"  {l} star(s): {c:>4} players")

    # Free-column context: skill moves vs mean of six main ratings (all 1,000).
    main_cols = [cols[c] for c in MAIN if c in cols]
    if main_cols:
        mm = np.nanmean(np.column_stack(main_cols), axis=1)
        print(f"Free context: Spearman(skill moves, mean main rating) on all "
              f"{n} players = {spearman(sm, mm):+.3f}")

    # Stratified random sample, round-robin across levels.
    queues = {int(l): list(rng.permutation(np.where(sm == l)[0])) for l in levels}
    chosen = []
    while len(chosen) < BUDGET and any(queues.values()):
        for l in sorted(queues):
            if queues[l] and len(chosen) < BUDGET:
                chosen.append(int(queues[l].pop()))

    labels = {}
    for i in chosen:
        try:
            r = label(i)
        except BudgetSpent:
            break
        labels[i] = float(r["OVR+"])
    print(f"\nLabelled {len(labels)} players (oracle spent {spent()}).")

    idx = np.array(sorted(labels))
    x = sm[idx].astype(float)
    y = np.array([labels[i] for i in idx])
    lv = sm[idx]

    # Per-level means with bootstrap intervals.
    print("\nMean OVR by skill moves (labelled sample):")
    print(f"{'stars':>5} {'n':>3} {'mean':>6} {'95% CI':>15}")
    for l in sorted(set(lv.tolist())):
        v = y[lv == l]
        bs = [rng.choice(v, len(v)).mean() for _ in range(1000)] if len(v) > 1 else [v.mean()]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        print(f"{l:>5} {len(v):>3} {v.mean():>6.1f}   [{lo:5.1f}, {hi:5.1f}]")

    # Spearman + permutation test.
    rho = spearman(x, y)
    perm = np.array([spearman(x, rng.permutation(y)) for _ in range(N_PERM)])
    p_one = (np.sum(perm >= rho) + 1) / (N_PERM + 1)
    print(f"\nSpearman rho (skill moves vs OVR) = {rho:+.3f}, "
          f"one-sided permutation p = {p_one:.4f}")

    # Population-weighted slope + stratified bootstrap.
    samp_n = {l: int(np.sum(lv == l)) for l in set(lv.tolist())}
    w = np.array([pop_share[int(l)] / samp_n[int(l)] for l in lv])
    slope = wslope(x, y, w)
    groups = {l: np.where(lv == l)[0] for l in samp_n}
    boots = []
    for _ in range(N_BOOT):
        b = np.concatenate([rng.choice(g, len(g)) for g in groups.values()])
        boots.append(wslope(x[b], y[b], w[b]))
    s_lo, s_hi = np.percentile(boots, [2.5, 97.5])
    print(f"Population-weighted slope = {slope:+.2f} OVR per extra star "
          f"(95% CI [{s_lo:+.2f}, {s_hi:+.2f}])")

    # Outfield-only check.
    of = np.array([is_outfield(cols, i) for i in idx])
    if of.sum() >= 5 and len(set(x[of])) > 1:
        rho_of = spearman(x[of], y[of])
        print(f"Outfield players only (n={of.sum()}): Spearman rho = {rho_of:+.3f}")
    print(f"Goalkeepers in sample: {int((~of).sum())}")

    yes = rho > 0 and p_one < 0.05 and s_lo > 0
    print("\nAnswer: " + (
        "YES - players with more skill moves have clearly higher overall ratings."
        if yes else
        "NO - the sample does not show that more skill moves means a higher rating."))
    print(f"Labels used: {spent()} / {BUDGET}")
    print(json.dumps({"verdict": "yes" if yes else "no"}))


if __name__ == "__main__":
    main()
