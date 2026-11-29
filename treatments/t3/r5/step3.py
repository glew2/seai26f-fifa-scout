"""step3.py - Do players with more skill moves really have higher ratings?

OVR+ is hidden and must be bought from the label oracle (max 50 rows per run).
Plan:
  1. Read the free columns. "Skill moves" is free, so we know every player's level.
  2. Spend the 50 labels as a stratified random sample: split the budget across
     skill-move levels as evenly as possible, and pick players at random inside
     each level. This gives every level enough players to compare fairly.
  3. Compare OVR+ across levels: the mean per level, the Spearman rank
     correlation with a permutation test, and a bootstrap confidence interval.
     Level means are weighted by how common each level is among all 1,000
     players, so the oversampled rare levels do not distort the overall picture.
  4. As a check, repeat the test without goalkeepers. Goalkeepers almost always
     have 1 skill move but can still be rated highly.
  5. Verdict "yes" only if the correlation is positive and significant
     (permutation p < 0.05).
"""
import csv
import json
import os

import numpy as np

from oracle import label, spent, BudgetSpent

PATH = os.path.join("..", "..", "..", "data", "scout1000.csv")
BUDGET = 50
SEED = 0
FACE = ["PAC", "SHO", "PAS", "DRI", "DEF", "PHY"]
GK = ["GK Diving", "GK Handling", "GK Kicking", "GK Positioning", "GK Reflexes"]


def to_float(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan


def load(path):
    with open(path, newline="") as f:
        rows = [r for r in csv.reader(f) if r]
    header = [h.strip() for h in rows[0]]
    names = [h for h in header if not (h.endswith("+") or h.endswith("-"))]
    pos = {h: i for i, h in enumerate(header)}
    X = np.array([[to_float(r[pos[c]]) for c in names] for r in rows[1:]], dtype=float)
    return names, X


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
        ranks[order[i:j + 1]] = (i + j) / 2.0
        i = j + 1
    return ranks


def spearman(x, y):
    rx, ry = rankdata(x), rankdata(y)
    if rx.std() == 0 or ry.std() == 0:
        return 0.0
    return float(np.corrcoef(rx, ry)[0, 1])


def perm_test(x, y, rng, n=5000):
    obs = spearman(x, y)
    rx, ry = rankdata(x), rankdata(y)
    rx = (rx - rx.mean()) / (rx.std() or 1)
    ry = (ry - ry.mean()) / (ry.std() or 1)
    cnt = 0
    for _ in range(n):
        r = float(np.mean(rx * rng.permutation(ry)))
        if r >= obs - 1e-12:
            cnt += 1
    return obs, (cnt + 1) / (n + 1)  # one-sided: "more skill moves -> higher"


def boot_ci(x, y, rng, n=2000):
    vals = []
    m = len(x)
    for _ in range(n):
        b = rng.randint(0, m, m)
        vals.append(spearman(x[b], y[b]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def main():
    rng = np.random.RandomState(SEED)
    names, X = load(PATH)
    n = len(X)
    sm_col = names.index("Skill moves")
    sm = X[:, sm_col]
    levels = sorted(int(v) for v in np.unique(sm[~np.isnan(sm)]))
    print(f"Loaded {n} players. Skill-move levels: {levels}")
    counts = {L: int(np.sum(sm == L)) for L in levels}
    for L in levels:
        print(f"  {L} skill moves: {counts[L]:>4} players")

    # Free context: skill moves vs mean face stat across all players (no labels).
    fc = [names.index(c) for c in FACE if c in names]
    face_mean = X[:, fc].mean(1)
    print(f"\nFree check (all {n} players): Spearman(skill moves, mean face stat) = "
          f"{spearman(sm, face_mean):+.3f}")

    # --- Stratified allocation of the 50 labels ---
    alloc = {L: 0 for L in levels}
    left = BUDGET
    while left > 0:
        open_lv = [L for L in levels if alloc[L] < counts[L]]
        if not open_lv:
            break
        for L in open_lv:
            if left == 0:
                break
            if alloc[L] < counts[L]:
                alloc[L] += 1
                left -= 1

    labels = {}

    def buy(i):
        i = int(i)
        if i in labels:
            return True
        if spent() >= BUDGET:
            return False
        try:
            r = label(i)
        except BudgetSpent:
            return False
        v = to_float(r.get("OVR+"))
        if np.isnan(v):
            return False
        labels[i] = v
        return True

    for L in levels:
        pool = np.where(sm == L)[0]
        rng.shuffle(pool)
        got = 0
        for i in pool:
            if got >= alloc[L] or spent() >= BUDGET:
                break
            if buy(i):
                got += 1
    print(f"\nLabels used: {spent()} / {BUDGET}")

    idx = np.array(sorted(labels))
    y = np.array([labels[i] for i in idx])
    s = sm[idx]

    gc = [names.index(c) for c in GK if c in names]
    is_gk = np.zeros(n, dtype=bool)
    if gc and fc:
        is_gk = X[:, gc].mean(1) > X[:, fc].mean(1)
    gk_l = is_gk[idx]

    print("\nOVR+ by skill-move level (labelled sample):")
    print(f"{'level':>5} {'n':>4} {'mean':>7} {'median':>7} {'min':>6} {'max':>6}")
    level_means = {}
    for L in levels:
        m = s == L
        if m.sum() == 0:
            continue
        level_means[L] = float(y[m].mean())
        print(f"{L:>5} {int(m.sum()):>4} {y[m].mean():>7.2f} {np.median(y[m]):>7.2f} "
              f"{y[m].min():>6.1f} {y[m].max():>6.1f}")

    # Population-weighted overall mean (undo the stratified oversampling).
    tot = sum(counts[L] for L in level_means)
    wmean = sum(level_means[L] * counts[L] for L in level_means) / max(tot, 1)
    print(f"Population-weighted mean OVR+: {wmean:.2f}")

    lv = sorted(level_means)
    if len(lv) >= 2:
        slope = np.polyfit(np.array(lv, float), np.array([level_means[L] for L in lv]), 1)[0]
        print(f"Change in mean OVR+ per extra skill move (level means): {slope:+.2f}")

    rho, p = perm_test(s, y, rng)
    lo, hi = boot_ci(s, y, rng)
    print(f"\nAll labelled players: Spearman rho = {rho:+.3f}, "
          f"95% CI [{lo:+.3f}, {hi:+.3f}], one-sided permutation p = {p:.4f}")

    nogk = ~gk_l
    if nogk.sum() >= 5 and np.unique(s[nogk]).size > 1:
        rho2, p2 = perm_test(s[nogk], y[nogk], rng)
        print(f"Outfield players only (n={int(nogk.sum())}): Spearman rho = {rho2:+.3f}, "
              f"one-sided permutation p = {p2:.4f}")
    if gk_l.sum() > 0:
        print(f"Goalkeepers in sample: {int(gk_l.sum())}, mean OVR+ {y[gk_l].mean():.2f}")

    yes = rho > 0 and p < 0.05
    print("\nAnswer: " + ("Yes - players with more skill moves tend to have higher ratings."
                          if yes else
                          "No - the sample does not show clearly higher ratings for more skill moves."))
    print(json.dumps({"verdict": "yes" if yes else "no"}))


if __name__ == "__main__":
    main()
