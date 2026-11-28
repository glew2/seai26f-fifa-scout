"""step3.py - Do players with more skill moves really have higher ratings?

Strategy (label budget: 50 players):
  1. Read the free "Skill moves" column for all 1,000 players (free).
  2. Stratified sample: share the 50 labels as evenly as possible across the
     skill-move levels (1..5), and pick players at random within each level.
     Random picks within a level keep each level's sample unbiased.
  3. Buy OVR+ for the sampled players.
  4. Measure the link between skill moves and OVR:
       - mean OVR per level, weighted back to the pool's level sizes,
       - Spearman rank correlation, with a permutation p-value,
       - a weighted slope (OVR points per extra skill move), with a bootstrap
         95% confidence interval.
     Also repeat this for outfield players only, because goalkeepers almost
     always have 1 skill move.
  5. Verdict "yes" if the link is positive and clear: positive rank
     correlation with permutation p < 0.05 and a bootstrap slope interval
     above zero. Otherwise "no".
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
FACE = ["PAC", "SHO", "PAS", "DRI", "DEF", "PHY"]
GK = ["GK Diving", "GK Handling", "GK Kicking", "GK Positioning", "GK Reflexes"]


def load(path):
    with open(path, newline="") as f:
        rows = [r for r in csv.reader(f) if r]
    header = [h.strip() for h in rows[0]]
    data = rows[1:]

    def num(v):
        v = v.strip()
        try:
            return float(v) if v not in ("", "?") else np.nan
        except ValueError:
            return np.nan

    cols = {h: np.array([num(r[j]) if j < len(r) else np.nan for r in data])
            for j, h in enumerate(header)}
    return cols, len(data)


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


def wslope(x, y, w):
    w = w / w.sum()
    mx, my = np.sum(w * x), np.sum(w * y)
    vx = np.sum(w * (x - mx) ** 2)
    if vx <= 0:
        return 0.0
    return float(np.sum(w * (x - mx) * (y - my)) / vx)


def analyse(name, sm, ovr, w, rng):
    print(f"\n=== {name} (n={len(sm)}) ===")
    if len(sm) < 4 or len(np.unique(sm)) < 2:
        print("  Not enough variety to test.")
        return None
    print(f"  {'skill moves':>11} {'n':>3} {'mean OVR':>9} {'sd':>6}")
    for lv in np.unique(sm):
        m = sm == lv
        sd = ovr[m].std(ddof=1) if m.sum() > 1 else 0.0
        print(f"  {int(lv):>11} {int(m.sum()):>3} {ovr[m].mean():>9.1f} {sd:>6.1f}")

    rho = spearman(sm, ovr)
    perm = np.array([spearman(sm, rng.permutation(ovr)) for _ in range(N_PERM)])
    p = float((np.sum(perm >= rho) + 1) / (N_PERM + 1))  # one-sided: positive link

    slope = wslope(sm, ovr, w)
    boots = []
    n = len(sm)
    for _ in range(N_BOOT):
        b = rng.integers(0, n, n)
        if len(np.unique(sm[b])) < 2:
            continue
        boots.append(wslope(sm[b], ovr[b], w[b]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    print(f"  Spearman rho = {rho:+.3f}, permutation p (one-sided) = {p:.4f}")
    print(f"  Weighted slope = {slope:+.2f} OVR per extra skill move, "
          f"95% CI [{lo:+.2f}, {hi:+.2f}]")
    return {"rho": rho, "p": p, "slope": slope, "lo": float(lo), "hi": float(hi)}


def main():
    rng = np.random.default_rng(SEED)
    cols, n = load(PATH)
    sm_all = cols["Skill moves"]
    sm_all = np.where(np.isnan(sm_all), np.nanmedian(sm_all), sm_all)
    gk_cols = [c for c in GK if c in cols]
    face_cols = [c for c in FACE if c in cols]
    gk_mean = np.nanmean(np.column_stack([cols[c] for c in gk_cols]), axis=1)
    face_top = np.nanmax(np.column_stack([cols[c] for c in face_cols]), axis=1)
    is_gk = gk_mean > face_top  # keepers: goalkeeping stats beat outfield stats

    levels, counts = np.unique(sm_all, return_counts=True)
    print(f"Loaded {n} players. Skill-move levels in pool:")
    for lv, c in zip(levels, counts):
        print(f"  {int(lv)} stars: {c} players")
    print(f"Players that look like goalkeepers: {int(is_gk.sum())}")

    # ---- 1. even allocation of labels across levels ---------------------
    alloc = {lv: 0 for lv in levels}
    avail = {lv: int(c) for lv, c in zip(levels, counts)}
    left = BUDGET
    while left > 0:
        open_lv = [lv for lv in levels if alloc[lv] < avail[lv]]
        if not open_lv:
            break
        for lv in open_lv:
            if left == 0:
                break
            if alloc[lv] < avail[lv]:
                alloc[lv] += 1
                left -= 1
    chosen = []
    for lv in levels:
        idx = np.where(sm_all == lv)[0]
        chosen.extend(int(i) for i in rng.choice(idx, alloc[lv], replace=False))
    print("Labels per level: " + ", ".join(f"{int(lv)}:{alloc[lv]}" for lv in levels))

    # ---- 2. buy labels ---------------------------------------------------
    labels = {}
    for i in chosen:
        if i in labels:
            continue
        try:
            labels[i] = float(label(i)["OVR+"])
        except BudgetSpent:
            break
    L = np.array(sorted(labels))
    ovr = np.array([labels[i] for i in L])
    sm = sm_all[L]
    # weights: each sampled player stands for (pool size of level / sampled in level)
    pool_n = {lv: c for lv, c in zip(levels, counts)}
    samp_n = {lv: int(np.sum(sm == lv)) for lv in levels}
    w = np.array([pool_n[s] / samp_n[s] for s in sm], dtype=float)
    print(f"Labelled {len(L)} players (spent={spent()}).")

    # ---- 3. analysis -----------------------------------------------------
    res_all = analyse("All labelled players", sm, ovr, w, rng)
    out = ~is_gk[L]
    res_out = analyse("Outfield players only", sm[out], ovr[out], w[out], rng)

    # ---- 4. verdict ------------------------------------------------------
    yes = bool(res_all and res_all["rho"] > 0 and res_all["p"] < 0.05
               and res_all["lo"] > 0)
    print("\nAnswer:")
    if yes:
        print(f"  Yes. In this pool, more skill moves goes with a higher overall "
              f"rating: about {res_all['slope']:+.1f} OVR per extra star "
              f"(95% CI {res_all['lo']:+.1f} to {res_all['hi']:+.1f}).")
    else:
        print("  No clear evidence. With the labels we bought, players with more "
              "skill moves do not show reliably higher overall ratings.")
    if res_out:
        print(f"  Outfield only: slope {res_out['slope']:+.1f} per star, "
              f"rho {res_out['rho']:+.2f}, p {res_out['p']:.3f}.")
    print("  Note: this is an association, not proof that tricks cause high ratings;"
          " better players also tend to get more skill-move stars.")
    print(f"Labels used: {spent()} / {BUDGET}")
    print(json.dumps({"verdict": "yes" if yes else "no"}))


if __name__ == "__main__":
    main()
