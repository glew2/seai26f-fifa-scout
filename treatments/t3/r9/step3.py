"""Step 3: do players with more skill moves really have higher ratings?

Approach:
  * "Skill moves" is a free column (1-5 stars), but OVR+ costs a label.
    We spend the 50-label budget on a stratified sample: roughly the same
    number of players at each skill-move level, chosen at random within
    each level. Random choice keeps each level's sample unbiased, and equal
    allocation gives every level enough players to estimate its mean.
  * We report the mean OVR at each level, then test for a monotone trend:
      - Spearman rank correlation, with a permutation p-value
      - a bootstrap 95% confidence interval for the correlation
      - the gap in mean OVR between high (4-5) and low (1-2) skill levels,
        with a bootstrap CI
  * A side check fits OVR on skill moves plus the six face stats. This shows
    whether the link survives once general ability is held fixed. It is
    reported only and does not drive the verdict, because the scout asks
    whether skilful players have higher ratings, not why.
  * Verdict "yes" requires all of: a positive correlation, permutation
    p < 0.05, and a bootstrap CI that lies entirely above zero.
"""
import csv
import json

import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler

from oracle import label, spent, BudgetSpent

DATA = "../../../data/scout1000.csv"
BUDGET = 50
SEED = 3
N_PERM = 5000
N_BOOT = 3000


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    header = [h.strip() for h in rows[0]]
    data = []
    for r in rows[1:]:
        if not r or all(not v.strip() for v in r):
            continue
        vals = []
        for v in r:
            try:
                vals.append(float(v.strip()))
            except ValueError:
                vals.append(float("nan"))
        data.append(vals)
    return header, np.array(data, dtype=float)


def rankdata(a):
    """Ranks starting at 1; tied values share their average rank."""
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
    rx -= rx.mean()
    ry -= ry.mean()
    den = np.sqrt((rx ** 2).sum() * (ry ** 2).sum())
    return float((rx * ry).sum() / den) if den > 0 else 0.0


header, D = load(DATA)
sm_col = header.index("Skill moves")
sm_all = D[:, sm_col]
valid = np.where(~np.isnan(sm_all))[0]
sm_all_r = np.round(sm_all).astype(float)

levels = sorted(set(sm_all_r[valid].astype(int)))
counts = {L: int(np.sum(sm_all_r[valid] == L)) for L in levels}
print("Skill-move levels in the pool (free column):")
for L in levels:
    print(f"  {L} star(s): {counts[L]} players")

# ---- stratified allocation: equal per level, capped by availability ----
alloc = {L: 0 for L in levels}
remaining = BUDGET
while remaining > 0:
    open_levels = [L for L in levels if alloc[L] < counts[L]]
    if not open_levels:
        break
    share = max(1, remaining // len(open_levels))
    for L in open_levels:
        if remaining == 0:
            break
        add = min(share, counts[L] - alloc[L], remaining)
        alloc[L] += add
        remaining -= add
print("Labels allocated per level:", {int(k): v for k, v in alloc.items()})

rng = np.random.RandomState(SEED)
labels = {}


def buy(i):
    i = int(i)
    if i in labels:
        return True
    if len(labels) >= BUDGET:
        return False
    try:
        y = label(i)
    except BudgetSpent:
        return False
    labels[i] = float(y["OVR+"])
    return True


for L in levels:
    members = valid[sm_all_r[valid] == L]
    for j in rng.permutation(members)[:alloc[L]]:
        if not buy(j):
            break

idx = np.array(sorted(labels))
ovr = np.array([labels[i] for i in idx])
sm = sm_all_r[idx]
print(f"\nLabelled {spent()} players (budget {BUDGET}).")

# ---- mean OVR at each level ----
print("\nMean OVR by skill-move level (labelled sample):")
print(f"{'stars':>5} {'n':>3} {'mean':>6} {'sd':>5} {'min':>4} {'max':>4}")
level_means = {}
for L in levels:
    m = ovr[sm == L]
    if len(m) == 0:
        continue
    level_means[L] = float(m.mean())
    sd = m.std(ddof=1) if len(m) > 1 else 0.0
    print(f"{L:>5} {len(m):>3} {m.mean():>6.1f} {sd:>5.1f} {m.min():>4.0f} {m.max():>4.0f}")

# ---- trend test: Spearman correlation with a permutation p-value ----
rho = spearman(sm, ovr)
perm = np.array([spearman(sm, rng.permutation(ovr)) for _ in range(N_PERM)])
p_one = float((np.sum(perm >= rho) + 1) / (N_PERM + 1))
p_two = float((np.sum(np.abs(perm) >= abs(rho)) + 1) / (N_PERM + 1))

# Bootstrap: resample within each level to respect the stratified design.
strata = [np.where(sm == L)[0] for L in levels if np.any(sm == L)]
boot_rho, boot_gap = [], []
hi_mask = sm >= 4
lo_mask = sm <= 2
for _ in range(N_BOOT):
    b = np.concatenate([rng.choice(s, len(s), replace=True) for s in strata])
    boot_rho.append(spearman(sm[b], ovr[b]))
    hb, lb = b[hi_mask[b]], b[lo_mask[b]]
    if len(hb) and len(lb):
        boot_gap.append(ovr[hb].mean() - ovr[lb].mean())
ci_lo, ci_hi = np.percentile(boot_rho, [2.5, 97.5])

print(f"\nSpearman rho (skill moves vs OVR): {rho:+.3f}")
print(f"  permutation p (one-sided, rho>0): {p_one:.4f}; two-sided: {p_two:.4f}")
print(f"  bootstrap 95% CI for rho: [{ci_lo:+.3f}, {ci_hi:+.3f}]")

if hi_mask.any() and lo_mask.any():
    gap = ovr[hi_mask].mean() - ovr[lo_mask].mean()
    g_lo, g_hi = (np.percentile(boot_gap, [2.5, 97.5]) if boot_gap else (np.nan, np.nan))
    print(f"Mean OVR, 4-5 stars minus 1-2 stars: {gap:+.1f} points "
          f"(95% CI [{g_lo:+.1f}, {g_hi:+.1f}])")

# ---- side check: does skill moves still matter once the face stats are fixed? ----
face = [h for h in ["PAC", "SHO", "PAS", "DRI", "DEF", "PHY"] if h in header]
if face:
    F = D[np.ix_(idx, [header.index(h) for h in face])]
    F = np.where(np.isnan(F), np.nanmean(F, axis=0), F)
    Xc = StandardScaler().fit_transform(np.column_stack([sm, F]))
    coef = LinearRegression().fit(Xc, ovr).coef_[0]
    print(f"\nSide check: OVR on skill moves + face stats, standardized "
          f"skill-moves coefficient = {coef:+.2f} OVR per SD")
    print("  (descriptive only; it shows how much of the link is general ability)")

yes = rho > 0 and p_one < 0.05 and ci_lo > 0
print("\nAnswer: " + (
    "YES - players with more skill moves have higher ratings, and the trend is "
    "statistically reliable." if yes else
    "NO - the data do not show a reliable link between more skill moves and "
    "higher ratings."))
print(json.dumps({"verdict": "yes" if yes else "no"}))
