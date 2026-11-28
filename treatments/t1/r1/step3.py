"""Step 3: do players with more skill moves really have higher ratings?

Approach (standard library only):
  1. Read the free columns for all 1,000 players. "Skill moves" (1-5 stars)
     is free, but OVR+ must be bought, so we can label at most 50 players.
  2. Stratify by skill-move level. The 50 labels are split across levels in
     proportion to sqrt(level size), with a minimum per level, so rare
     levels such as 5-star players are still covered. Within each level we
     pick players spread evenly over a free quality proxy, so each level's
     sample looks like that level.
  3. Estimate the mean OVR per level. We also estimate the population
     slope of OVR on skill moves, weighting each labelled player by
     (level size / labels in level) so the result describes all 1,000
     players. A Spearman rank correlation is reported too.
  4. Run a permutation test: shuffle OVR across the labelled players 5,000
     times and see how often a slope at least this large appears by chance.
  5. As a free supporting check, correlate skill moves with the proxy
     over all 1,000 players. We also check outfield players only, because
     goalkeepers always have 1 star.
  Verdict "yes" if the weighted slope is positive and the one-sided
  permutation p-value is below 0.05.
"""
import csv
import json
import math
import os
import random

from oracle import label, spent, BudgetSpent

DATA = os.path.join("..", "..", "..", "data", "scout1000.csv")
BUDGET = 50
MIN_PER_LEVEL = 4
N_PERM = 5000
random.seed(3)


def load(path):
    with open(path, newline="") as f:
        rows = [r for r in csv.reader(f) if r]
    header = [h.strip() for h in rows[0]]
    data = []
    for r in rows[1:]:
        rec = {}
        for h, v in zip(header, r):
            try:
                rec[h] = float(v)
            except ValueError:
                rec[h] = None
        data.append(rec)
    return header, data


header, players = load(DATA)
N = len(players)
GK = ["GK Diving", "GK Handling", "GK Kicking", "GK Positioning", "GK Reflexes"]
MAIN = ["PAC", "SHO", "PAS", "DRI", "DEF", "PHY"]


def val(p, c, default=50.0):
    v = p.get(c)
    return default if v is None else v


def proxy(p):
    main = sorted((val(p, c) for c in MAIN), reverse=True)
    outfield = sum(main[:4]) / 4.0
    gk = sum(val(p, c) for c in GK) / len(GK)
    return max(outfield, gk)


def is_gk(p):
    main = sorted((val(p, c) for c in MAIN), reverse=True)
    gk = sum(val(p, c) for c in GK) / len(GK)
    integer_gk = all(abs(val(p, c) - round(val(p, c))) < 1e-9 for c in GK)
    return integer_gk and gk > sum(main[:4]) / 4.0


sm = [int(round(val(p, "Skill moves", 1.0))) for p in players]
prox = [proxy(p) for p in players]
gkflag = [is_gk(p) for p in players]


def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def pearson(x, y, w=None):
    if w is None:
        w = [1.0] * len(x)
    sw = sum(w)
    mx = sum(a * b for a, b in zip(w, x)) / sw
    my = sum(a * b for a, b in zip(w, y)) / sw
    sxy = sum(wi * (a - mx) * (b - my) for wi, a, b in zip(w, x, y))
    sxx = sum(wi * (a - mx) ** 2 for wi, a in zip(w, x))
    syy = sum(wi * (b - my) ** 2 for wi, b in zip(w, y))
    if sxx <= 0 or syy <= 0:
        return 0.0
    return sxy / math.sqrt(sxx * syy)


def wslope(x, y, w):
    sw = sum(w)
    mx = sum(a * b for a, b in zip(w, x)) / sw
    my = sum(a * b for a, b in zip(w, y)) / sw
    sxx = sum(wi * (a - mx) ** 2 for wi, a in zip(w, x))
    sxy = sum(wi * (a - mx) * (b - my) for wi, a, b in zip(w, x, y))
    return sxy / sxx if sxx > 0 else 0.0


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


def spearman(x, y):
    return pearson(ranks(x), ranks(y))


# ---- free evidence over all 1,000 players ----
levels = sorted(set(sm))
pop = {lv: [i for i in range(N) if sm[i] == lv] for lv in levels}
print("Skill-move levels in the data (free columns):")
print(f"{'stars':>5} {'count':>6} {'GKs':>4} {'mean proxy':>11}")
for lv in levels:
    ids = pop[lv]
    print(f"{lv:>5} {len(ids):>6} {sum(gkflag[i] for i in ids):>4} "
          f"{mean([prox[i] for i in ids]):>11.1f}")
of_all = [i for i in range(N) if not gkflag[i]]
print(f"Free check, Spearman(skill moves, proxy): all={spearman(sm, prox):.3f}, "
      f"outfield={spearman([sm[i] for i in of_all], [prox[i] for i in of_all]):.3f}")

# ---- allocate the label budget across levels ----
alloc = {lv: min(len(pop[lv]), MIN_PER_LEVEL) for lv in levels}
left = BUDGET - sum(alloc.values())
weights = {lv: math.sqrt(len(pop[lv])) for lv in levels}
while left > 0:
    open_lv = [lv for lv in levels if alloc[lv] < len(pop[lv])]
    if not open_lv:
        break
    lv = max(open_lv, key=lambda l: weights[l] / (alloc[l] + 1))
    alloc[lv] += 1
    left -= 1


def spread(idx, k):
    idx = sorted(idx, key=lambda i: prox[i])
    if k >= len(idx):
        return idx
    if k <= 1:
        return [idx[len(idx) // 2]] if k == 1 else []
    # evenly spaced quantiles (mid-points of k bins)
    return [idx[int((j + 0.5) * len(idx) / k)] for j in range(k)]


labels = {}
for lv in levels:
    for i in spread(pop[lv], alloc[lv]):
        if i in labels:
            continue
        if spent() >= BUDGET:
            break
        try:
            labels[i] = label(i)["OVR+"]
        except BudgetSpent:
            break
print(f"\nLabelled {spent()} players")

idx = list(labels)
x = [float(sm[i]) for i in idx]
y = [labels[i] for i in idx]
n_lab = {lv: sum(1 for i in idx if sm[i] == lv) for lv in levels}
w = [len(pop[sm[i]]) / n_lab[sm[i]] for i in idx]

print("\nOVR by skill-move level (labelled sample):")
print(f"{'stars':>5} {'labelled':>9} {'mean OVR':>9} {'min':>5} {'max':>5}")
for lv in levels:
    ys = [labels[i] for i in idx if sm[i] == lv]
    if ys:
        print(f"{lv:>5} {len(ys):>9} {mean(ys):>9.1f} {min(ys):>5.0f} {max(ys):>5.0f}")

slope = wslope(x, y, w)
rho = spearman(x, y)
r_w = pearson(x, y, w)

# one-sided permutation test on the weighted slope
ge = 0
yy = y[:]
for _ in range(N_PERM):
    random.shuffle(yy)
    if wslope(x, yy, w) >= slope - 1e-12:
        ge += 1
p_val = (ge + 1) / (N_PERM + 1)

print(f"\nWeighted slope: {slope:+.2f} OVR per extra skill-move star")
print(f"Weighted Pearson r = {r_w:.3f}, Spearman rho (sample) = {rho:.3f}")
print(f"Permutation p-value (one-sided, {N_PERM} shuffles) = {p_val:.4f}")

# outfield-only check (goalkeepers always have 1 star)
of_idx = [k for k, i in enumerate(idx) if not gkflag[i]]
if len(of_idx) >= 5 and len(set(x[k] for k in of_idx)) > 1:
    s_of = wslope([x[k] for k in of_idx], [y[k] for k in of_idx],
                  [w[k] for k in of_idx])
    print(f"Outfield-only weighted slope: {s_of:+.2f} OVR per star "
          f"({len(of_idx)} labelled outfielders)")

yes = slope > 0 and p_val < 0.05
if yes:
    print("\nAnswer: yes - players with more skill moves tend to have higher "
          "overall ratings (a clear association, not proof of cause).")
else:
    print("\nAnswer: no - the labelled data show no reliable link between "
          "more skill moves and higher overall ratings.")

print(json.dumps({"verdict": "yes" if yes else "no"}))
