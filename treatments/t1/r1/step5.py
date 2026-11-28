"""Step 5: why are the low-rated players low-rated?

Approach (standard library only):
  1. Read the free columns for all 1,000 players. Build FIFA-style position
     ratings and take the best one as a cheap OVR proxy. Goalkeepers are
     detected with the same rule as in steps 2 and 4.
  2. Spend the 50-label budget on players spread evenly over the proxy
     range. Goalkeepers and outfielders are sampled separately. The low end
     is covered as well as the high end, because we need contrast.
  3. Do the analysis on labelled outfielders. Goalkeepers are rated on GK
     stats, and outfielders carry filler GK numbers, so mixing them would
     make the GK columns look important when they are not. Labelled
     goalkeepers get a short separate note.
  4. "Low-rated" means the bottom third of labelled outfielders by true OVR.
     For every free stat:
       gap  = (mean of the others - mean of the low-rated) / population sd
              (how far short the low-rated players fall on this stat)
       r    = Spearman correlation of the stat with OVR
              (whether the stat actually goes with rating)
       blame = gap * r, counted only when both are positive.
     A stat gets blamed when low-rated players are clearly worse at it AND
     it tracks rating. The 3 highest blame scores are the answer.
  5. A bootstrap over the labelled players shows how often each stat lands
     in the top 3, as a stability check.
"""
import csv
import json
import math
import os
import random

from oracle import label, spent, BudgetSpent

DATA = os.path.join("..", "..", "..", "data", "scout1000.csv")
BUDGET = 50
LOW_FRAC = 1.0 / 3.0
N_BOOT = 400
GOALS = ("OVR+", "Age-")
random.seed(5)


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
free_cols = [h for h in header if h not in GOALS]

# Fill missing free values with the column mean.
col_mean = {}
for c in free_cols:
    vals = [p[c] for p in players if p.get(c) is not None]
    col_mean[c] = sum(vals) / len(vals) if vals else 50.0
for p in players:
    for c in free_cols:
        if p.get(c) is None:
            p[c] = col_mean[c]

POS = {
    "ST": {"Finishing": 18, "Positioning": 13, "Heading Accuracy": 10,
           "Shot Power": 10, "Reactions": 8, "Dribbling": 7,
           "Ball Control": 10, "Volleys": 2, "Long Shots": 3,
           "Acceleration": 4, "Sprint Speed": 5, "Strength": 5},
    "W": {"Crossing": 9, "Dribbling": 16, "Ball Control": 14,
          "Acceleration": 7, "Sprint Speed": 6, "Agility": 3,
          "Reactions": 7, "Short Passing": 9, "Vision": 6,
          "Finishing": 10, "Positioning": 9, "Long Shots": 4},
    "CAM": {"Short Passing": 16, "Vision": 14, "Ball Control": 15,
            "Dribbling": 13, "Agility": 3, "Reactions": 7,
            "Positioning": 9, "Shot Power": 5, "Long Shots": 5,
            "Finishing": 7, "Acceleration": 4},
    "CM": {"Short Passing": 17, "Long Passing": 13, "Vision": 13,
           "Ball Control": 14, "Dribbling": 7, "Reactions": 8,
           "Interceptions": 5, "Positioning": 6, "Standing Tackle": 5,
           "Stamina": 6, "Long Shots": 4},
    "CDM": {"Short Passing": 14, "Long Passing": 10, "Interceptions": 14,
            "Def Awareness": 14, "Standing Tackle": 12, "Sliding Tackle": 5,
            "Reactions": 7, "Ball Control": 10, "Stamina": 6,
            "Strength": 4, "Aggression": 5},
    "FB": {"Sliding Tackle": 14, "Standing Tackle": 11, "Interceptions": 12,
           "Def Awareness": 8, "Crossing": 9, "Stamina": 8, "Reactions": 8,
           "Ball Control": 7, "Short Passing": 7, "Sprint Speed": 7,
           "Heading Accuracy": 4},
    "CB": {"Def Awareness": 17, "Standing Tackle": 17, "Sliding Tackle": 13,
           "Heading Accuracy": 10, "Strength": 10, "Interceptions": 13,
           "Aggression": 7, "Reactions": 5, "Jumping": 3, "Short Passing": 5},
}
GKW = {"GK Diving": 21, "GK Handling": 21, "GK Kicking": 5,
       "GK Positioning": 21, "GK Reflexes": 21, "Reactions": 11}
GK = ["GK Diving", "GK Handling", "GK Kicking", "GK Positioning", "GK Reflexes"]


def wavg(p, w):
    return sum(p[k] * v for k, v in w.items()) / sum(w.values())


def describe(p):
    out_best = max(wavg(p, w) for w in POS.values())
    gk_rating = wavg(p, GKW)
    integer_gk = all(abs(p[c] - round(p[c])) < 1e-9 for c in GK)
    is_gk = integer_gk and gk_rating > out_best
    return (gk_rating if is_gk else out_best), is_gk


info = [describe(p) for p in players]
prox = [d[0] for d in info]
gkflag = [d[1] for d in info]

# ---- 1. choose whom to label: spread over proxy, GK/outfield separate ----
gk_idx = sorted([i for i in range(N) if gkflag[i]], key=lambda i: prox[i])
of_idx = sorted([i for i in range(N) if not gkflag[i]], key=lambda i: prox[i])


def spread(idx, k):
    if k <= 0 or not idx:
        return []
    if k >= len(idx):
        return list(idx)
    if k == 1:
        return [idx[len(idx) // 2]]
    return [idx[round(j * (len(idx) - 1) / (k - 1))] for j in range(k)]


n_gk = min(len(gk_idx), max(3 if gk_idx else 0, round(BUDGET * len(gk_idx) / N)))
chosen = []
for i in spread(of_idx, BUDGET - n_gk) + spread(gk_idx, n_gk):
    if i not in chosen:
        chosen.append(i)
for i in of_idx:  # top up if anything was left over
    if len(chosen) >= BUDGET:
        break
    if i not in chosen:
        chosen.append(i)

labels = {}
for i in chosen[:BUDGET]:
    if i in labels:
        continue
    if spent() >= BUDGET:
        break
    try:
        labels[i] = label(i)["OVR+"]
    except BudgetSpent:
        break
print(f"Labelled {spent()} players "
      f"({sum(1 for i in labels if gkflag[i])} goalkeepers)")


# ---- helpers ----
def mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def pearson(x, y):
    mx, my = mean(x), mean(y)
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    sxx = sum((a - mx) ** 2 for a in x)
    syy = sum((b - my) ** 2 for b in y)
    if sxx <= 0 or syy <= 0:
        return 0.0
    return sxy / math.sqrt(sxx * syy)


def ranks(xs):
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2.0 + 1
        i = j + 1
    return r


def spearman(x, y):
    return pearson(ranks(x), ranks(y))


# Candidate stats for outfielders: every free column except the GK block.
stats = [c for c in free_cols if c not in GK]
of_all = [i for i in range(N) if not gkflag[i]]
pop_sd = {}
for c in stats:
    v = [players[i][c] for i in of_all]
    m = mean(v)
    pop_sd[c] = math.sqrt(sum((a - m) ** 2 for a in v) / len(v)) or 1.0


def blame_table(ids):
    ys = [labels[i] for i in ids]
    cut = sorted(ys)[max(0, int(math.ceil(LOW_FRAC * len(ys))) - 1)]
    low = [i for i in ids if labels[i] <= cut]
    rest = [i for i in ids if labels[i] > cut]
    out = {}
    for c in stats:
        xs = [players[i][c] for i in ids]
        r = spearman(xs, ys)
        if not low or not rest:
            gap = 0.0
        else:
            gap = (mean([players[i][c] for i in rest]) -
                   mean([players[i][c] for i in low])) / pop_sd[c]
        b = gap * r if (gap > 0 and r > 0) else 0.0
        out[c] = (b, gap, r,
                  mean([players[i][c] for i in low]),
                  mean([players[i][c] for i in rest]))
    return out, cut, len(low), len(rest)


# ---- 2. main analysis on labelled outfielders ----
of_lab = [i for i in labels if not gkflag[i]]
table, cut, n_low, n_rest = blame_table(of_lab)
ranked = sorted(stats, key=lambda c: -table[c][0])
top3 = ranked[:3]

print(f"\nOutfielders labelled: {len(of_lab)}; low-rated = OVR <= {cut:.0f} "
      f"({n_low} players) vs {n_rest} others")
print(f"\n{'stat':<20} {'low mean':>9} {'others':>7} {'gap(sd)':>8} "
      f"{'rho':>6} {'blame':>6}")
for c in ranked[:12]:
    b, gap, r, ml, mr = table[c]
    print(f"{c:<20} {ml:>9.1f} {mr:>7.1f} {gap:>8.2f} {r:>6.2f} {b:>6.2f}")

# ---- 3. bootstrap stability ----
hits = {c: 0 for c in stats}
for _ in range(N_BOOT):
    samp = [random.choice(of_lab) for _ in of_lab]
    # keep distinct ids per draw count by duplicating via a list of keys
    t, _, _, _ = blame_table(samp)
    for c in sorted(stats, key=lambda c: -t[c][0])[:3]:
        hits[c] += 1
print(f"\nBootstrap ({N_BOOT} resamples): share of times in the top 3")
for c in sorted(stats, key=lambda c: -hits[c])[:6]:
    print(f"  {c:<20} {100.0 * hits[c] / N_BOOT:5.1f}%")

# ---- 4. goalkeeper note ----
gk_lab = sorted([i for i in labels if gkflag[i]], key=lambda i: labels[i])
if len(gk_lab) >= 2:
    lo_g, hi_g = gk_lab[0], gk_lab[-1]
    print("\nGoalkeepers (separate): lowest vs highest labelled keeper")
    for c in GK:
        print(f"  {c:<15} {players[lo_g][c]:>6.1f} vs {players[hi_g][c]:>6.1f}")

print("\nAnswer: low-rated outfielders fall furthest short on "
      f"{top3[0]}, {top3[1]} and {top3[2]}. These are the stats that most "
      "separate them from better-rated players. This is an association in "
      "the labelled sample, not proof of cause.")
print(json.dumps({"stats": top3}))
