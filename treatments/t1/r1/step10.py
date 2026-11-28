"""Step 10: does our scouting method beat picking players at random?

"Good pick" means the same as in steps 1, 4, 6 and 7: unusually good AND
young, scored as  z(OVR) - z(Age).

Approach (standard library only):
  1. Spend 15 of the 50 labels on a truly random sample of players. This is
     the "random picking" baseline. It also gives an unbiased view of the
     whole population. The z-scales for the score come from this sample
     only, so neither side gets to choose its own yardstick.
  2. Spend the other 35 labels on our method, the step 1/6 idea:
       - 10 labels spread over the FIFA-style position-rating proxy
         (goalkeepers and outfielders sampled separately);
       - 25 labels in batches of 5 on the players a ridge model predicts
         to be most "good and young". The random sample is used as
         training data too.
     The method picks the 10 labelled players with the best true score.
  3. Compare. The random picker's 10 players are simulated 20,000 times
     by drawing from the random sample (with replacement, so each draw
     looks like a fresh random player from the population). The p-value is
     how often a random set of 10 scores at least as well as our picks.
     We also compare mean OVR, mean age, and how many picks land in the
     top 10% of the population (as estimated from the random sample).
  Verdict "yes" if our picks score higher on average and p < 0.05.
"""
import csv
import json
import math
import os
import random

from oracle import label, spent, BudgetSpent

DATA = os.path.join("..", "..", "..", "data", "scout1000.csv")
BUDGET = 50
N_RANDOM = 15
N_SPREAD = 10
BATCH = 5
TOP_K = 10
N_SIM = 20000
GOALS = ("OVR+", "Age-")
rng = random.Random(10)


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

col_mean = {}
for c in free_cols:
    vals = [p.get(c) for p in players if p.get(c) is not None]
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
MAIN = ["PAC", "SHO", "PAS", "DRI", "DEF", "PHY"]
EXTRA = ["Reactions", "Composure", "Skill moves", "Weak foot",
         "Acceleration", "Sprint Speed", "Stamina", "Agility", "Balance",
         "Strength", "Vision", "Def Awareness", "Positioning", "Jumping"]


def wavg(p, w):
    return sum(p[k] * v for k, v in w.items()) / sum(w.values())


def describe(p):
    out_best = max(wavg(p, w) for w in POS.values())
    gk_rating = wavg(p, GKW)
    integer_gk = all(abs(p[c] - round(p[c])) < 1e-9 for c in GK)
    is_gk = 1.0 if (integer_gk and gk_rating > out_best) else 0.0
    best = gk_rating if is_gk else out_best
    main = sorted((p[c] for c in MAIN), reverse=True)
    top4 = sum(main[:4]) / 4.0
    feats = [best, is_gk, best * is_gk, top4] + [p[c] for c in EXTRA]
    return best, is_gk, feats


info = [describe(p) for p in players]
prox = [d[0] for d in info]
gkflag = [d[1] for d in info]
allF = [d[2] for d in info]
nf = len(allF[0])
mu = [sum(r[j] for r in allF) / N for j in range(nf)]
sd = [math.sqrt(sum((r[j] - mu[j]) ** 2 for r in allF) / N) or 1.0
      for j in range(nf)]
XP = [[1.0] + [(f[j] - mu[j]) / sd[j] for j in range(nf)] for f in allF]
CORE = [0, 1, 2, 3, 4, 5, 6, 7, 8]


def solve(A, b):
    n = len(A)
    M = [A[i][:] + [b[i]] for i in range(n)]
    for c in range(n):
        piv = max(range(c, n), key=lambda r: abs(M[r][c]))
        M[c], M[piv] = M[piv], M[c]
        if abs(M[c][c]) < 1e-12:
            continue
        for r in range(n):
            if r != c:
                f = M[r][c] / M[c][c]
                for k in range(c, n + 1):
                    M[r][k] -= f * M[c][k]
    return [M[i][n] / M[i][i] if abs(M[i][i]) > 1e-12 else 0.0
            for i in range(n)]


def ridge(rows, ys, lam, cols):
    d = len(cols)
    A = [[0.0] * d for _ in range(d)]
    b = [0.0] * d
    for x, y in zip(rows, ys):
        xs = [x[c] for c in cols]
        for a in range(d):
            b[a] += xs[a] * y
            for c in range(d):
                A[a][c] += xs[a] * xs[c]
    for a in range(1, d):
        A[a][a] += lam
    return solve(A, b)


def pred(w, x, cols):
    return sum(wi * x[c] for wi, c in zip(w, cols))


def zstats(vals):
    m = sum(vals) / len(vals)
    s = math.sqrt(sum((v - m) ** 2 for v in vals) / len(vals)) or 1.0
    return m, s


def spread(idx, k):
    if k <= 0 or not idx:
        return []
    if k >= len(idx):
        return list(idx)
    if k == 1:
        return [idx[len(idx) // 2]]
    return [idx[round(j * (len(idx) - 1) / (k - 1))] for j in range(k)]


labels = {}


def buy(i):
    if i in labels:
        return True
    if spent() >= BUDGET:
        return False
    try:
        labels[i] = label(i)
        return True
    except BudgetSpent:
        return False


# ---- 1. random baseline sample ----
rand_ids = rng.sample(range(N), N_RANDOM)
for i in rand_ids:
    buy(i)
rand_ids = [i for i in rand_ids if i in labels]
print(f"Random baseline sample: {len(rand_ids)} players labelled")

# ---- 2. our method ----
gk_idx = sorted([i for i in range(N) if gkflag[i] and i not in labels],
                key=lambda i: prox[i])
of_idx = sorted([i for i in range(N) if not gkflag[i] and i not in labels],
                key=lambda i: prox[i])
n_gk = min(len(gk_idx), max(2 if gk_idx else 0, round(N_SPREAD * len(gk_idx) / N)))
for i in spread(of_idx, N_SPREAD - n_gk) + spread(gk_idx, n_gk):
    buy(i)
print(f"After spread seed: {spent()} labelled")

method_ids = [i for i in labels if i not in set(rand_ids)]
while spent() < BUDGET:
    idx = list(labels)
    rows = [XP[i] for i in idx]
    wo = ridge(rows, [labels[i]["OVR+"] for i in idx], 5.0, CORE)
    wa = ridge(rows, [labels[i]["Age-"] for i in idx], 5.0, CORE)
    po = [pred(wo, x, CORE) for x in XP]
    pa = [pred(wa, x, CORE) for x in XP]
    mo_, so_ = zstats(po)
    ma_, sa_ = zstats(pa)
    cand = sorted((i for i in range(N) if i not in labels),
                  key=lambda i: -((po[i] - mo_) / so_ - (pa[i] - ma_) / sa_))
    got = 0
    for i in cand:
        if got >= BATCH or spent() >= BUDGET:
            break
        if buy(i):
            method_ids.append(i)
            got += 1
    if got == 0:
        break
print(f"Total labelled: {spent()} players "
      f"({len(rand_ids)} random, {len(method_ids)} chosen by our method)")

# ---- 3. scoring on a neutral yardstick (the random sample) ----
mo, so = zstats([labels[i]["OVR+"] for i in rand_ids])
ma, sa = zstats([labels[i]["Age-"] for i in rand_ids])


def score(i):
    return (labels[i]["OVR+"] - mo) / so - (labels[i]["Age-"] - ma) / sa


# The method picks from everything it has seen labelled.
picks = sorted(labels, key=lambda i: -score(i))[:TOP_K]
our_scores = [score(i) for i in picks]
our_mean = sum(our_scores) / len(our_scores)
our_ovr = sum(labels[i]["OVR+"] for i in picks) / len(picks)
our_age = sum(labels[i]["Age-"] for i in picks) / len(picks)

rand_scores = [score(i) for i in rand_ids]
rand_ovr = [labels[i]["OVR+"] for i in rand_ids]
rand_age = [labels[i]["Age-"] for i in rand_ids]
star_cut = sorted(rand_scores)[min(len(rand_scores) - 1,
                                   int(0.9 * len(rand_scores)))]

sim_means = []
ge = 0
for _ in range(N_SIM):
    draw = [rng.randrange(len(rand_scores)) for _ in range(TOP_K)]
    m = sum(rand_scores[k] for k in draw) / TOP_K
    sim_means.append(m)
    if m >= our_mean - 1e-12:
        ge += 1
p_val = (ge + 1) / (N_SIM + 1)
sim_means.sort()
rand_mean = sum(sim_means) / N_SIM
q95 = sim_means[int(0.95 * N_SIM)]
our_stars = sum(1 for s in our_scores if s >= star_cut)
exp_stars = TOP_K * sum(1 for s in rand_scores if s >= star_cut) / len(rand_scores)

print("\nOur 10 picks (true labels):")
print(f"{'rank':>4} {'row':>5} {'OVR':>6} {'Age':>5} {'score':>7}")
for r, i in enumerate(picks, 1):
    print(f"{r:>4} {i:>5} {labels[i]['OVR+']:>6.1f} "
          f"{labels[i]['Age-']:>5.1f} {score(i):>7.2f}")

print("\nComparison (score = z(OVR) - z(Age), scaled on the random sample):")
print(f"{'':<26} {'our method':>11} {'random':>9}")
print(f"{'mean score of 10 picks':<26} {our_mean:>11.2f} {rand_mean:>9.2f}")
print(f"{'mean OVR':<26} {our_ovr:>11.1f} {sum(rand_ovr) / len(rand_ovr):>9.1f}")
print(f"{'mean age':<26} {our_age:>11.1f} {sum(rand_age) / len(rand_age):>9.1f}")
print(f"{'picks in est. top 10%':<26} {our_stars:>11d} {exp_stars:>9.1f}")
print(f"\nRandom 10-player picks ({N_SIM} simulations): 95th percentile of "
      f"mean score = {q95:.2f}")
print(f"One-sided p-value (random does at least as well) = {p_val:.4f}")

yes = our_mean > rand_mean and p_val < 0.05
if yes:
    print("\nAnswer: yes - our scouting method picks clearly better and younger "
          "players than random picking would.")
else:
    print("\nAnswer: no - on this evidence our method is not reliably better "
          "than picking at random.")
print("Note: the baseline is a small random sample (15 labels), so the "
      "comparison is approximate; the gap matters more than the exact numbers.")
print(json.dumps({"verdict": "yes" if yes else "no", "picks": picks}))
