"""Step 7: the best trade-offs between how good a player is and how young he is.

"Best trade-off" = the Pareto front over the two goals:
    maximise OVR+ and minimise Age-.
A player is on the front if no other player is at least as good AND at least
as young, and strictly better on one of the two.

Approach (standard library only):
  1. Read the free columns for all 1,000 players. Build FIFA-style position
     ratings (best one = OVR proxy) plus age-related features, as in steps 4/6.
  2. Spend the 50-label budget in two parts:
       - 20 labels spread evenly over the proxy range (goalkeepers and
         outfielders sampled separately) so both models see variety;
       - 30 labels in batches of 5, chosen by an optimistic Pareto search.
         Fit ridge models for OVR+ and Age-, give each unlabelled player
         an optimistic guess (predicted OVR + half the error, predicted age
         - half the error). Labelled players keep their true values. Then
         sort everyone into Pareto layers and buy the unlabelled players in
         the best layers, spread across the age range.
  3. The final front uses true labels only. It is the non-dominated set of
     the labelled players. Model guesses are used only to decide whom to
     label, never to put someone on the list.
"""
import csv
import json
import math
import os

from oracle import label, spent, BudgetSpent

DATA = os.path.join("..", "..", "..", "data", "scout1000.csv")
BUDGET = 50
N_SPREAD = 20
BATCH = 5
OPTIMISM = 0.5
GOALS = ("OVR+", "Age-")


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


FEATURE_SETS = {
    "proxy": [0, 1, 2, 3],
    "core": [0, 1, 2, 3, 4, 5, 6, 7, 8],
    "full": list(range(nf + 1)),
}
LAMS = (0.5, 2, 5, 10, 25, 50)


def fit(idx, goal, verbose=False):
    """LOO-chosen ridge; returns (weights, cols, loo_rmse, lo, hi)."""
    rows = [XP[i] for i in idx]
    ys = [labels[i][goal] for i in idx]
    best = None
    for name, cols in FEATURE_SETS.items():
        if len(cols) >= len(idx) - 2:
            continue
        for lam in LAMS:
            err = 0.0
            for k in range(len(idx)):
                w = ridge(rows[:k] + rows[k + 1:], ys[:k] + ys[k + 1:], lam, cols)
                err += (pred(w, rows[k], cols) - ys[k]) ** 2
            rmse = math.sqrt(err / len(idx))
            if best is None or rmse < best[0]:
                best = (rmse, name, lam, cols)
    rmse, name, lam, cols = best
    if verbose:
        print(f"{goal}: features={name}, lambda={lam}, LOO RMSE={rmse:.2f}")
    w = ridge(rows, ys, lam, cols)
    return w, cols, rmse, min(ys) - 5, max(ys) + 5


def pareto_layers(ids, ovr, age, max_layers=None):
    """2-D non-dominated sorting: maximise ovr, minimise age."""
    remaining = list(ids)
    layers = []
    while remaining and (max_layers is None or len(layers) < max_layers):
        order = sorted(remaining, key=lambda i: (-ovr[i], age[i]))
        front, rest = [], []
        best_age_higher = float("inf")  # min age among strictly higher OVR
        k = 0
        while k < len(order):
            j = k
            while j + 1 < len(order) and ovr[order[j + 1]] == ovr[order[k]]:
                j += 1
            group = order[k:j + 1]
            gmin = min(age[i] for i in group)
            for i in group:
                if age[i] > gmin or best_age_higher <= age[i]:
                    rest.append(i)
                else:
                    front.append(i)
            best_age_higher = min(best_age_higher, gmin)
            k = j + 1
        layers.append(front)
        remaining = rest
    return layers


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


def spread(idx, k):
    if k <= 0 or not idx:
        return []
    if k >= len(idx):
        return list(idx)
    if k == 1:
        return [idx[len(idx) // 2]]
    return [idx[round(j * (len(idx) - 1) / (k - 1))] for j in range(k)]


# ---- 1. spread seed ----
gk_idx = sorted([i for i in range(N) if gkflag[i]], key=lambda i: prox[i])
of_idx = sorted([i for i in range(N) if not gkflag[i]], key=lambda i: prox[i])
n_gk = min(len(gk_idx), max(2 if gk_idx else 0, round(N_SPREAD * len(gk_idx) / N)))
for i in spread(of_idx, N_SPREAD - n_gk) + spread(gk_idx, n_gk):
    buy(i)
print(f"Seed labelled: {spent()} players")

# ---- 2. optimistic Pareto-guided labelling ----
rounds = 0
while spent() < BUDGET:
    idx = list(labels)
    wo, co, ro, lo_o, hi_o, = fit(idx, "OVR+")[:5]
    wa, ca, ra, lo_a, hi_a = fit(idx, "Age-")
    opt_o, opt_a = [0.0] * N, [0.0] * N
    for i in range(N):
        if i in labels:
            opt_o[i] = labels[i]["OVR+"]
            opt_a[i] = labels[i]["Age-"]
        else:
            o = min(hi_o, max(lo_o, pred(wo, XP[i], co)))
            a = min(hi_a, max(lo_a, pred(wa, XP[i], ca)))
            opt_o[i] = o + OPTIMISM * ro
            opt_a[i] = a - OPTIMISM * ra
    layers = pareto_layers(range(N), opt_o, opt_a, max_layers=6)
    picks = []
    for layer in layers:
        cand = sorted((i for i in layer if i not in labels),
                      key=lambda i: opt_a[i])
        need = BATCH - len(picks)
        if need <= 0:
            break
        picks += spread(cand, need)
    if not picks:
        picks = sorted((i for i in range(N) if i not in labels),
                       key=lambda i: -prox[i])[:BATCH]
    got = 0
    for i in picks:
        if spent() >= BUDGET:
            break
        if i not in labels and buy(i):
            got += 1
    rounds += 1
    if got == 0:
        break
print(f"Total labelled: {spent()} players after {rounds} guided rounds")

idx = list(labels)
fit(idx, "OVR+", verbose=True)
fit(idx, "Age-", verbose=True)

# ---- 3. the front, on true labels only ----
true_o = {i: labels[i]["OVR+"] for i in idx}
true_a = {i: labels[i]["Age-"] for i in idx}
layers = pareto_layers(idx, true_o, true_a, max_layers=2)
front = sorted(layers[0], key=lambda i: (true_a[i], -true_o[i]))

print("\nBest trade-offs between rating and youth (Pareto front, true labels):")
print("No one else in the labelled pool is both at least as good and at "
      "least as young.")
print(f"{'row':>5} {'OVR':>6} {'Age':>5}  position")
for i in front:
    print(f"{i:>5} {true_o[i]:>6.1f} {true_a[i]:>5.1f}  "
          f"{'GK' if gkflag[i] else 'outfield'}")
if len(layers) > 1 and layers[1]:
    nxt = sorted(layers[1], key=lambda i: true_a[i])
    print("\nRunners-up (second layer):")
    for i in nxt[:8]:
        print(f"{i:>5} {true_o[i]:>6.1f} {true_a[i]:>5.1f}")
print("\nRead left to right: each step up in age on this list buys a higher "
      "rating. Older players not listed are beaten on both counts.")
print(json.dumps({"front": front}))
