"""Step 6: a simple rule of thumb for spotting a future star.

"Future star" means the same as in steps 1 and 4: unusually good AND young.
The score is z(OVR) - z(Age), and a star is a player in the top 10% of
that score.

The rule has to be usable by hand on a new report:
  - at most 3 conditions, and all of them must hold;
  - each condition compares one free column with a whole number,
    using <= or >=;
  - it never uses OVR+ or Age-, because those are hidden.

Approach (standard library only):
  1. Read the free columns for all 1,000 players. Build FIFA-style position
     ratings and take the best one as an OVR proxy. Add some age-related
     features too: pace, agility, stamina, composure and so on.
  2. Spend the 50-label budget in two parts:
       - 26 labels spread evenly over the proxy range, with goalkeepers and
         outfielders sampled separately, so both models see variety;
       - 24 labels in batches on the players predicted to be most
         "good and young", so the star region is well covered.
  3. Fit ridge regressions for OVR+ and Age-. The feature set and ridge
     strength are chosen by leave-one-out error. Predict both goals for all
     1,000 players, and use the true values wherever we bought a label.
  4. Target: the top 10% of z(OVR) - z(Age) over the 1,000 players.
  5. Rule search: every condition "column >= t" or "column <= t", with t
     taken from whole-number quantiles of the column. A beam search finds
     the conjunctions of 1-3 conditions with the best F1 against the
     target. A condition is only added if it improves F1 by a clear margin,
     which keeps the rule short.
  6. Report how well the rule does on the whole population, and on the 50
     labelled players using their true labels.
"""
import csv
import json
import math
import os

from oracle import label, spent, BudgetSpent

DATA = os.path.join("..", "..", "..", "data", "scout1000.csv")
BUDGET = 50
N_SPREAD = 26
BATCH = 6
STAR_FRAC = 0.10
MAX_CONDS = 3
BEAM = 30
MIN_GAIN = 0.02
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

# Fill missing free values with the column mean.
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


# ---- linear algebra / ridge ----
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


FEATURE_SETS = {
    "proxy": [0, 1, 2, 3],
    "core": [0, 1, 2, 3, 4, 5, 6, 7, 8],
    "full": list(range(nf + 1)),
}
LAMS = (0.1, 0.5, 1, 2, 5, 10, 25, 50)

# ---- 1. labelling: spread seed ----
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


gk_idx = sorted([i for i in range(N) if gkflag[i]], key=lambda i: prox[i])
of_idx = sorted([i for i in range(N) if not gkflag[i]], key=lambda i: prox[i])
n_gk = min(len(gk_idx), max(3 if gk_idx else 0, round(N_SPREAD * len(gk_idx) / N)))
for i in spread(of_idx, N_SPREAD - n_gk) + spread(gk_idx, n_gk):
    buy(i)
print(f"Seed labelled: {spent()} players")


# ---- 2. labelling: model-guided toward "good and young" ----
def quick_models():
    idx = list(labels)
    rows = [XP[i] for i in idx]
    cols = FEATURE_SETS["core"]
    wo = ridge(rows, [labels[i]["OVR+"] for i in idx], 5.0, cols)
    wa = ridge(rows, [labels[i]["Age-"] for i in idx], 5.0, cols)
    return wo, wa, cols


while spent() < BUDGET:
    wo, wa, cols = quick_models()
    po = [pred(wo, x, cols) for x in XP]
    pa = [pred(wa, x, cols) for x in XP]
    mo, so = zstats(po)
    ma, sa = zstats(pa)
    cand = sorted((i for i in range(N) if i not in labels),
                  key=lambda i: -((po[i] - mo) / so - (pa[i] - ma) / sa))
    got = 0
    for i in cand:
        if got >= BATCH or spent() >= BUDGET:
            break
        if buy(i):
            got += 1
    if got == 0:
        break
print(f"Total labelled: {spent()} players")

# ---- 3. final models with LOO-chosen features and strength ----
idx = list(labels)
rows = [XP[i] for i in idx]


def fit(goal):
    ys = [labels[i][goal] for i in idx]
    best = None
    for name, cols in FEATURE_SETS.items():
        for lam in LAMS:
            err = 0.0
            for k in range(len(idx)):
                w = ridge(rows[:k] + rows[k + 1:], ys[:k] + ys[k + 1:], lam, cols)
                err += (pred(w, rows[k], cols) - ys[k]) ** 2
            rmse = math.sqrt(err / len(idx))
            if best is None or rmse < best[0]:
                best = (rmse, name, lam, cols)
    rmse, name, lam, cols = best
    w = ridge(rows, ys, lam, cols)
    lo, hi = min(ys) - 5, max(ys) + 5
    print(f"{goal}: features={name}, lambda={lam}, LOO RMSE={rmse:.2f}")
    return [labels[i][goal] if i in labels
            else min(hi, max(lo, pred(w, XP[i], cols))) for i in range(N)]


ovr = fit("OVR+")
age = fit("Age-")
mo, so = zstats(ovr)
ma, sa = zstats(age)
score = [(ovr[i] - mo) / so - (age[i] - ma) / sa for i in range(N)]
n_star = max(1, int(round(STAR_FRAC * N)))
star_ids = sorted(range(N), key=lambda i: -score[i])[:n_star]
cut_score = score[star_ids[-1]]


def to_mask(ids):
    m = 0
    for i in ids:
        m |= 1 << i
    return m


T = to_mask(star_ids)
ALL = (1 << N) - 1


def popcount(m):
    try:
        return m.bit_count()
    except AttributeError:
        return bin(m).count("1")


nT = popcount(T)
print(f"Target: top {100 * STAR_FRAC:.0f}% by z(OVR) - z(Age) "
      f"({nT} players, score >= {cut_score:.2f})")

# ---- 4. candidate conditions ----
conds = []
for c in free_cols:
    vals = sorted(players[i][c] for i in range(N))
    thr = set()
    for q in range(1, 20):
        thr.add(int(round(vals[int(q * (N - 1) / 20)])))
    for t in sorted(thr):
        ge = to_mask(i for i in range(N) if players[i][c] >= t)
        le = to_mask(i for i in range(N) if players[i][c] <= t)
        if 0 < popcount(ge) < N:
            conds.append((c, ">=", t, ge))
        if 0 < popcount(le) < N:
            conds.append((c, "<=", t, le))
print(f"Candidate conditions: {len(conds)}")


def f1(mask):
    n = popcount(mask)
    if n == 0:
        return 0.0
    return 2.0 * popcount(mask & T) / (n + nT)


# ---- 5. beam search over conjunctions of 1-3 conditions ----
beam = [((), ALL)]
best_by_depth = []
for depth in range(1, MAX_CONDS + 1):
    seen = {}
    for rule, mask in beam:
        used = {c for c, _, _, _ in rule}
        for cond in conds:
            if cond[0] in used:
                continue
            m = mask & cond[3]
            if m == mask or m == 0:
                continue
            new = rule + (cond,)
            key = tuple(sorted((c, op, t) for c, op, t, _ in new))
            if key in seen:
                continue
            seen[key] = (f1(m), new, m)
    if not seen:
        break
    ranked = sorted(seen.values(), key=lambda v: -v[0])[:BEAM]
    best_by_depth.append(ranked[0])
    beam = [(r, m) for _, r, m in ranked]

chosen = best_by_depth[0]
for cand in best_by_depth[1:]:
    if cand[0] >= chosen[0] + MIN_GAIN:
        chosen = cand
    else:
        break
best_f1, rule, rmask = chosen

print("\nBest F1 by number of conditions:")
for d, (f, r, _) in enumerate(best_by_depth, 1):
    txt = " AND ".join(f"{c} {op} {t}" for c, op, t, _ in r)
    print(f"  {d}: F1={f:.3f}  {txt}")


# ---- 6. report ----
def summary(mask, ids, is_star):
    sel = [i for i in ids if (mask >> i) & 1]
    tp = sum(1 for i in sel if is_star(i))
    pos = sum(1 for i in ids if is_star(i))
    prec = tp / len(sel) if sel else 0.0
    rec = tp / pos if pos else 0.0
    return len(sel), tp, pos, prec, rec


print("\nRULE OF THUMB - a future star if ALL of these hold:")
for c, op, t, _ in rule:
    print(f"  {c} {op} {t}")

star_set = set(star_ids)
n_sel, tp, pos, prec, rec = summary(rmask, range(N), lambda i: i in star_set)
base = nT / N
print(f"\nOn all 1,000 players (true labels where bought, model elsewhere):")
print(f"  matches {n_sel} players; {tp} of them are stars "
      f"(precision {prec:.0%}, base rate {base:.0%}, recall {rec:.0%}, "
      f"F1 {best_f1:.2f})")

lab = list(labels)
n_sel, tp, pos, prec, rec = summary(rmask, lab, lambda i: score[i] >= cut_score)
print(f"On the {len(lab)} labelled players (true OVR and age only):")
print(f"  matches {n_sel}; {tp} of them are stars; {pos} labelled stars "
      f"in total (precision {prec:.0%}, recall {rec:.0%})")

hits = sorted([i for i in lab if (rmask >> i) & 1], key=lambda i: -score[i])
if hits:
    print(f"\n{'row':>5} {'OVR':>6} {'Age':>5} {'score':>7}  star?")
    for i in hits[:12]:
        print(f"{i:>5} {labels[i]['OVR+']:>6.1f} {labels[i]['Age-']:>5.1f} "
              f"{score[i]:>7.2f}  {'yes' if score[i] >= cut_score else 'no'}")

print("\nNote: this is a rule of thumb fitted on 50 labelled players plus "
      "model estimates for the rest. Use it to shortlist players, not as a "
      "final verdict.")
print(json.dumps({"rule": [[c, op, t] for c, op, t, _ in rule]}))
