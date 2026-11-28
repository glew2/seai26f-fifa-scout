"""Step 4: flag streaming scouting reports that are worth a closer look.

"Worth a closer look" means the same as in step 1: unusually good AND young,
scored as  z(OVR) - z(Age).

Approach (standard library only):
  1. Read the free columns of the 1,000 scout players. Build FIFA-style
     position ratings (best one = OVR proxy) and some age-related features
     (pace, agility, stamina, composure, reactions ...).
  2. Spend the 50-label budget on scout1000 players before the stream starts:
       - 30 spread evenly over the proxy range (goalkeepers and outfielders
         sampled separately), so the models see the whole range;
       - 20 spread over the top quarter of the proxy, where the flag
         decisions are actually made.
  3. Fit ridge regressions for OVR+ and Age-. Feature set and ridge strength
     are chosen by leave-one-out error, separately for each goal.
  4. Set the flag threshold before seeing any report: predict the
     "good and young" score for all 1,000 scout players and take the
     90th percentile. Roughly the top 10% would be flagged.
  5. Read stream_reports.csv one row at a time, in file order. Predict the
     score for that report only and flag it right away if it clears the
     threshold. No later report is used for an earlier decision.
"""
import csv
import json
import math
import os

from oracle import label, spent, BudgetSpent

DATA = os.path.join("..", "..", "..", "data", "scout1000.csv")
STREAM = os.path.join("..", "..", "..", "data", "stream_reports.csv")
BUDGET = 50
N_SPREAD = 30
FLAG_QUANTILE = 0.90
GOALS = ("OVR+", "Age-")


def parse(header, r):
    rec = {}
    for h, v in zip(header, r):
        try:
            rec[h] = float(v)
        except ValueError:
            rec[h] = None
    return rec


def load(path):
    with open(path, newline="") as f:
        rows = [r for r in csv.reader(f) if r]
    header = [h.strip() for h in rows[0]]
    return header, [parse(header, r) for r in rows[1:]]


header, players = load(DATA)
N = len(players)
free_cols = [h for h in header if h not in GOALS]

# missing free values -> column mean over scout1000 (known before the stream)
col_mean = {}
for c in free_cols:
    vals = [p.get(c) for p in players if p.get(c) is not None]
    col_mean[c] = sum(vals) / len(vals) if vals else 50.0


def fill(p):
    for c in free_cols:
        if p.get(c) is None:
            p[c] = col_mean[c]
    return p


for p in players:
    fill(p)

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


P_info = [describe(p) for p in players]
allF = [d[2] for d in P_info]
nf = len(allF[0])
mu = [sum(r[j] for r in allF) / N for j in range(nf)]
sd = [math.sqrt(sum((r[j] - mu[j]) ** 2 for r in allF) / N) or 1.0
      for j in range(nf)]


def design(f):
    return [1.0] + [(f[j] - mu[j]) / sd[j] for j in range(nf)]


XP = [design(d[2]) for d in P_info]
prox = [d[0] for d in P_info]

# ---- 1. choose whom to label ----
gk_idx = sorted([i for i in range(N) if P_info[i][1]], key=lambda i: prox[i])
of_idx = sorted([i for i in range(N) if not P_info[i][1]], key=lambda i: prox[i])


def spread(idx, k):
    if k <= 0 or not idx:
        return []
    if k >= len(idx):
        return list(idx)
    if k == 1:
        return [idx[len(idx) // 2]]
    return [idx[round(j * (len(idx) - 1) / (k - 1))] for j in range(k)]


n_gk = min(len(gk_idx), max(3 if gk_idx else 0, round(N_SPREAD * len(gk_idx) / N)))
chosen = []
for i in spread(of_idx, N_SPREAD - n_gk) + spread(gk_idx, n_gk):
    if i not in chosen:
        chosen.append(i)
by_proxy = sorted(range(N), key=lambda i: prox[i])
top_q = [i for i in by_proxy[int(0.75 * N):] if i not in chosen]
for i in spread(top_q, BUDGET - len(chosen)):
    if i not in chosen:
        chosen.append(i)
for i in reversed(by_proxy):  # top up if anything was left over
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
        labels[i] = label(i)
    except BudgetSpent:
        break
print(f"Labelled {spent()} scout players "
      f"({sum(P_info[i][1] for i in labels):.0f} goalkeepers)")


# ---- 2. ridge models with LOO-chosen features and strength ----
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


idx = list(labels)
rows = [XP[i] for i in idx]
FEATURE_SETS = {
    "proxy": [0, 1, 2],
    "proxy+gk": [0, 1, 2, 3, 5],
    "core": [0, 1, 2, 3, 4, 5, 6, 7],
    "full": list(range(nf + 1)),
}
LAMS = (0.1, 0.5, 1, 2, 5, 10, 25, 50)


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
    return w, cols, lo, hi


wo, co, lo_o, hi_o = fit("OVR+")
wa, ca, lo_a, hi_a = fit("Age-")


def zstats(vals):
    m = sum(vals) / len(vals)
    s = math.sqrt(sum((v - m) ** 2 for v in vals) / len(vals)) or 1.0
    return m, s


# z-scales come from the predicted scout population (known before stream)
po_all = [min(hi_o, max(lo_o, pred(wo, x, co))) for x in XP]
pa_all = [min(hi_a, max(lo_a, pred(wa, x, ca))) for x in XP]
mo, so = zstats(po_all)
ma, sa = zstats(pa_all)


def score_of(o, a):
    return (o - mo) / so - (a - ma) / sa


scout_scores = sorted(score_of(o, a) for o, a in zip(po_all, pa_all))
THRESH = scout_scores[min(N - 1, int(FLAG_QUANTILE * N))]
print(f"Flag threshold (score = z(OVR) - z(Age), top {100 * (1 - FLAG_QUANTILE):.0f}% "
      f"of scout1000): {THRESH:.2f}")

# ---- 3. the stream: decide one report at a time ----
flagged = []
print(f"\n{'row':>4} {'predOVR':>8} {'predAge':>8} {'score':>6}  decision")
with open(STREAM, newline="") as f:
    reader = csv.reader(f)
    s_header = None
    row_no = -1
    for r in reader:
        if not r:
            continue
        if s_header is None:
            s_header = [h.strip() for h in r]
            continue
        row_no += 1
        p = fill(parse(s_header, r))
        x = design(describe(p)[2])
        o = min(hi_o, max(lo_o, pred(wo, x, co)))
        a = min(hi_a, max(lo_a, pred(wa, x, ca)))
        s = score_of(o, a)
        flag = s >= THRESH
        if flag:
            flagged.append(row_no)
        print(f"{row_no:>4} {o:>8.1f} {a:>8.1f} {s:>6.2f}  "
              f"{'LOOK CLOSER' if flag else 'pass'}")

print(f"\nFlagged {len(flagged)} of {row_no + 1} reports as worth a closer look.")
print(json.dumps({"flagged": flagged}))
