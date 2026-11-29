"""
step10.py - "Does our scouting method beat just picking players at random?"

Approach (standard library only):
  1. Split the 50-label budget into two parts:
       - 15 labels on a plain random sample of the pool. This is the control
         group, and it shows what an average player looks like.
       - 35 labels for our scouting method (as in steps 1, 4 and 7):
         15 by greedy k-center over engineered free features, so the models
         see every kind of player, then rounds of 10 on the unlabelled
         players with the best predicted "good AND young" score, using ridge
         models (free features -> OVR+ and Age-).
  2. The method picks its 10 best players among the ones IT chose to label.
     We rank them on true labels. The random group is left out of the picks,
     so the two groups do not overlap and the comparison stays clean.
  3. Quality of a player = z(OVR) - z(Age). The z-scores use the mean and std
     of the random sample, which is an unbiased estimate of the pool.
  4. Compare in three ways:
       a) mean quality of the 10 picks vs the 15 random players, with a
          one-sided permutation test;
       b) vs "pick 10 at random": a bootstrap of 10 players drawn from the
          random sample, giving the share of random draws that do as well;
       c) a tougher baseline, "label 35 at random and keep the best 10".
          This is bootstrapped from the random sample. It is a rough guide,
          because 15 players cannot show the far tail well.
     Verdict "yes" if the permutation p < 0.05, the bootstrap p < 0.05, and
     the picks also beat the tougher baseline on average.
"""
import csv
import json
import math
import os
import random

from oracle import label, spent, BudgetSpent

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join("..", "..", "..", "data", "scout1000.csv")
BUDGET = 50
N_RANDOM = 15
PHASE1 = 15
BATCH = 10
N_PICK = 10
SEED = 2024
N_PERM = 5000
N_BOOT = 5000
GOALS = ("OVR+", "Age-")

POSITIONS = {
    "ST": {"Finishing": 18, "Positioning": 13, "Heading Accuracy": 10, "Shot Power": 10,
           "Reactions": 8, "Dribbling": 7, "Ball Control": 10, "Volleys": 2,
           "Long Shots": 3, "Acceleration": 4, "Sprint Speed": 5, "Strength": 5},
    "W": {"Crossing": 9, "Dribbling": 16, "Ball Control": 14, "Short Passing": 9,
          "Positioning": 7, "Vision": 6, "Acceleration": 7, "Sprint Speed": 6,
          "Agility": 3, "Reactions": 7, "Finishing": 10, "Long Shots": 4},
    "CAM": {"Short Passing": 16, "Vision": 14, "Ball Control": 15, "Dribbling": 13,
            "Agility": 3, "Reactions": 7, "Positioning": 9, "Long Shots": 5,
            "Finishing": 7, "Shot Power": 5, "Acceleration": 4},
    "CM": {"Short Passing": 17, "Long Passing": 13, "Vision": 13, "Ball Control": 14,
           "Dribbling": 7, "Reactions": 8, "Interceptions": 5, "Positioning": 6,
           "Stamina": 6, "Long Shots": 4, "Standing Tackle": 5},
    "CDM": {"Short Passing": 14, "Long Passing": 10, "Interceptions": 14,
            "Def Awareness": 14, "Standing Tackle": 12, "Sliding Tackle": 5,
            "Ball Control": 10, "Reactions": 7, "Stamina": 6, "Strength": 4,
            "Aggression": 5},
    "CB": {"Heading Accuracy": 10, "Def Awareness": 14, "Interceptions": 13,
           "Standing Tackle": 17, "Sliding Tackle": 14, "Strength": 10,
           "Aggression": 7, "Reactions": 5, "Ball Control": 4, "Short Passing": 5,
           "Jumping": 3},
    "FB": {"Acceleration": 5, "Sprint Speed": 7, "Stamina": 8, "Reactions": 8,
           "Ball Control": 7, "Crossing": 9, "Heading Accuracy": 4, "Short Passing": 7,
           "Interceptions": 12, "Def Awareness": 8, "Standing Tackle": 11,
           "Sliding Tackle": 14},
    "GK": {"GK Diving": 21, "GK Handling": 21, "GK Kicking": 5, "GK Positioning": 21,
           "GK Reflexes": 21, "Reactions": 11},
}
FACE = ["PAC", "SHO", "PAS", "DRI", "DEF", "PHY"]


# ---------------------------------------------------------------- data
def resolve(p):
    if os.path.exists(p):
        return p
    alt = os.path.join(HERE, p)
    return alt if os.path.exists(alt) else p


def load(path):
    with open(resolve(path), newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    header = [h.strip() for h in rows[0]]
    data = [r for r in rows[1:] if any(c.strip() for c in r)]
    cols = {}
    for j, h in enumerate(header):
        if h in GOALS:
            continue
        vals = []
        for r in data:
            try:
                vals.append(float(r[j]))
            except (ValueError, IndexError):
                vals.append(None)
        known = [v for v in vals if v is not None]
        m = sum(known) / len(known) if known else 0.0
        cols[h] = [m if v is None else v for v in vals]
    return len(data), cols


def features(n, cols):
    has = lambda k: k in cols
    out = []
    for i in range(n):
        g = lambda k: cols[k][i] if k in cols else 0.0
        pos = []
        for _, w in POSITIONS.items():
            ws = [(k, v) for k, v in w.items() if has(k)]
            tot = sum(v for _, v in ws) or 1.0
            pos.append(sum(g(k) * v for k, v in ws) / tot)
        row = pos + [max(pos), max(pos[:-1])]
        six = sorted((g(c) for c in FACE if has(c)), reverse=True)
        row += (six + [0.0] * 3)[:3]
        for k in ("Reactions", "Composure", "Skill moves", "Weak foot",
                  "Acceleration", "Sprint Speed", "Agility", "Stamina", "Strength"):
            row.append(g(k))
        pace = (g("Acceleration") + g("Sprint Speed")) / 2
        exp_ = (g("Reactions") + g("Composure")) / 2
        row.append(pace - exp_)
        row.append(max(pos) - exp_)
        out.append(row)
    d = len(out[0])
    mu = [sum(r[j] for r in out) / n for j in range(d)]
    sd = [math.sqrt(sum((r[j] - mu[j]) ** 2 for r in out) / n) or 1.0 for j in range(d)]
    return [[(r[j] - mu[j]) / sd[j] for j in range(d)] for r in out]


# ---------------------------------------------------------------- ridge
def solve(A, b):
    n = len(A)
    M = [A[i][:] + [b[i]] for i in range(n)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(M[r][c]))
        M[c], M[p] = M[p], M[c]
        piv = M[c][c] or 1e-12
        for r in range(n):
            if r != c:
                f = M[r][c] / piv
                if f:
                    for k in range(c, n + 1):
                        M[r][k] -= f * M[c][k]
    return [M[i][n] / (M[i][i] or 1e-12) for i in range(n)]


def ridge_fit(X, y, lam):
    d, n = len(X[0]), len(X)
    xm = [sum(x[j] for x in X) / n for j in range(d)]
    ym = sum(y) / n
    Xc = [[x[j] - xm[j] for j in range(d)] for x in X]
    A = [[sum(x[i] * x[j] for x in Xc) + (lam if i == j else 0.0) for j in range(d)]
         for i in range(d)]
    b = [sum(x[i] * (yy - ym) for x, yy in zip(Xc, y)) for i in range(d)]
    w = solve(A, b)
    return lambda x: ym + sum(wi * (xi - mj) for wi, xi, mj in zip(w, x, xm))


def loo_rmse(X, y, lam):
    err = 0.0
    for k in range(len(X)):
        f = ridge_fit(X[:k] + X[k + 1:], y[:k] + y[k + 1:], lam)
        err += (f(X[k]) - y[k]) ** 2
    return math.sqrt(err / len(X))


def fit_best(X, y, name=None):
    best = (None, float("inf"))
    for lam in (1.0, 3.0, 10.0, 30.0):
        e = loo_rmse(X, y, lam)
        if e < best[1]:
            best = (lam, e)
    if name:
        print(f"  {name}: lambda={best[0]}, LOO RMSE={best[1]:.2f}")
    return ridge_fit(X, y, best[0])


def zstats(v):
    m = sum(v) / len(v)
    s = math.sqrt(sum((a - m) ** 2 for a in v) / len(v)) or 1.0
    return m, s


def mean(v):
    return sum(v) / len(v) if v else 0.0


def pct(v, q):
    s = sorted(v)
    k = (len(s) - 1) * q
    lo, hi = int(math.floor(k)), int(math.ceil(k))
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def kcenter(X, k, start):
    n = len(X)
    dist = lambda a, b: sum((p - q) ** 2 for p, q in zip(a, b))
    best = [min(dist(X[i], X[s]) for s in start) for i in range(n)]
    out = []
    while len(out) < k:
        nxt = max(range(n), key=lambda i: best[i])
        if best[nxt] <= 0:
            break
        out.append(nxt)
        for i in range(n):
            d = dist(X[i], X[nxt])
            if d < best[i]:
                best[i] = d
    return out


def get_label(i, labels):
    if i in labels:
        return True
    if spent() >= BUDGET:
        return False
    try:
        labels[i] = label(i)
        return True
    except BudgetSpent:
        return False


# ---------------------------------------------------------------- main
def main():
    rng = random.Random(SEED)
    n, cols = load(DATA)
    X = features(n, cols)
    d = len(X[0])
    print(f"Loaded {n} players; {d} engineered free features.")

    labels = {}
    # ---- control group: plain random sample
    rand_rows = rng.sample(range(n), N_RANDOM)
    for i in rand_rows:
        get_label(i, labels)
    rand_rows = [i for i in rand_rows if i in labels]
    print(f"Control: labelled {len(rand_rows)} players chosen at random.")

    # ---- scouting method: k-center, then model-guided rounds
    method = []
    for i in kcenter(X, PHASE1, list(labels)):
        if i in labels:
            continue
        if not get_label(i, labels):
            break
        method.append(i)
    print(f"Method phase 1: labelled {len(method)} spread-out players.")

    def models(verbose=False):
        L = sorted(labels)
        Xl = [X[i] for i in L]
        fo = fit_best(Xl, [float(labels[i]["OVR+"]) for i in L], "OVR+" if verbose else None)
        fa = fit_best(Xl, [float(labels[i]["Age-"]) for i in L], "Age-" if verbose else None)
        return fo, fa

    rnd = 1
    while spent() < BUDGET:
        fo, fa = models()
        po = [fo(x) for x in X]
        pa = [fa(x) for x in X]
        mo, so = zstats(po)
        ma, sa = zstats(pa)
        comp = [1.5 * (po[i] - mo) / so - (pa[i] - ma) / sa for i in range(n)]
        cand = sorted((i for i in range(n) if i not in labels), key=lambda i: -comp[i])
        k = min(BATCH, BUDGET - spent())
        got = 0
        for i in cand[:k]:
            if not get_label(i, labels):
                break
            method.append(i)
            got += 1
        print(f"Method round {rnd}: labelled {got} promising players (spent={spent()}).")
        rnd += 1
        if got == 0:
            break
    print("Models fitted on all labels (for reference):")
    models(verbose=True)

    # ---- quality on true labels, z-scored against the random sample
    ovr = {i: float(labels[i]["OVR+"]) for i in labels}
    age = {i: float(labels[i]["Age-"]) for i in labels}
    mo, so = zstats([ovr[i] for i in rand_rows])
    ma, sa = zstats([age[i] for i in rand_rows])
    q = {i: (ovr[i] - mo) / so - (age[i] - ma) / sa for i in labels}

    picks = sorted(method, key=lambda i: (-q[i], -ovr[i], age[i]))[:N_PICK]
    pq = [q[i] for i in picks]
    rq = [q[i] for i in rand_rows]

    print(f"\nMethod's top {len(picks)} picks (true labels):")
    print(f"{'#':>3} {'row':>5} {'OVR':>6} {'Age':>5} {'quality':>8}")
    for r, i in enumerate(picks, 1):
        print(f"{r:>3} {i:>5} {ovr[i]:>6.1f} {age[i]:>5.1f} {q[i]:>+8.2f}")
    print(f"\nRandom sample ({len(rand_rows)} players): mean OVR {mean([ovr[i] for i in rand_rows]):.1f}, "
          f"mean Age {mean([age[i] for i in rand_rows]):.1f}, mean quality {mean(rq):+.2f}")
    print(f"Method picks ({len(picks)} players):  mean OVR {mean([ovr[i] for i in picks]):.1f}, "
          f"mean Age {mean([age[i] for i in picks]):.1f}, mean quality {mean(pq):+.2f}")
    print(f"All {len(method)} method-labelled players: mean quality "
          f"{mean([q[i] for i in method]):+.2f} (shows the search itself aims well)")

    # ---- a) permutation test: picks vs random sample
    obs = mean(pq) - mean(rq)
    pooled = pq + rq
    hits = 0
    for _ in range(N_PERM):
        rng.shuffle(pooled)
        if mean(pooled[:len(pq)]) - mean(pooled[len(pq):]) >= obs - 1e-12:
            hits += 1
    p_perm = (hits + 1) / (N_PERM + 1)

    # ---- b) bootstrap "pick 10 at random"
    boot10 = [mean([rng.choice(rq) for _ in range(N_PICK)]) for _ in range(N_BOOT)]
    p_boot = (sum(1 for b in boot10 if b >= mean(pq)) + 1) / (N_BOOT + 1)

    # ---- c) tougher baseline: label 35 at random, keep the best 10
    m_eff = len(method)
    tough = []
    for _ in range(N_BOOT):
        s = sorted((rng.choice(rq) for _ in range(m_eff)), reverse=True)
        tough.append(mean(s[:N_PICK]))
    tough_m = mean(tough)
    share_tough = sum(1 for t in tough if t >= mean(pq)) / N_BOOT

    beat_both = sum(1 for i in picks if ovr[i] > mean([ovr[j] for j in rand_rows])
                    and age[i] < mean([age[j] for j in rand_rows]))

    print(f"\na) Picks vs random sample: quality gap {obs:+.2f}, "
          f"permutation p = {p_perm:.4f} (one-sided)")
    print(f"b) 'Pick 10 at random' (bootstrap): mean quality {mean(boot10):+.2f}, "
          f"95% range [{pct(boot10, 0.025):+.2f}, {pct(boot10, 0.975):+.2f}]; "
          f"p = {p_boot:.4f}")
    print(f"c) 'Label {m_eff} at random, keep best 10' (bootstrap, rough): "
          f"mean quality {tough_m:+.2f}; share at least as good as ours {share_tough:.2f}")
    print(f"{beat_both} of {len(picks)} picks are both better rated AND younger than "
          f"the random average.")

    yes = obs > 0 and p_perm < 0.05 and p_boot < 0.05 and mean(pq) > tough_m
    if yes:
        print("\nAnswer: YES - our method's picks are clearly better and younger than "
              "random picks, and they beat even random labelling with the same budget.")
    else:
        print("\nAnswer: NO - on this budget the method's picks are not clearly better "
              "than what random picking delivers.")
    print(f"Labels used: {spent()} / {BUDGET} ({len(rand_rows)} random control, "
          f"{len(method)} method)")
    print(json.dumps({"verdict": "yes" if yes else "no", "picks": picks}))


if __name__ == "__main__":
    main()
