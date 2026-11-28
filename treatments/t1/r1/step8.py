"""Step 8: which one stat should each youngster work on to raise his rating most?

Method (standard library only):
  * Goalkeepers and outfield players get different models. Goalkeepers are
    detected as in steps 2-5: their face stats equal their whole-number GK
    stats. Outfield players have filled-in, fractional GK stats, so those
    columns are not used for them.
  * Trainable stats are the detailed attributes, Acceleration ... Strength.
    Goalkeepers also get the five GK stats. These are left out:
      - the six face stats (PAC..PHY), which summarise the detailed stats,
      - OVR+ (the target) and Age- (not trainable),
      - Weak foot and Skill moves, which use a 1-5 star scale, not 0-99.
  * The advice is personal. The value of a stat depends on the type of
    player. A winger's rating depends on different stats than a centre
    back's. So for each youngster we:
      - take his 150 most similar players of the same kind (GK or outfield),
        measured by distance on the standardized trainable stats. The
        youngster himself is left out.
      - fit a ridge regression of OVR+ on the trainable stats for those
        neighbours. Each coefficient is "OVR points per stat point" for
        players like him.
      - assume a realistic training gain of +5 points in one stat. The gain
        is capped at 99 (no room above that).
      - expected OVR gain = max(0, coefficient) * the points actually added.
  * The stat with the largest expected gain is the advice. Ties go to the
    alphabetically first stat name.
  * This is an association learned from other players, not a guarantee.
"""
import csv
import json
import math
import os

DATA = os.path.join("..", "..", "..", "data", "fifa1000.csv")
TARGET = "OVR+"
AGE = "Age-"
YOUNGSTERS = [8, 263, 311, 398, 433, 443, 466, 477, 501, 899]
FACE = ["PAC", "SHO", "PAS", "DRI", "DEF", "PHY"]
GKS = ["GK Diving", "GK Handling", "GK Kicking", "GK Positioning", "GK Reflexes"]
STAR_SCALE = ["Weak foot", "Skill moves"]
EXCLUDE = set([TARGET, AGE] + FACE + GKS + STAR_SCALE)
NEIGHBOURS = 150
LAMBDA = 5.0
STEP = 5.0
MAX_STAT = 99.0


def to_float(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def load(path):
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = [h.strip() for h in next(reader)]
        rows = []
        for r in reader:
            if not r or all(not c.strip() for c in r):
                continue
            vals = [to_float(c.strip()) for c in r]
            vals += [None] * (len(header) - len(vals))
            rows.append(vals[:len(header)])
    return header, rows


def is_gk(r, idx):
    d = r[idx["GK Diving"]]
    p = r[idx["PAC"]]
    if d is None or p is None:
        return False
    return abs(d - round(d)) < 1e-6 and abs(p - d) < 1e-6


def mean(v):
    return sum(v) / len(v) if v else 0.0


def std(v):
    if len(v) < 2:
        return 1.0
    m = mean(v)
    return math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1)) or 1.0


def gram(Z, y):
    p = len(Z[0])
    G = [[0.0] * p for _ in range(p)]
    b = [0.0] * p
    for z, t in zip(Z, y):
        for a in range(p):
            za = z[a]
            if za == 0.0:
                continue
            Ga = G[a]
            for c in range(a, p):
                Ga[c] += za * z[c]
            b[a] += za * t
    for a in range(p):
        for c in range(a):
            G[a][c] = G[c][a]
    return G, b


def solve(G, b, lam):
    p = len(b)
    A = [G[i][:] + [b[i]] for i in range(p)]
    for i in range(1, p):  # no penalty on the intercept
        A[i][i] += lam
    for col in range(p):
        piv = max(range(col, p), key=lambda r: abs(A[r][col]))
        if abs(A[piv][col]) < 1e-12:
            continue
        A[col], A[piv] = A[piv], A[col]
        pv = A[col][col]
        rowc = A[col]
        for r in range(p):
            if r != col:
                f = A[r][col] / pv
                if f != 0.0:
                    rr = A[r]
                    for c in range(col, p + 1):
                        rr[c] -= f * rowc[c]
    return [A[i][p] / A[i][i] if abs(A[i][i]) > 1e-12 else 0.0 for i in range(p)]


def main():
    header, rows = load(DATA)
    idx = {h: j for j, h in enumerate(header)}
    io, ia = idx[TARGET], idx[AGE]
    gk = [is_gk(r, idx) for r in rows]
    detail = [h for h in header if h not in EXCLUDE]

    print(f"Loaded {len(rows)} players from {DATA}")
    print(f"Assumed training gain: +{STEP:g} points in one stat (capped at "
          f"{MAX_STAT:g}); local ridge model on the {NEIGHBOURS} most similar "
          f"players of the same kind\n")

    # Prepare each group (goalkeepers / outfield) once.
    groups = {}
    for g in (True, False):
        cols = detail + (GKS if g else [])
        cj = [idx[h] for h in cols]
        members = [i for i, r in enumerate(rows) if gk[i] == g]
        means = [mean([rows[i][j] for i in members if rows[i][j] is not None])
                 for j in cj]
        X = {i: [(rows[i][j] if rows[i][j] is not None else means[k])
                 for k, j in enumerate(cj)] for i in members}
        p = len(cols)
        mu = [mean([X[i][k] for i in members]) for k in range(p)]
        sd = [std([X[i][k] for i in members]) for k in range(p)]
        Z = {i: [(X[i][k] - mu[k]) / sd[k] for k in range(p)] for i in members}
        trainable = [i for i in members if rows[i][io] is not None]
        groups[g] = (cols, X, Z, sd, trainable)

    advice = {}
    print(f"{'row':>5} {'age':>4} {'OVR':>4} {'GK':>3}  "
          f"{'best stat':>18} {'now':>4} {'OVR/pt':>7} {'+OVR':>5}   runners-up")
    for i in YOUNGSTERS:
        if i < 0 or i >= len(rows):
            print(f"{i:>5}  (row not in data)")
            continue
        r = rows[i]
        g = gk[i]
        cols, X, Z, sd, trainable = groups[g]
        zi = Z[i]
        pool = [j for j in trainable if j != i]
        pool.sort(key=lambda j: (sum((a - b) ** 2 for a, b in zip(Z[j], zi)), j))
        near = pool[:min(NEIGHBOURS, len(pool))]

        Zn = [[1.0] + Z[j] for j in near]
        yn = [rows[j][io] for j in near]
        G, b = gram(Zn, yn)
        w = solve(G, b, LAMBDA)

        gains = []
        for k, name in enumerate(cols):
            per_unit = w[k + 1] / sd[k]
            room = max(0.0, min(STEP, MAX_STAT - X[i][k]))
            gain = max(0.0, per_unit) * room
            gains.append((gain, name, X[i][k], per_unit))
        gains.sort(key=lambda t: (-t[0], t[1]))
        best = gains[0]
        advice[str(i)] = best[1]

        age = r[ia]
        ovr = r[io]
        runners = ", ".join(f"{n} +{gn:.2f}" for gn, n, _, _ in gains[1:3])
        print(f"{i:>5} {age if age is not None else float('nan'):>4.0f} "
              f"{ovr if ovr is not None else float('nan'):>4.0f} "
              f"{'yes' if g else '':>3}  {best[1]:>18} {best[2]:>4.0f} "
              f"{best[3]:>7.3f} {best[0]:>5.2f}   {runners}")

    print(f"\n+OVR = expected rating gain from +{STEP:g} points in that stat, "
          "learned from similar players.")
    print("This is an association from the data, not a guarantee of improvement.")
    print()
    print(json.dumps({"advice": advice}))


if __name__ == "__main__":
    main()
