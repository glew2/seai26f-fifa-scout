"""Step 3: do players with more skill moves really have higher ratings?

Method (standard library only):
  * Group players by Skill moves (1-5) and report count, mean, median OVR+.
  * Spearman rank correlation between Skill moves and OVR+, with a seeded
    permutation test for significance.
  * Goalkeepers almost always have 1 skill move, which could distort the
    result. They are detected as in step 2 (face stats equal integer GK
    stats), and the test is repeated on outfield players only.
  * Age is a possible confounder, so a partial rank correlation that
    controls for age is also reported for outfield players.
  * Verdict is "yes" when the outfield correlation is positive, at least
    weak in size (rho >= 0.1) and significant (p < 0.05). Otherwise "no".
"""
import csv
import json
import math
import os
import random

DATA = os.path.join("..", "..", "..", "data", "fifa1000.csv")
PERMUTATIONS = 2000
SEED = 12345
ALPHA = 0.05
MIN_RHO = 0.1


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
            rows.append([to_float(c.strip()) for c in r])
    return header, rows


def is_gk(r, idx):
    d = r[idx["GK Diving"]]
    p = r[idx["PAC"]]
    if d is None or p is None:
        return False
    return abs(d - round(d)) < 1e-6 and abs(p - d) < 1e-6


def ranks(v):
    """Average ranks (ties share the mean rank)."""
    order = sorted(range(len(v)), key=lambda i: v[i])
    out = [0.0] * len(v)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
            j += 1
        r = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            out[order[k]] = r
        i = j + 1
    return out


def pearson(x, y):
    n = len(x)
    mx = sum(x) / n
    my = sum(y) / n
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    sxx = sum((a - mx) ** 2 for a in x)
    syy = sum((b - my) ** 2 for b in y)
    if sxx == 0 or syy == 0:
        return 0.0
    return sxy / math.sqrt(sxx * syy)


def spearman_test(x, y, rng):
    rx, ry = ranks(x), ranks(y)
    rho = pearson(rx, ry)
    # Precompute centred ranks for a fast permutation loop.
    n = len(rx)
    mx = sum(rx) / n
    my = sum(ry) / n
    cx = [a - mx for a in rx]
    cy = [b - my for b in ry]
    denom = math.sqrt(sum(a * a for a in cx) * sum(b * b for b in cy)) or 1.0
    obs = abs(rho)
    hits = 0
    perm = cy[:]
    for _ in range(PERMUTATIONS):
        rng.shuffle(perm)
        r = sum(a * b for a, b in zip(cx, perm)) / denom
        if abs(r) >= obs - 1e-12:
            hits += 1
    p = (hits + 1) / (PERMUTATIONS + 1)
    return rho, p


def partial_rank_corr(x, y, z):
    rx, ry, rz = ranks(x), ranks(y), ranks(z)
    rxy = pearson(rx, ry)
    rxz = pearson(rx, rz)
    ryz = pearson(ry, rz)
    d = math.sqrt(max(1e-12, (1 - rxz ** 2) * (1 - ryz ** 2)))
    return (rxy - rxz * ryz) / d


def median(v):
    s = sorted(v)
    n = len(s)
    if n == 0:
        return float("nan")
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2.0


def group_table(sm, ovr, title):
    print(title)
    print(f"{'skill moves':>11} {'players':>8} {'mean OVR':>9} {'median':>7}")
    groups = {}
    for s, o in zip(sm, ovr):
        groups.setdefault(int(round(s)), []).append(o)
    for k in sorted(groups):
        g = groups[k]
        print(f"{k:>11} {len(g):>8} {sum(g) / len(g):>9.2f} {median(g):>7.1f}")
    print()
    return groups


def main():
    header, rows = load(DATA)
    idx = {h: j for j, h in enumerate(header)}
    io, isk, ia = idx["OVR+"], idx["Skill moves"], idx["Age-"]
    rows = [r for r in rows
            if r[io] is not None and r[isk] is not None and r[ia] is not None]
    rng = random.Random(SEED)

    print(f"Loaded {len(rows)} players from {DATA}\n")

    ovr = [r[io] for r in rows]
    sm = [r[isk] for r in rows]
    group_table(sm, ovr, "All players:")
    rho_all, p_all = spearman_test(sm, ovr, rng)

    out = [r for r in rows if not is_gk(r, idx)]
    n_gk = len(rows) - len(out)
    ovr_o = [r[io] for r in out]
    sm_o = [r[isk] for r in out]
    age_o = [r[ia] for r in out]
    group_table(sm_o, ovr_o,
                f"Outfield players only ({len(out)}; {n_gk} goalkeepers removed):")
    rho_out, p_out = spearman_test(sm_o, ovr_o, rng)
    prho = partial_rank_corr(sm_o, ovr_o, age_o)

    print("Spearman rank correlation, Skill moves vs OVR+ "
          f"(permutation test, {PERMUTATIONS} shuffles):")
    print(f"  all players : rho = {rho_all:+.3f}, p = {p_all:.4f}")
    print(f"  outfield    : rho = {rho_out:+.3f}, p = {p_out:.4f}")
    print(f"  outfield, controlling for age: partial rho = {prho:+.3f}\n")

    yes = rho_out >= MIN_RHO and p_out < ALPHA and prho > 0
    if yes:
        print("Answer: YES - players with more skill moves tend to have higher "
              "ratings, even after removing goalkeepers and accounting for age.")
        print("Note: this is an association, not proof that tricks cause a "
              "higher rating.")
    else:
        print("Answer: NO - once goalkeepers are removed (and age considered), "
              "there is no clear, significant link between skill moves and rating.")
    print()
    print(json.dumps({"verdict": "yes" if yes else "no"}))


if __name__ == "__main__":
    main()
