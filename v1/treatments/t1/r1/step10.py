"""Step 10: does our scouting method beat picking players at random?

Our scouting method is the one from step 1:
  * Each player is compared with players of a similar age (within one year;
    the window widens if there are fewer than 15 peers):
        z = (OVR - mean OVR of age peers) / std of age peers
  * Only young players (age <= 23) can be picked. They are ranked by z,
    then by OVR, then by lower age. The top 10 are the picks.

How we test it against random picking (standard library only):
  * Random scout: draws 10 young players (age <= 23) at random. This is
    repeated 20,000 times with a fixed seed, so the result is repeatable.
  * The method's 10 picks and every random set are scored on:
      - mean OVR+ (higher is better),
      - mean age (younger is better),
      - mean age-adjusted z (how far above their age group they are),
      - how many picks are on the OVR-vs-age Pareto front (step 7).
    p-value = share of random sets that do at least as well as the method.
  * Fairness check (the z score is what the method sorts on, so it is
    bound to win on z with the same data):
      - The method's age baseline is learned on the even rows only.
      - It then picks 10 young players from the odd rows.
      - The picks are scored with a baseline learned on the odd rows only.
      - Random scouts pick 10 young players from the odd rows too.
    Because picking and scoring use different players, a win here is not
    built in.
  * Dominance check: how often a random set is at least as good on both
    mean OVR and mean age, and strictly better on one of them.
  * Verdict "yes" when the method beats random at p < 0.05 on mean OVR,
    on all-data z and on the held-out z. Otherwise "no".
  * Rows with a missing OVR+ or Age- are left out. Row numbers count data
    rows from 0.
"""
import csv
import json
import math
import os
import random

DATA = os.path.join("..", "..", "..", "data", "fifa1000.csv")
TARGET = "OVR+"
AGE = "Age-"
YOUNG_MAX_AGE = 23
TOP_N = 10
WINDOW = 1.0
MIN_PEERS = 15
TRIALS = 20000
SEED = 2024
ALPHA = 0.05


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


def peer_stats(age, ref_ages, ref_ovrs):
    w = WINDOW
    peers = [o for a, o in zip(ref_ages, ref_ovrs) if abs(a - age) <= w]
    while len(peers) < MIN_PEERS and w < 10:
        w += 1
        peers = [o for a, o in zip(ref_ages, ref_ovrs) if abs(a - age) <= w]
    if not peers:
        return 0.0, 1.0
    m = sum(peers) / len(peers)
    var = sum((p - m) ** 2 for p in peers) / max(1, len(peers) - 1)
    return m, math.sqrt(var) or 1.0


def z_scores(cands, ref, age, ovr):
    """z for each candidate row, using the rows in ref as age peers."""
    ra = [age[i] for i in ref]
    ro = [ovr[i] for i in ref]
    out = {}
    for i in cands:
        m, s = peer_stats(age[i], ra, ro)
        out[i] = (ovr[i] - m) / s
    return out


def young_pool(cands, age):
    limit = YOUNG_MAX_AGE
    young = [i for i in cands if age[i] <= limit]
    while len(young) < TOP_N and limit < 100:
        limit += 1
        young = [i for i in cands if age[i] <= limit]
    return young, limit


def pick(young, z, ovr, age):
    ranked = sorted(young, key=lambda i: (-z[i], -ovr[i], age[i], i))
    return ranked[:TOP_N]


def pareto_set(ids, age, ovr):
    front = set()
    best_younger = None
    by_age = {}
    for i in ids:
        by_age.setdefault(age[i], []).append(i)
    for a in sorted(by_age):
        top = max(ovr[i] for i in by_age[a])
        if best_younger is None or top > best_younger:
            front.update(i for i in by_age[a] if ovr[i] == top)
            best_younger = top
    return front


def mean(v):
    return sum(v) / len(v) if v else 0.0


def main():
    header, rows = load(DATA)
    idx = {h: j for j, h in enumerate(header)}
    io, ia = idx[TARGET], idx[AGE]
    valid = [i for i, r in enumerate(rows) if r[io] is not None and r[ia] is not None]
    ovr = {i: rows[i][io] for i in valid}
    age = {i: rows[i][ia] for i in valid}

    print(f"Loaded {len(rows)} players from {DATA} ({len(valid)} with OVR and age)")

    # ---- The method on all the data (same as step 1) ----
    z = z_scores(valid, valid, age, ovr)
    young, limit = young_pool(valid, age)
    picks = pick(young, z, ovr, age)
    front = pareto_set(valid, age, ovr)

    print(f"Young pool = age <= {limit}: {len(young)} players")
    print(f"Random scout = {TOP_N} young players drawn at random, "
          f"{TRIALS} times (seed {SEED})\n")

    print("Method picks (step 1 method):")
    print(f"{'row':>5} {'age':>5} {'OVR':>5} {'z':>6}  pareto")
    for i in picks:
        print(f"{i:>5} {age[i]:>5.0f} {ovr[i]:>5.0f} {z[i]:>6.2f}  "
              f"{'yes' if i in front else ''}")
    print()

    def score(ids, zz):
        return (mean([ovr[i] for i in ids]), mean([age[i] for i in ids]),
                mean([zz[i] for i in ids]), sum(1 for i in ids if i in front))

    m_ovr, m_age, m_z, m_front = score(picks, z)

    rng = random.Random(SEED)
    k = min(TOP_N, len(young))
    ge_ovr = le_age = ge_z = ge_front = dom = 0
    r_ovr, r_age, r_z, r_front = [], [], [], []
    for _ in range(TRIALS):
        s = rng.sample(young, k)
        o, a, zz, fr = score(s, z)
        r_ovr.append(o)
        r_age.append(a)
        r_z.append(zz)
        r_front.append(fr)
        ge_ovr += o >= m_ovr - 1e-12
        le_age += a <= m_age + 1e-12
        ge_z += zz >= m_z - 1e-12
        ge_front += fr >= m_front
        if o >= m_ovr and a <= m_age and (o > m_ovr or a < m_age):
            dom += 1
    p = lambda h: (h + 1) / (TRIALS + 1)
    p_ovr, p_age, p_z, p_front = p(ge_ovr), p(le_age), p(ge_z), p(ge_front)

    print("All data: method vs random young players")
    print(f"{'measure':>22} {'method':>8} {'random avg':>11} {'random best':>12} "
          f"{'p-value':>8}")
    print(f"{'mean OVR (higher)':>22} {m_ovr:>8.2f} {mean(r_ovr):>11.2f} "
          f"{max(r_ovr):>12.2f} {p_ovr:>8.4f}")
    print(f"{'mean age (younger)':>22} {m_age:>8.2f} {mean(r_age):>11.2f} "
          f"{min(r_age):>12.2f} {p_age:>8.4f}")
    print(f"{'mean z (higher)':>22} {m_z:>8.2f} {mean(r_z):>11.2f} "
          f"{max(r_z):>12.2f} {p_z:>8.4f}")
    print(f"{'on Pareto front':>22} {m_front:>8d} {mean(r_front):>11.2f} "
          f"{max(r_front):>12d} {p_front:>8.4f}")
    print(f"Random sets that are as good on OVR and as young, and better on "
          f"one: {dom} of {TRIALS} ({dom / TRIALS:.2%})\n")

    # ---- Fairness check: pick with even-row baseline, score on odd rows ----
    even = [i for i in valid if i % 2 == 0]
    odd = [i for i in valid if i % 2 == 1]
    z_pick = z_scores(odd, even, age, ovr)
    z_eval = z_scores(odd, odd, age, ovr)
    young_odd, _ = young_pool(odd, age)
    picks_h = pick(young_odd, z_pick, ovr, age)
    h_z = mean([z_eval[i] for i in picks_h])
    h_ovr = mean([ovr[i] for i in picks_h])
    kh = min(TOP_N, len(young_odd))
    ge_hz = ge_hovr = 0
    rh_z = []
    for _ in range(TRIALS):
        s = rng.sample(young_odd, kh)
        zz = mean([z_eval[i] for i in s])
        oo = mean([ovr[i] for i in s])
        rh_z.append(zz)
        ge_hz += zz >= h_z - 1e-12
        ge_hovr += oo >= h_ovr - 1e-12
    p_hz, p_hovr = p(ge_hz), p(ge_hovr)

    print("Fairness check: baseline learned on even rows, picks and scoring on "
          "odd rows (odd-row baseline)")
    print(f"  method held-out mean z {h_z:.2f} vs random {mean(rh_z):.2f} "
          f"(best random {max(rh_z):.2f}), p = {p_hz:.4f}")
    print(f"  method held-out mean OVR {h_ovr:.2f}, p = {p_hovr:.4f}\n")

    yes = p_ovr < ALPHA and p_z < ALPHA and p_hz < ALPHA
    if yes:
        print("Answer: YES - the method's picks are far better than random young "
              "players. They rate higher for their age, and the win holds when "
              "picking and scoring use different players.")
        if p_age >= ALPHA:
            print("Note: the picks are not younger than a random young player; "
                  "the gain is in quality for their age.")
    else:
        print("Answer: NO - the method's picks are not clearly better than "
              "random young players on every check.")
    print("Random scouting here means choosing among young players only; "
          "the comparison is about this data, not future careers.")
    print()
    print(json.dumps({"verdict": "yes" if yes else "no", "picks": picks}))


if __name__ == "__main__":
    main()
