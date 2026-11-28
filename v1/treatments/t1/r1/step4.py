"""Step 4: real-time screening of incoming scouting reports.

The scout wants an immediate yes/no on each new report, as it arrives.

Method (standard library only, same idea as step 1):
  * Reference pool = all players in fifa1000.csv plus every stream report
    already processed. No report after the current one is ever used.
  * When report k arrives, it is compared with reference players of a similar
    age (within one year; the window widens if fewer than 15 peers):
        z = (OVR - mean OVR of age peers) / std of age peers
  * The report is flagged ("worth a closer look") when the player is young
    (age <= 23) and either
      - z >= 1.0 (clearly above what players of his age usually rate), or
      - no player in the reference pool is both at least as young and at
        least as good, with one of them strictly (a new OVR-vs-age Pareto point).
  * The report then joins the reference pool for later decisions.
  * If OVR+ is missing, it is estimated from the mean of the six face stats
    (simple linear fit on fifa1000.csv). Reports without age (or without any
    way to estimate OVR) cannot be judged and are not flagged.
"""
import csv
import json
import math
import os

DATA = os.path.join("..", "..", "..", "data", "fifa1000.csv")
STREAM = os.path.join("..", "..", "..", "data", "stream_reports.csv")
YOUNG_MAX_AGE = 23
Z_MIN = 1.0
WINDOW = 1.0
MIN_PEERS = 15
FACE = ["PAC", "SHO", "PAS", "DRI", "DEF", "PHY"]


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


def get(r, idx, name):
    j = idx.get(name)
    if j is None or j >= len(r):
        return None
    return r[j]


def face_mean(r, idx):
    vals = [get(r, idx, c) for c in FACE]
    vals = [v for v in vals if v is not None]
    return sum(vals) / len(vals) if vals else None


def fit_line(xs, ys):
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx if sxx else 0.0
    return my - b * mx, b


def peer_stats(age, ages, ovrs):
    w = WINDOW
    peers = [o for a, o in zip(ages, ovrs) if abs(a - age) <= w]
    while len(peers) < MIN_PEERS and w < 10:
        w += 1
        peers = [o for a, o in zip(ages, ovrs) if abs(a - age) <= w]
    if not peers:
        return None, 1.0
    m = sum(peers) / len(peers)
    var = sum((p - m) ** 2 for p in peers) / max(1, len(peers) - 1)
    return m, math.sqrt(var) or 1.0


def dominated(age, ovr, ages, ovrs):
    for a, o in zip(ages, ovrs):
        if a <= age and o >= ovr and (a < age or o > ovr):
            return True
    return False


def main():
    header, rows = load(DATA)
    idx = {h: j for j, h in enumerate(header)}
    ages, ovrs = [], []
    fx, fy = [], []
    for r in rows:
        o, a = get(r, idx, "OVR+"), get(r, idx, "Age-")
        if o is not None and a is not None:
            ages.append(a)
            ovrs.append(o)
        fm = face_mean(r, idx)
        if o is not None and fm is not None:
            fx.append(fm)
            fy.append(o)
    c0, c1 = fit_line(fx, fy) if fx else (0.0, 0.0)

    sh, srows = load(STREAM)
    sidx = {h: j for j, h in enumerate(sh)}

    print(f"Reference: {len(ovrs)} players from {DATA}")
    print(f"Streaming {len(srows)} reports from {STREAM} (one at a time)")
    print(f"Flag rule: age <= {YOUNG_MAX_AGE} and (age-adjusted z >= {Z_MIN} "
          f"or new OVR-vs-age Pareto point)\n")
    print(f"{'row':>5} {'age':>5} {'OVR':>6} {'age-avg':>8} {'z':>6}  decision")

    flagged = []
    for k, r in enumerate(srows):
        age = get(r, sidx, "Age-")
        ovr = get(r, sidx, "OVR+")
        est = False
        if ovr is None:
            fm = face_mean(r, sidx)
            if fm is not None and fx:
                ovr = c0 + c1 * fm
                est = True
        if age is None or ovr is None:
            continue  # cannot judge; not added to the pool either

        m, s = peer_stats(age, ages, ovrs)
        z = (ovr - m) / s if m is not None else 0.0
        young = age <= YOUNG_MAX_AGE
        front = not dominated(age, ovr, ages, ovrs)
        flag = young and (z >= Z_MIN or front)
        if flag:
            flagged.append(k)
            why = []
            if z >= Z_MIN:
                why.append(f"z>={Z_MIN:g}")
            if front:
                why.append("pareto")
            print(f"{k:>5} {age:>5.0f} {ovr:>6.1f}{'*' if est else ' '}"
                  f"{(m if m is not None else 0):>7.1f} {z:>6.2f}  "
                  f"LOOK ({', '.join(why)})")

        ages.append(age)
        ovrs.append(ovr)

    print(f"\n{len(flagged)} of {len(srows)} reports flagged for a closer look "
          f"(* = OVR estimated from face stats).")
    print()
    print(json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
