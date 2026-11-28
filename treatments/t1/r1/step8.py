"""Step 8: which one stat should each youngster work on to raise his rating most?

"This youngster" = scout1000 rows 8, 263, 311, 398, 433, 443, 466, 477, 501, 899.

Approach (standard library only):
  1. Read the free columns for all 1,000 players. Build FIFA-style position
     ratings (ST, winger, CAM, CM, CDM, full-back, CB, GK). Each one is a
     weighted average of detailed stats. Goalkeepers are detected with the
     same rule as in the earlier steps.
  2. Spend the 50-label budget:
       - first the 10 youngsters, so we know their true OVR;
       - then 40 players spread evenly over the proxy range, with
         goalkeepers and outfielders sampled separately.
  3. Calibrate: fit OVR = a + b * (position rating) on the labelled players,
     separately for outfielders and keepers when there are enough keepers.
     Leave-one-out error is reported as a check.
  4. Work out each youngster's position. Take the positions whose rating is
     close to his best, and pick the one whose calibrated rating is closest
     to his true OVR.
  5. For every detailed stat in that position's formula, simulate a
     realistic improvement of +STEP points (capped at 99). The gain is
       b * weight_share * (points he can actually add).
     The stat with the largest expected OVR gain is the advice. Stats he has
     already maxed out gain nothing, so headroom is taken into account.
     Summary columns (PAC, SHO, ...), weak foot and skill moves are not
     trainable stats, so they are left out.
"""
import csv
import json
import math
import os

from oracle import label, spent, BudgetSpent

DATA = os.path.join("..", "..", "..", "data", "scout1000.csv")
BUDGET = 50
YOUNG = [8, 263, 311, 398, 433, 443, 466, 477, 501, 899]
STEP = 5.0
CAP = 99.0
NEAR = 3.0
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
NOT_TRAINABLE = {"PAC", "SHO", "PAS", "DRI", "DEF", "PHY",
                 "Weak foot", "Skill moves"}


def wavg(p, w):
    return sum(p[k] * v for k, v in w.items()) / sum(w.values())


def describe(p):
    ratings = {name: wavg(p, w) for name, w in POS.items()}
    out_best = max(ratings.values())
    gk_rating = wavg(p, GKW)
    integer_gk = all(abs(p[c] - round(p[c])) < 1e-9 for c in GK)
    is_gk = integer_gk and gk_rating > out_best
    if is_gk:
        ratings = {"GK": gk_rating}
    best = max(ratings.values())
    return best, is_gk, ratings


info = [describe(p) for p in players]
prox = [d[0] for d in info]
gkflag = [d[1] for d in info]

# ---- 1. labelling ----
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


for i in YOUNG:
    buy(i)


def spread(idx, k):
    if k <= 0 or not idx:
        return []
    if k >= len(idx):
        return list(idx)
    if k == 1:
        return [idx[len(idx) // 2]]
    return [idx[round(j * (len(idx) - 1) / (k - 1))] for j in range(k)]


left = BUDGET - spent()
gk_idx = sorted([i for i in range(N) if gkflag[i] and i not in labels],
                key=lambda i: prox[i])
of_idx = sorted([i for i in range(N) if not gkflag[i] and i not in labels],
                key=lambda i: prox[i])
n_gk = min(len(gk_idx), max(4 if gk_idx else 0, round(left * len(gk_idx) / N)))
for i in spread(of_idx, left - n_gk) + spread(gk_idx, n_gk):
    buy(i)
for i in sorted(range(N), key=lambda i: -prox[i]):  # top up if room left
    if spent() >= BUDGET:
        break
    buy(i)
print(f"Labelled {spent()} players "
      f"({sum(1 for i in labels if gkflag[i])} goalkeepers)")


# ---- 2. calibration OVR = a + b * best rating ----
def linfit(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    b = sxy / sxx if sxx > 0 else 1.0
    return my - b * mx, b


def calib(ids):
    xs = [prox[i] for i in ids]
    ys = [labels[i]["OVR+"] for i in ids]
    a, b = linfit(xs, ys)
    err = 0.0
    for k in range(len(ids)):
        a2, b2 = linfit(xs[:k] + xs[k + 1:], ys[:k] + ys[k + 1:])
        err += (a2 + b2 * xs[k] - ys[k]) ** 2
    return a, b, math.sqrt(err / len(ids))


of_lab = [i for i in labels if not gkflag[i]]
gk_lab = [i for i in labels if gkflag[i]]
a_of, b_of, r_of = calib(of_lab)
print(f"Outfield calibration: OVR = {a_of:.2f} + {b_of:.3f} * rating "
      f"(LOO RMSE {r_of:.2f}, n={len(of_lab)})")
if len(gk_lab) >= 4:
    a_gk, b_gk, r_gk = calib(gk_lab)
    print(f"Keeper calibration:   OVR = {a_gk:.2f} + {b_gk:.3f} * rating "
          f"(LOO RMSE {r_gk:.2f}, n={len(gk_lab)})")
else:
    a_gk, b_gk = a_of, b_of
    print("Too few labelled keepers; keepers use the outfield calibration.")

# ---- 3. advice per youngster ----
advice = {}
for i in YOUNG:
    p = players[i]
    _, is_gk, ratings = info[i]
    a, b = (a_gk, b_gk) if is_gk else (a_of, b_of)
    true_ovr = labels[i]["OVR+"] if i in labels else None
    best = max(ratings.values())
    near = [k for k, v in ratings.items() if v >= best - NEAR]
    if true_ovr is not None:
        pos = min(near, key=lambda k: (abs(a + b * ratings[k] - true_ovr),
                                       -ratings[k]))
    else:
        pos = max(ratings, key=ratings.get)
    w = GKW if pos == "GK" else POS[pos]
    tot = sum(w.values())
    gains = []
    for c, wt in w.items():
        if c in NOT_TRAINABLE:
            continue
        room = max(0.0, min(STEP, CAP - p[c]))
        gains.append((b * wt / tot * room, wt, c, p[c]))
    gains.sort(key=lambda g: (-g[0], -g[1], g[3]))
    advice[str(i)] = gains[0][2]

    age_txt = f"{labels[i]['Age-']:.0f}" if i in labels else "?"
    ovr_txt = f"{true_ovr:.0f}" if true_ovr is not None else "?"
    print(f"\nRow {i}: OVR {ovr_txt}, age {age_txt}, role {pos} "
          f"(rating {ratings[pos]:.1f}, calibrated {a + b * ratings[pos]:.1f})")
    print(f"  {'stat':<18} {'now':>5} {'+OVR for +' + str(int(STEP)):>12}")
    for g, _, c, v in gains[:3]:
        print(f"  {c:<18} {v:>5.0f} {g:>12.2f}")
    print(f"  -> work on {gains[0][2]}")

print("\nNote: gains are estimates from the position formula, calibrated on "
      "the labelled players; they show where extra training points count "
      "most, not a guarantee.")
print(json.dumps({"advice": advice}))
