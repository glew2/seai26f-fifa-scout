"""Step 4: as each new report arrives, say whether it merits a closer look.

"Worth a closer look" means the player's guessed OVR and age together are as
good as those of the top 15% of the scouting file: high rating AND young.

1. Buy 50 labels from scout1000.csv: 30 random players to learn from, then 20
   of the most promising ones to sharpen the model where it matters.
2. Fit one model for OVR (from step2) and one for age.
3. Fix the cut-off using scout1000.csv only, before any new report is read.
4. Read the new reports one at a time and decide each immediately. A decision
   never depends on later reports and is never revised.
"""
import csv
import json
import math
import random

from oracle import label, spent, BudgetSpent
from step1 import solve
from step2 import TRAIN, load, number, features as ovr_features, fit, predict, loo_error

STREAM = "../../../data/stream_reports.csv"
BUDGET = 50
N_RANDOM = 30
BATCH = 5
TOP_SHARE = 0.15
PENALTIES = [3.0, 10.0, 30.0, 100.0]
SEED = 4


def raw_age_features(player, names):
    skills = sorted((player[n] for n in names
                     if n not in ("Weak foot", "Skill moves")), reverse=True)
    gk = [player[n] for n in names if n.startswith("GK ")]
    return [player[n] for n in names] + [
        sum(skills[:5]) / 5, sum(skills[:12]) / 12,
        sum(skills) / len(skills), sum(gk) / max(1, len(gk))]


def make_scaler(pool, names):
    """Standardize using the scouting file only, never the new reports."""
    stats = []
    for col in zip(*(raw_age_features(p, names) for p in pool)):
        mean = sum(col) / len(col)
        sd = math.sqrt(sum((v - mean) ** 2 for v in col) / len(col)) or 1.0
        stats.append((mean, sd))
    return lambda p: [(v - m) / s
                      for v, (m, s) in zip(raw_age_features(p, names), stats)]


def fit_age(X, y, penalty):
    d = len(X[0])
    x_mean = [sum(col) / len(X) for col in zip(*X)]
    y_mean = sum(y) / len(y)
    Z = [[v - m for v, m in zip(x, x_mean)] for x in X]
    A = [[sum(z[j] * z[k] for z in Z) + (penalty if j == k else 0.0)
          for k in range(d)] for j in range(d)]
    b = [sum(z[j] * (v - y_mean) for z, v in zip(Z, y)) for j in range(d)]
    w = solve(A, b)
    return lambda x: y_mean + sum(wj * (v - m) for wj, v, m in zip(w, x, x_mean))


def age_error(X, y, penalty):
    total = 0.0
    for i in range(len(y)):
        model = fit_age(X[:i] + X[i + 1:], y[:i] + y[i + 1:], penalty)
        total += abs(model(X[i]) - y[i])
    return total / len(y)


def build_model(pool, labels, scale, ovr_penalty, age_penalty):
    """Return guess(player) -> (OVR, age, merit)."""
    ids = list(labels)
    ovrs = [labels[i]["OVR+"] for i in ids]
    ages = [labels[i]["Age-"] for i in ids]
    w = fit([ovr_features(pool[i]) for i in ids], ovrs, ovr_penalty)
    age_model = fit_age([scale(pool[i]) for i in ids], ages, age_penalty)
    o_low, o_span = min(ovrs), (max(ovrs) - min(ovrs)) or 1.0
    a_low, a_span = min(ages), (max(ages) - min(ages)) or 1.0

    def guess(player):
        ovr = min(99.0, max(40.0, predict(w, ovr_features(player))))
        age = min(45.0, max(16.0, age_model(scale(player))))
        # Closeness to the ideal: best rating and youngest age (1 is ideal).
        short = 1.0 - (ovr - o_low) / o_span
        old = (age - a_low) / a_span
        return ovr, age, 1.0 - math.sqrt((max(0.0, short) ** 2 +
                                          max(0.0, old) ** 2) / 2)

    return guess


def buy(i, labels):
    try:
        labels[i] = label(i)
        return True
    except BudgetSpent:
        return False


def main():
    pool = load(TRAIN)
    names = list(pool[0])
    scale = make_scaler(pool, names)

    labels = {}
    for i in random.Random(SEED).sample(range(len(pool)), N_RANDOM):
        if not buy(i, labels):
            break
    if len(labels) < 2:
        raise SystemExit("Not enough labels available.")

    open_budget = True
    while open_budget and len(labels) < BUDGET:
        guess = build_model(pool, labels, scale, 10.0, 30.0)
        ranked = sorted((i for i in range(len(pool)) if i not in labels),
                        key=lambda i: guess(pool[i])[2], reverse=True)
        for i in ranked[:min(BATCH, BUDGET - len(labels))]:
            if not buy(i, labels):
                open_budget = False
                break

    ids = list(labels)
    X_ovr = [ovr_features(pool[i]) for i in ids]
    y_ovr = [labels[i]["OVR+"] for i in ids]
    ovr_errors = {p: loo_error(X_ovr, y_ovr, p) for p in PENALTIES}
    X_age = [scale(pool[i]) for i in ids]
    y_age = [labels[i]["Age-"] for i in ids]
    age_errors = {p: age_error(X_age, y_age, p) for p in PENALTIES}
    ovr_penalty = min(ovr_errors, key=ovr_errors.get)
    age_penalty = min(age_errors, key=age_errors.get)
    guess = build_model(pool, labels, scale, ovr_penalty, age_penalty)

    merits = sorted((guess(p)[2] for p in pool), reverse=True)
    cutoff = merits[max(0, int(TOP_SHARE * len(merits)) - 1)]

    print(f"Learned from {spent()} labelled players.")
    print(f"Closer look = guessed rating and youth together match the top "
          f"{TOP_SHARE:.0%} of the scouting file.")
    print(f"Typical miss (leave-one-out): {ovr_errors[ovr_penalty]:.1f} OVR "
          f"points, {age_errors[age_penalty]:.1f} years of age.")
    print("Age is guessed from stats, so treat flags as leads to check, "
          "not as verdicts.")
    print(f"{'row':>4} {'guessed OVR':>12} {'guessed age':>12} decision",
          flush=True)

    flagged = []
    total = 0
    with open(STREAM, newline="", encoding="utf-8-sig") as f:
        for row, report in enumerate(csv.DictReader(f)):
            player = {n: number(report[n]) for n in names}
            ovr, age, merit = guess(player)
            look = merit >= cutoff
            if look:
                flagged.append(row)
            total += 1
            print(f"{row:>4} {ovr:>12.1f} {age:>12.1f} "
                  f"{'CLOSER LOOK' if look else 'pass'}", flush=True)

    print(f"Flagged {len(flagged)} of {total} new reports.")
    print(json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
