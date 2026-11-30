"""Step 4: as each new report arrives, say if the player deserves a closer look.

"Worth a closer look" uses step 1's idea of unusually good and young:
score = OVR - AGE_WEIGHT x Age. New reports hide both, so both are guessed from
the free stats by models trained on at most 50 labels bought from scout1000.csv.
The bar is set from the 1,000 known players BEFORE any report is read: a report
is flagged if its guessed score would put it in their top TOP_SHARE. Each
decision is made on arrival and is never revised.
"""
import csv
import json
import math
import statistics

from oracle import label, BudgetSpent
from step1 import AGE_WEIGHT, value
from step2 import (POOL, GK_COLS, read, number, describe, vector, choose, fit,
                   kernel)

STREAM = "../../../data/stream_reports.csv"
BUDGET = 50
VARIED = 35         # labels spread over all kinds of player
BATCH = 5           # then labels on promising players, between refits
TOP_SHARE = 0.10    # share of known players that sets the bar
BEST_MODELS = 5


def train(items, ids, ys):
    """Fit kernel ridge models; keep those with the least leave-one-out error."""
    models = []
    for weight in (0.0, 0.7, 1.5, 3.0):
        xs = [vector(items[i], weight) for i in ids]
        for rbf in (0.0, 0.3, 1.0):
            for lam in (0.03, 0.1, 0.3, 1.0, 3.0):
                loo, alpha, mean = fit(xs, ys, rbf, lam)
                error = statistics.fmean(e * e for e in loo)
                models.append((error, weight, rbf, xs, alpha, mean, loo))
    models.sort(key=lambda m: m[0])
    return models[:BEST_MODELS]


def predict(models, item):
    """Return (average guess, disagreement between the models)."""
    guesses = []
    for _, weight, rbf, xs, alpha, mean, _ in models:
        x = vector(item, weight)
        guesses.append(mean + sum(a * (kernel(x, t, rbf) + 10.0)
                                  for a, t in zip(alpha, xs)))
    return statistics.fmean(guesses), statistics.pstdev(guesses)


def buy(i, known):
    try:
        known[i] = label(i)
        return True
    except BudgetSpent:
        return False


def train_both(items, known):
    ids = list(known)
    return (train(items, ids, [known[i]["OVR+"] for i in ids]),
            train(items, ids, [known[i]["Age-"] for i in ids]))


def collect_labels(items):
    known = {}
    budget = min(BUDGET, len(items))
    for i in choose([vector(it, 1.0) for it in items], min(VARIED, budget)):
        if not buy(i, known):
            return known
    while 5 <= len(known) < budget:
        ovr_models, age_models = train_both(items, known)
        hope = {}
        for i, item in enumerate(items):
            if i not in known:
                ovr, ovr_sd = predict(ovr_models, item)
                age, age_sd = predict(age_models, item)
                hope[i] = ovr - AGE_WEIGHT * age + math.hypot(ovr_sd, AGE_WEIGHT * age_sd)
        for i in sorted(hope, key=hope.get, reverse=True)[:min(BATCH, budget - len(known))]:
            if not buy(i, known):
                return known
    return known


def main():
    pool = read(POOL)
    names = [n for n in pool[0] if not n.endswith(("+", "-")) and n not in GK_COLS]
    means, sds = {}, {}
    for n in names + GK_COLS:
        values = [v for v in (number(r[n]) for r in pool) if v is not None]
        means[n] = statistics.fmean(values)
        sds[n] = statistics.pstdev(values) or 1.0
    items = describe(pool, names, means, sds)

    known = collect_labels(items)
    if len(known) < 5:
        print("Too few labels to judge anyone, so no report is flagged.")
        print(json.dumps({"flagged": []}))
        return
    ovr_models, age_models = train_both(items, known)

    def judge(item):
        ovr = min(99.0, max(40.0, predict(ovr_models, item)[0]))
        age = min(45.0, max(15.0, predict(age_models, item)[0]))
        return ovr, age, ovr - AGE_WEIGHT * age

    # The bar comes from guesses on known players, so like is compared with like.
    pool_scores = sorted((judge(item)[2] for item in items), reverse=True)
    bar = pool_scores[max(0, int(TOP_SHARE * len(pool_scores)) - 1)]

    ids = list(known)
    errors = []
    for k in range(len(ids)):
        ovr_error = statistics.fmean(m[6][k] for m in ovr_models)
        age_error = statistics.fmean(m[6][k] for m in age_models)
        errors.append(abs(ovr_error - AGE_WEIGHT * age_error))
    average = statistics.fmean(value(known[i]) for i in ids)
    baseline = statistics.fmean(abs(value(known[i]) - average) for i in ids)
    margin = statistics.fmean(errors)

    print(f"Bought {len(known)} labels. Score = OVR - {AGE_WEIGHT} x Age (both guessed).")
    print(f"Flag a report if its score is at least {bar:.1f} "
          f"(top {TOP_SHARE:.0%} of known players).")
    print(f"Typical score error (leave-one-out): {margin:.1f} points; "
          f"guessing the average: {baseline:.1f}.")
    print("That error is only a guide: the labelled players were not picked at random.")
    print("'close' marks calls within one typical error of the bar.\n")
    print(f"{'row':>4} {'OVR~':>5} {'Age~':>5} {'score':>6}  decision")

    flagged = []
    total = 0
    with open(STREAM, newline="", encoding="utf-8-sig") as f:
        for row_number, row in enumerate(csv.DictReader(f)):
            ovr, age, score = judge(describe([row], names, means, sds)[0])
            decision = "LOOK" if score >= bar else "pass"
            if score >= bar:
                flagged.append(row_number)
            note = " (close)" if abs(score - bar) < margin else ""
            print(f"{row_number:>4} {ovr:>5.1f} {age:>5.1f} {score:>6.1f}  "
                  f"{decision}{note}", flush=True)
            total += 1

    print(f"\nFlagged {len(flagged)} of {total} reports for a closer look.")
    print(json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
