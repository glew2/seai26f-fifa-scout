"""Step 7: the best trade-offs between how good a player is and how young he is.

A player is on the trade-off list (the Pareto front) if no other player is at
least as highly rated AND at least as young, while being better on one of the
two. No exchange rate between rating points and years is needed.

1. Buy 20 labels spread over all kinds of player.
2. Refit models of OVR and age, then buy the players most likely to push the
   front outwards. Repeat until 50 labels are bought.
3. Build the front from bought labels only, so every number on it is a fact.
"""
import json
import math
import operator
import statistics

from oracle import label, BudgetSpent
from step2 import POOL, GK_COLS, read, number, describe, vector, choose
from step4 import train

BUDGET = 50
VARIED = 20          # labels spread over all kinds of player
BATCH = 4            # labels bought between model refits
FLOOR = 45.0         # a rating below this adds nothing to the front
AGES = range(15, 46)


def load_items():
    rows = read(POOL)
    names = [n for n in rows[0] if not n.endswith(("+", "-")) and n not in GK_COLS]
    means, sds = {}, {}
    for n in names + GK_COLS:
        values = [v for v in (number(r[n]) for r in rows) if v is not None]
        means[n] = statistics.fmean(values)
        sds[n] = statistics.pstdev(values) or 1.0
    return describe(rows, names, means, sds)


def buy(i, known):
    try:
        known[i] = label(i)
        return True
    except BudgetSpent:
        return False


class Guesser:
    """Predicts every player, remembering kernel values between refits."""

    def __init__(self, items):
        self.items = items
        self.vectors = {}
        self.columns = {}

    def column(self, weight, rbf, j):
        """Kernel (as in step 2, plus its constant) of all players with player j."""
        if weight not in self.vectors:
            self.vectors[weight] = [vector(it, weight) for it in self.items]
        if (weight, j) not in self.columns:
            xs = self.vectors[weight]
            t = xs[j]
            self.columns[weight, j] = [
                (sum(map(operator.mul, x, t)), math.exp(-math.dist(x, t) ** 2 / 8.0))
                for x in xs]
        return [dot + rbf * near + 10.0 for dot, near in self.columns[weight, j]]

    def predict(self, ids, ys):
        """Return (guess, uncertainty) for every player."""
        models = train(self.items, ids, ys)
        runs = []
        for _, weight, rbf, _, alpha, mean, _ in models:
            cols = [self.column(weight, rbf, j) for j in ids]
            runs.append([mean + sum(map(operator.mul, alpha, row))
                         for row in zip(*cols)])
        # Typical leave-one-out miss of the averaged models.
        miss = math.sqrt(statistics.fmean(
            statistics.fmean(m[6][k] for m in models) ** 2 for k in range(len(ids))))
        return [(statistics.fmean(g), max(0.5, math.hypot(statistics.pstdev(g), miss)))
                for g in zip(*runs)]


def phi_cdf(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def expected_excess(mu, sd, bar):
    """Average amount by which a normal(mu, sd) guess exceeds the bar."""
    z = (mu - bar) / sd
    return (mu - bar) * phi_cdf(z) + sd * math.exp(-z * z / 2) / math.sqrt(2 * math.pi)


def pick_batch(known, ovr, age, size):
    """Players with the largest expected growth of the area under the front."""
    best = {a: max([FLOOR] + [g["OVR+"] for g in known.values() if g["Age-"] <= a])
            for a in AGES}
    chosen = []
    while len(chosen) < size:
        top, top_gain = None, -1.0
        for i in range(len(ovr)):
            if i in known or i in chosen:
                continue
            (o, o_sd), (g, g_sd) = ovr[i], age[i]
            gain = sum(phi_cdf((a + 0.5 - g) / g_sd) * expected_excess(o, o_sd, best[a])
                       for a in AGES)
            if gain > top_gain:
                top, top_gain = i, gain
        if top is None:
            break
        chosen.append(top)
        # Assume this pick comes out as guessed, so the next one looks elsewhere.
        for a in AGES:
            if a >= round(age[top][0]):
                best[a] = max(best[a], ovr[top][0])
    return chosen


def search(items):
    known = {}
    budget = min(BUDGET, len(items))
    for i in choose([vector(it, 1.0) for it in items], min(VARIED, budget)):
        if not buy(i, known):
            return known
    guesser = Guesser(items)
    while 5 <= len(known) < budget:
        ids = list(known)
        ovr = guesser.predict(ids, [known[i]["OVR+"] for i in ids])
        age = guesser.predict(ids, [known[i]["Age-"] for i in ids])
        for i in pick_batch(known, ovr, age, min(BATCH, budget - len(known))):
            if not buy(i, known):
                return known
    return known


def dominates(a, b):
    return (a["OVR+"] >= b["OVR+"] and a["Age-"] <= b["Age-"]
            and (a["OVR+"] > b["OVR+"] or a["Age-"] < b["Age-"]))


def pareto_front(known):
    """Labelled players that no other labelled player beats; youngest first."""
    front = [i for i in known
             if not any(dominates(known[j], known[i]) for j in known)]
    return sorted(front, key=lambda i: (known[i]["Age-"], known[i]["OVR+"], i))


def main():
    items = load_items()
    known = search(items)
    if not known:
        print("No labels could be bought, so there is no trade-off list.")
        print(json.dumps({"front": []}))
        return
    front = pareto_front(known)

    print("Ask: the best trade-offs between how good a player is and how young he is.\n")
    print(f"Bought {len(known)} labels out of {len(items)} players.")
    print("On this list, no other labelled player is both at least as good and at")
    print("least as young (and better on one of the two). Youngest first.\n")
    print(f"{'row':>4} {'Age':>4} {'OVR':>5}  compared with the line above")
    before = None
    for i in front:
        age, ovr = known[i]["Age-"], known[i]["OVR+"]
        if before is None:
            note = "youngest option"
        else:
            years = age - before["Age-"]
            points = ovr - before["OVR+"]
            if years:
                note = (f"{points:+.0f} OVR for {years:.0f} more year(s) "
                        f"({points / years:.1f} per year)")
            else:
                note = "same age and rating"
        print(f"{i:>4} {age:>4.0f} {ovr:>5.0f}  {note}")
        before = known[i]

    print("\nHow to use it: start at the top and move down only while the extra rating")
    print("is worth the extra years to you. None of these is best for every purpose.")
    print("Caution: ratings and ages here are real, but this is the best list among")
    print("the labelled players only. Some unlabelled players may beat these.")
    print(json.dumps({"front": front}))


if __name__ == "__main__":
    main()
