"""Step 8: which one stat should each youngster train to raise his rating the most?"""
import json

from oracle import label, spent
from step1 import load, features, standardize, ridge_fit, BUDGET
from step2 import loo_error
from step4 import mean_sd, LAMS

YOUNGSTERS = [8, 263, 311, 398, 433, 443, 466, 477, 501, 899]
STEP = 10      # points of training on one stat (capped at 99)
NEIGH = 25     # labelled players most similar to the youngster used for his local model


def stat_advice():
    head, data = load()
    Fp = standardize([features(r) for r in data])

    # Label a spread of players along overall skill (as in steps 2, 4, 5 and 6)
    order = sorted(range(len(data)), key=lambda i: Fp[i][0] + Fp[i][1])
    step = len(order) / BUDGET
    ids = sorted({order[int(step * (j + 0.5))] for j in range(BUDGET)})
    ovr = {i: label(i)["OVR+"] for i in ids}

    # Every free column, standardized, so the model can say which single stat matters
    cols = [h for h in head if h[-1] not in "+-"]
    stats = [mean_sd([r[c] for r in data if r[c] is not None]) for c in cols]
    Z = [[((r[c] if r[c] is not None else m) - m) / sd for c, (m, sd) in zip(cols, stats)]
         for r in data]

    lam = min(LAMS + (30.0, 100.0),
              key=lambda l: loo_error([Z[i] for i in ids], [ovr[i] for i in ids], l))

    advice, details = {}, {}
    for i in YOUNGSTERS:
        # Local model on similar labelled players: what drives OVR depends on the role
        near = sorted(ids, key=lambda j: sum((a - b) ** 2 for a, b in zip(Z[i], Z[j])))[:NEIGH]
        f = ridge_fit([Z[j] for j in near], [ovr[j] for j in near], lam)
        base = f(Z[i])
        best = None
        for k, (c, (m, sd)) in enumerate(zip(cols, stats)):
            raw = data[i][c] if data[i][c] is not None else m
            room = min(STEP, 99 - raw) if c not in ("Weak foot", "Skill moves") \
                else min(1, 5 - raw)
            if room <= 0:
                continue
            z2 = Z[i][:]
            z2[k] += room / sd
            gain = f(z2) - base
            if best is None or gain > best[0]:
                best = (gain, c, raw, room)
        advice[str(i)] = best[1]
        details[i] = (base, *best)
    return advice, details, lam


if __name__ == "__main__":
    advice, details, lam = stat_advice()
    print(f"Labelled {spent()} players (spread over skill level); ridge lambda={lam}")
    print(f"Local model per youngster ({NEIGH} most similar labelled players); "
          f"train one stat by up to {STEP} points (1 star for weak foot / skill moves).")
    print(f"{'row':>5} {'pred OVR':>9} {'stat':>20} {'now':>5} {'+':>4} {'OVR gain':>9}")
    for i, (base, gain, c, raw, room) in details.items():
        print(f"{i:>5} {base:>9.1f} {c:>20} {raw:>5.0f} {room:>4.0f} {gain:>9.2f}")
    print(json.dumps({"advice": advice}))
