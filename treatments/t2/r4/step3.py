"""Step 3: do players with more skill moves really have higher OVR+? (labels <= 50)"""
import csv, json, random
from oracle import label, spent
from step1 import DATA, BUDGET, load

if __name__ == "__main__":
    head, feats, X = load()
    with open(DATA, newline="") as f:
        raw = list(csv.DictReader(f))
    sm = [float(r["Skill moves"]) for r in raw]

    # stratified sample: spread the budget evenly over skill-move levels
    rng = random.Random(0)
    levels = sorted(set(sm))
    groups = {v: [i for i in range(len(sm)) if sm[i] == v] for v in levels}
    for g in groups.values():
        rng.shuffle(g)
    rows, k = [], 0
    while len(rows) < BUDGET and any(k < len(g) for g in groups.values()):
        for v in levels:
            if k < len(groups[v]) and len(rows) < BUDGET:
                rows.append(groups[v][k])
        k += 1
    ovr = [label(i)["OVR+"] for i in rows]
    s = [sm[i] for i in rows]

    def corr(a, b):
        ma, mb = sum(a) / len(a), sum(b) / len(b)
        num = sum((x - ma) * (y - mb) for x, y in zip(a, b))
        da = sum((x - ma) ** 2 for x in a) ** 0.5
        db = sum((y - mb) ** 2 for y in b) ** 0.5
        return num / (da * db) if da and db else 0.0

    r = corr(s, ovr)
    # one-sided permutation test for a positive association
    perm, hits = 5000, 0
    ys = ovr[:]
    for _ in range(perm):
        rng.shuffle(ys)
        if corr(s, ys) >= r:
            hits += 1
    p = (hits + 1) / (perm + 1)

    print(f"Labelled {spent()} players, stratified by skill moves.")
    print(f"{'skill':>5} {'n':>3} {'mean OVR':>9}")
    for v in levels:
        vals = [o for o, x in zip(ovr, s) if x == v]
        if vals:
            print(f"{v:>5.0f} {len(vals):>3} {sum(vals) / len(vals):>9.2f}")
    print(f"Pearson r(skill moves, OVR) = {r:.3f}, one-sided permutation p = {p:.4f}")
    yes = r > 0 and p < 0.05
    print("Answer:", "yes, more skill moves go with higher ratings." if yes
          else "no clear evidence that more skill moves mean higher ratings.")
    print(json.dumps({"verdict": "yes" if yes else "no"}))
