"""Step 10: does our scouting method beat picking players at random? (labels <= 50)

Spend 35 labels on step 1's model-guided search and keep its top 10 picks.
Spend the other 15 labels on a random sample of the pool, which shows what random picking gets.
Score everyone with step 1's young-talent score, on the random sample's scale.
Then run a one-sided permutation test: are the method's picks better than the random players?"""
import json, random
from oracle import label, spent
from step1 import load, zstats, young_talent_score, find_young_talent

METHOD_BUDGET, RANDOM_N, PERM = 35, 15, 5000

if __name__ == "__main__":
    head, feats, X = load()
    picks, labels = find_young_talent(X, budget=METHOD_BUDGET)
    rng = random.Random(0)
    rand_rows = rng.sample(range(len(X)), RANDOM_N)
    rlab = {i: label(i) for i in rand_rows}

    oms = zstats([rlab[i]["OVR+"] for i in rand_rows])
    ams = zstats([rlab[i]["Age-"] for i in rand_rows])
    sc = lambda d: young_talent_score(d["OVR+"], d["Age-"], oms, ams)
    a = [sc(labels[i]) for i in picks]
    b = [sc(rlab[i]) for i in rand_rows]
    diff = sum(a) / len(a) - sum(b) / len(b)

    pool, hits = a + b, 0
    for _ in range(PERM):
        rng.shuffle(pool)
        if sum(pool[:len(a)]) / len(a) - sum(pool[len(a):]) / len(b) >= diff:
            hits += 1
    pval = (hits + 1) / (PERM + 1)
    yes = diff > 0 and pval < 0.05

    def show(name, rows, lab):
        print(name)
        print(f"{'row':>5} {'OVR':>6} {'Age':>5} {'score':>6}")
        for i in rows:
            print(f"{i:>5} {lab[i]['OVR+']:>6.1f} {lab[i]['Age-']:>5.1f} {sc(lab[i]):>6.2f}")

    print(f"Labelled {spent()} players ({METHOD_BUDGET} for the method, {RANDOM_N} random).")
    show("Method's top 10 picks:", picks, labels)
    show("Random players:", rand_rows, rlab)
    print(f"Mean young-talent score: method {sum(a) / len(a):.2f} vs random {sum(b) / len(b):.2f} "
          f"(diff {diff:.2f}, one-sided permutation p = {pval:.4f})")
    print("Answer:", "yes, the scouting method beats random picking." if yes
          else "no clear evidence the method beats random picking.")
    print(json.dumps({"verdict": "yes" if yes else "no", "picks": picks}))
