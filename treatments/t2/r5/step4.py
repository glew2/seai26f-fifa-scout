"""Step 4: flag streaming scouting reports worth a closer look (high OVR+, young Age-), one at a time."""
import json, os
from oracle import label, spent
from step1 import load, ridge, features, zs
from step2 import train_ovr_model, predict

STREAM_PATH = os.path.join("..", "..", "..", "data", "stream_reports.csv")
TOP_SHARE = 0.10  # flag reports that would rank in the pool's top 10% on the trade-off score


def train_models(rows):
    # Reuse step 2's 50 labels; re-asking the same rows for Age- is free.
    w_ovr, picks, _ = train_ovr_model(rows)
    w_age = ridge([features(rows[i]) for i in picks], [label(i)["Age-"] for i in picks])
    age = lambda r: sum(a * b for a, b in zip(w_age, features(r)))
    return (lambda r: predict(w_ovr, r)), age


if __name__ == "__main__":
    rows = load()
    ovr, age = train_models(rows)

    # Fix the scale and the bar from the labelled pool only, before the stream starts.
    po, pa = [ovr(r) for r in rows], [age(r) for r in rows]
    mo, ma = sum(po) / len(po), sum(pa) / len(pa)
    so = (sum((v - mo) ** 2 for v in po) / len(po)) ** 0.5 or 1.0
    sa = (sum((v - ma) ** 2 for v in pa) / len(pa)) ** 0.5 or 1.0
    score = lambda o, a: (o - mo) / so - 0.7 * (a - ma) / sa
    pool = sorted((z - 0.7 * w for z, w in zip(zs(po), zs(pa))), reverse=True)
    bar = pool[int(TOP_SHARE * len(pool)) - 1]

    print(f"Labelled {spent()} players. Flag bar (pool top {TOP_SHARE:.0%}): {bar:.2f}")
    print(f"{'row':>5} {'pred OVR':>9} {'pred Age':>9} {'score':>7} decision")
    flagged = []
    for i, r in enumerate(load(STREAM_PATH)):  # one report at a time, in file order
        o, a = ovr(r), age(r)
        s = score(o, a)
        if s >= bar:
            flagged.append(i)
            print(f"{i:>5} {o:>9.1f} {a:>9.1f} {s:>7.2f} LOOK CLOSER")
    print(f"Flagged {len(flagged)} reports.")
    print(json.dumps({"flagged": flagged}))
