"""Step 4: flag streaming scouting reports worth a closer look (good AND young), one at a time."""
import json
import os
import statistics

from step1 import load, buy, youth_hint
from step2 import feats, spread, fit

STREAM = os.path.join("..", "..", "..", "data", "stream_reports.csv")
TOP = 0.10  # flag reports scoring like the top 10% of the scout1000 pool


def age_feats(r):
    return feats(r) + [youth_hint(r)] + [r[c] for c in
                                         ("Acceleration", "Sprint Speed", "Stamina", "Strength")]


def main():
    rows = load()
    labels = buy(spread(rows))
    ids = list(labels)
    ovr_model = fit([feats(rows[i]) for i in ids], [labels[i]["OVR+"] for i in ids])
    age_model = fit([age_feats(rows[i]) for i in ids], [labels[i]["Age-"] for i in ids])

    # Fix the yardstick from the 1,000-player pool only (free columns), before the stream starts.
    po = [ovr_model(feats(r)) for r in rows]
    pa = [age_model(age_feats(r)) for r in rows]
    mo, so = statistics.mean(po), statistics.pstdev(po) or 1
    ma, sa = statistics.mean(pa), statistics.pstdev(pa) or 1
    score = lambda o, a: (o - mo) / so - (a - ma) / sa
    pool = sorted((score(o, a) for o, a in zip(po, pa)), reverse=True)
    cut = pool[int(TOP * len(pool)) - 1]
    print(f"Labelled {len(ids)} players; flag threshold score >= {cut:.2f} (top {TOP:.0%} of pool).")

    flagged = []
    print(f"{'row':>5} {'predOVR':>8} {'predAge':>8} {'score':>7}  decision")
    for i, r in enumerate(load(STREAM)):  # decide on each report as it arrives
        o, a = ovr_model(feats(r)), age_model(age_feats(r))
        s = score(o, a)
        hit = s >= cut
        if hit:
            flagged.append(i)
        print(f"{i:>5} {o:>8.1f} {a:>8.1f} {s:>7.2f}  {'LOOK CLOSER' if hit else '-'}")
    print(f"Flagged {len(flagged)} of the streamed reports.")
    print(json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
