"""Step 4: flag streaming scouting reports worth a closer look, one at a time (labels <= 50)."""
import csv, json, os
from oracle import spent
from step1 import DATA, load, ridge, zstats, young_talent_score, find_young_talent
from step2 import cv_error

STREAM = os.path.join("..", "..", "..", "data", "stream_reports.csv")
TOP_FRAC = 0.10  # flag reports scoring like the top 10% of the scout1000 pool


def num(v):
    try:
        return float(v)
    except ValueError:
        return None


if __name__ == "__main__":
    head, feats, X = load()
    picks, labels = find_young_talent(X)
    L = sorted(labels)
    Xl = [X[i] for i in L]

    def fit(goal):
        y = [labels[i][goal] for i in L]
        errs = {lam: cv_error(Xl, y, lam) for lam in (0.3, 1.0, 3.0, 10.0, 30.0)}
        return ridge(Xl, y, min(errs, key=errs.get))

    fo, fa = fit("OVR+"), fit("Age-")
    po, pa = [fo(x) for x in X], [fa(x) for x in X]
    oms, ams = zstats(po), zstats(pa)
    ref = sorted(young_talent_score(o, a, oms, ams) for o, a in zip(po, pa))
    thr = ref[int((1 - TOP_FRAC) * (len(ref) - 1))]

    # scaling stats from scout1000 only, so each report is judged without future reports
    with open(DATA, newline="") as f:
        raw = list(csv.DictReader(f))
    stats = []
    for c in feats:
        col = [v for v in (num(r[c]) for r in raw) if v is not None]
        stats.append(zstats(col))

    flagged = []
    print(f"Labelled {spent()} players. Flag threshold (young-talent score) = {thr:.2f}")
    print(f"{'row':>4} {'pred OVR':>8} {'pred Age':>8} {'score':>6} flag")
    with open(STREAM, newline="") as f:
        for k, r in enumerate(csv.DictReader(f)):
            x = []
            for c, (m, s) in zip(feats, stats):
                v = num(r[c])
                x.append(0.0 if v is None else (v - m) / s)
            o, a = fo(x), fa(x)
            sc = young_talent_score(o, a, oms, ams)
            flag = sc >= thr
            if flag:
                flagged.append(k)
                print(f"{k:>4} {o:>8.1f} {a:>8.1f} {sc:>6.2f} YES")
    print(f"{len(flagged)} of the stream reports flagged for a closer look.")
    print(json.dumps({"flagged": flagged}))
