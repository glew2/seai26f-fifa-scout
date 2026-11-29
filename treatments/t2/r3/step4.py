"""Step 4: flag stream reports worth a closer look, one at a time.

Strategy:
  1. Reuse step2's label_spread to label a representative sample, then fit two
     ridge models with step2's fit: one for OVR+ and one for Age-.
  2. Score each player like step1: normalised predicted OVR plus normalised
     predicted youth, with min-max bounds taken from the labelled set.
  3. Set the bar from scout1000 alone: the top 20% of predicted scores.
  4. Read the stream in file order. Flag each report immediately if its
     predicted score clears the bar.
"""
import json

from step1 import load
from step2 import label_spread, features, fit, predict

STREAM = "../../../data/stream_reports.csv"
TOP_SHARE = 0.20


def main():
    rows = load()
    labels = label_spread(rows)
    idx = list(labels)
    X = [features(rows[i]) for i in idx]
    w_ovr = fit(X, [labels[i]["OVR+"] for i in idx])
    w_age = fit(X, [labels[i]["Age-"] for i in idx])

    ovrs = [labels[i]["OVR+"] for i in idx]
    ages = [labels[i]["Age-"] for i in idx]
    lo_o, hi_o, lo_a, hi_a = min(ovrs), max(ovrs), min(ages), max(ages)

    def score(row):
        o, a = predict(w_ovr, row), predict(w_age, row)
        no = (o - lo_o) / (hi_o - lo_o) if hi_o > lo_o else 0.5
        na = (a - lo_a) / (hi_a - lo_a) if hi_a > lo_a else 0.5
        return no + (1 - na), o, a

    base = sorted((score(r)[0] for r in rows), reverse=True)
    bar = base[max(0, int(len(base) * TOP_SHARE) - 1)]
    print(f"Labelled {len(idx)} players; flag bar (top {TOP_SHARE:.0%}) = {bar:.3f}")

    flagged = []
    print("Row  PredOVR  PredAge  Score  Flag")
    for k, r in enumerate(load(STREAM)):
        s, o, a = score(r)
        flag = s >= bar
        if flag:
            flagged.append(k)
        print(f"{k:>3}  {o:>7.1f}  {a:>7.1f}  {s:>5.3f}  {'YES' if flag else ''}")
    print(f"Flagged {len(flagged)} reports")
    print(json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
