import eg5, base, eg2
from eg5 import acquirer
from rand import srand

YOUNGSTERS = [8, 263, 311, 398, 433, 443, 466, 477, 501, 899]
GK = {"GK Diving", "GK Handling", "GK Kicking", "GK Positioning", "GK Reflexes"}

srand(1234567891)
eg2.the.budget, eg2.the.check = 50, 0
tbl = base.scout()
lab = acquirer(tbl, 50)
top = lab[:10]
at = {c.name: c.at for c in tbl.cols.x if c.name not in GK}
avgs = {n: sum(r[at[n]] for r in top) / len(top) for n in at}
advice = {}
for yi in YOUNGSTERS:
    r = tbl.rows[yi]
    best = max(at, key=lambda n: avgs[n] - r[at[n]])
    advice[str(yi)] = best
    print(f"  row {yi}: work on {best} (gap={avgs[best] - r[at[best]]:.1f})")
base.answer({"advice": advice})
