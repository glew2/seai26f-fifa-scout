import eg5, eg6, base, eg2
from eg5 import acquirer
from rand import srand

srand(1234567891)
eg2.the.budget, eg2.the.check = 50, 0
tbl = base.scout()
lab = acquirer(tbl, 50)
ix = base.idx(tbl)
picks = [ix[id(r)] for r in lab[:10]]
W = tbl.wins(lab)
scores = [W(r) for r in lab[:10]]
for i, r in enumerate(lab[:10]):
    print(f"  row {ix[id(r)]}: OVR+={r[0]}, Age-={r[38]}, wins={scores[i]:.0f}")
avg = sum(scores) / len(scores)
print(f"Average wins: {avg:.0f} (100=best, 0=median, random~0)")
verdict = "yes" if avg > 50 else "no"
base.answer({"verdict": verdict, "picks": picks})
