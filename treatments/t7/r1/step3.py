import eg5, eg6, base, eg2
from eg5 import acquirer
from rand import srand

srand(1234567891)
eg2.the.budget, eg2.the.check = 50, 0
tbl = base.scout()
lab = acquirer(tbl, 50)
sk = tbl.cols.names.index("Skill moves")
high = sorted([r[0] for r in lab if r[sk] >= 3])
low = sorted([r[0] for r in lab if r[sk] < 3])
print(f"High skill moves ({len(high)}): mean OVR+={sum(high)/len(high):.1f}")
print(f"Low skill moves ({len(low)}): mean OVR+={sum(low)/len(low):.1f}")
same = eg6.same(high, low) if min(len(high), len(low)) > 1 else True
verdict = "no" if same else ("yes" if sum(high)/len(high) > sum(low)/len(low) else "no")
print(f"Same? {same}, verdict: {verdict}")
base.answer({"verdict": verdict})
