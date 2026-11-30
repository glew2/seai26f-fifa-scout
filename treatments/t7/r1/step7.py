import eg5, eg6, base, eg2
from eg5 import acquirer
from rand import srand

srand(1234567891)
eg2.the.budget, eg2.the.check = 50, 0
tbl = base.scout()
lab = acquirer(tbl, 50)
ix = base.idx(tbl)
front = [r for r in lab if not any(tbl.dominates(r2, r) for r2 in lab if id(r2) != id(r))]
front.sort(key=tbl.Y())
picks = [ix[id(r)] for r in front]
for r in front: print(f"  row {ix[id(r)]}: OVR+={r[0]}, Age-={r[38]}")
base.answer({"front": picks})
