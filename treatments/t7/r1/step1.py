import eg5, base, eg2
from eg5 import acquirer
from rand import srand

srand(1234567891)
eg2.the.budget, eg2.the.check = 50, 0
tbl = base.scout()
lab = acquirer(tbl, 50)
ix = base.idx(tbl)
picks = [ix[id(r)] for r in lab[:10]]
for r in lab[:10]:
    print(f"  row {ix[id(r)]}: OVR+={r[0]}, Age-={r[38]}, disty={tbl.disty(r):.3f}")
base.answer({"picks": picks})
