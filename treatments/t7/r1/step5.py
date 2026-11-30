import eg5, base, eg2
from eg5 import acquirer
from rand import srand

srand(1234567891)
eg2.the.budget, eg2.the.check = 50, 0
tbl = base.scout()
lab = acquirer(tbl, 50)
by_ovr = sorted(lab, key=lambda r: r[0])
n = len(by_ovr)
bot, top = by_ovr[:n // 4], by_ovr[3 * n // 4:]
gaps = {}
for c in tbl.cols.x:
    tb = sum(r[c.at] for r in bot) / len(bot)
    tt = sum(r[c.at] for r in top) / len(top)
    vals = [r[c.at] for r in lab if r[c.at] != "?"]
    mu = sum(vals) / len(vals)
    sd = (sum((v - mu) ** 2 for v in vals) / len(vals)) ** .5
    gaps[c.name] = (tt - tb) / (sd + 1e-32)
blame = sorted(gaps, key=gaps.get, reverse=True)[:3]
for c in blame: print(f"  {c}: gap = {gaps[c]:.2f} std devs")
base.answer({"stats": blame})
