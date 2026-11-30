import eg5, base, eg2
from eg4 import bestcut, divide, least
from eg5 import acquirer
from rand import srand

srand(1234567891)
eg2.the.budget, eg2.the.check = 50, 0
tbl = base.scout()
lab = acquirer(tbl, 50)
remaining = list(lab)
rule = []
for _ in range(3):
    if len(remaining) < 2 * eg2.the.leaf: break
    b = bestcut(tbl, remaining, tbl.Y(), eg2.Num, least())
    if not b: break
    c = tbl.cols.all[b[1]]
    yes, no = divide(tbl, remaining, c, b[2])
    yes_d = sum(tbl.disty(r) for r in yes) / len(yes)
    no_d = sum(tbl.disty(r) for r in no) / len(no)
    if yes_d <= no_d:
        rule.append([c.name, "<=", int(b[2])])
        remaining = yes
    else:
        rule.append([c.name, ">=", int(b[2]) + 1])
        remaining = no
for cond in rule: print(f"  {cond[0]} {cond[1]} {cond[2]}")
base.answer({"rule": rule})
