import eg5, base, eg2
from eg4 import Tree
from eg5 import acquirer
from rand import srand

srand(1234567891)
eg2.the.budget, eg2.the.check = 50, 0
tbl = base.scout()
lab = acquirer(tbl, 50)
tree = Tree(tbl, lab)
cut = tbl.disty(lab[len(lab) // 5])
stream = base.load(base.ROOT / "data" / "stream_reports.csv")[1:]
flagged = [i for i, r in enumerate(stream) if tree.leaf(tbl, r) <= cut]
print(f"Flagged {len(flagged)} of {len(stream)} (threshold disty={cut:.3f})")
base.answer({"flagged": flagged})
