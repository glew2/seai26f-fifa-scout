import eg5, base, eg2
from eg4 import Tree
from eg5 import acquirer
from rand import srand

srand(1234567891)
eg2.the.budget, eg2.the.check = 50, 0
tbl = base.scout()
lab = acquirer(tbl, 50)
tree = Tree(tbl, lab, Y=lambda r: r[0])
guess = base.load(base.ROOT / "data" / "guess_reports.csv")[1:]
guesses = [round(tree.leaf(tbl, r), 1) for r in guess]
print(f"Predicted OVR+ for {len(guesses)} players: {min(guesses)}-{max(guesses)}, mean {sum(guesses)/len(guesses):.1f}")
base.answer({"guesses": guesses})
