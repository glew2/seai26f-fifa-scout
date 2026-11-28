"""Checks the scorer gives a perfect answer full marks and junk none.
Run: python tests/test_check.py"""
import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "scripts"))
from check import Truth, score
from scout import STEPS

def step_of(ask):
  return next(i for i, s in enumerate(STEPS, 1) if s["ask"] == ask)

def test_check():
  T = Truth()
  assert score(T, step_of(1), {"picks": T.top10})["precision_at_10"] == 1
  assert score(T, step_of(1), {"picks": "junk"}) == {}
  assert score(T, step_of(3), {"guesses": T.guess_true})["mae"] == 0
  assert score(T, step_of(6), {"verdict": T.skill_verdict})["verdict_ok"] == 1
  assert score(T, step_of(7), {"flagged": sorted(T.stars)})["recall"] == 1
  assert score(T, step_of(14), {"front": sorted(T.front)})["recall"] == 1
  assert score(T, step_of(17), {"suspects": sorted(T.planted)})["caught"] == 10
  assert score(T, step_of(19), {"verdict": "yes", "picks": T.top10})["verdict_ok"] == 1
  assert score(T, step_of(1), {"picks": T.top10})["wins"] > 95
  assert max(T.rand_means) < 95, "random labelling should not look perfect"
  assert len(STEPS) == 10

if __name__ == "__main__":
  test_check()
  print("failures: 0")
