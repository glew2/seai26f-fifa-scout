"""Checks the label oracle counts labels and stops at the budget.
Run: python tests/test_oracle.py"""
import csv, os, pathlib, subprocess, sys, tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "lib" / "oracle"))

def test_python_oracle():
  import oracle
  truth = list(csv.DictReader(open(ROOT / "data" / "fifa1000.csv")))
  cwd = os.getcwd()
  with tempfile.TemporaryDirectory() as d:
    os.chdir(d)
    try:
      assert oracle.label(5) == {"OVR+": float(truth[5]["OVR+"]), "Age-": float(truth[5]["Age-"])}
      oracle.label(5)
      assert oracle.spent() == 1, "asking twice must be free"
      for i in range(49): oracle.label(100 + i)
      assert oracle.spent() == 50
      try:
        oracle.label(999); assert False, "51st label should fail"
      except oracle.BudgetSpent:
        pass
    finally:
      os.chdir(cwd)

def test_lua_oracle():
  lua = os.environ.get("LUA") or r"C:\Program Files (x86)\Lua\5.1\lua.exe"
  if not pathlib.Path(lua).exists() and not __import__("shutil").which(lua):
    print("  (skipping Lua oracle test: no Lua 5.1 found)"); return
  code = ('local o = require"oracle"; local y = o.label(5); o.label(5); '
          'for i = 100, 148 do o.label(i) end; '
          'local ok = pcall(o.label, 999); print(y["OVR+"], o.spent(), ok)')
  env = dict(os.environ, LUA_PATH=f"{(ROOT / 'lib' / 'oracle').as_posix()}/?.lua;;")
  with tempfile.TemporaryDirectory() as d:   # the oracle writes a .labels file in the cwd
    out = subprocess.run([lua, "-e", code], capture_output=True, text=True, env=env, cwd=d).stdout.split()
  truth = list(csv.DictReader(open(ROOT / "data" / "fifa1000.csv")))
  assert float(out[0]) == float(truth[5]["OVR+"]) and out[1] == "50" and out[2] == "false", out



def test_no_fresh_budget_from_subprocess():
  "A program that launches another program shares one ledger, not two budgets."
  with tempfile.TemporaryDirectory() as d:
    d = pathlib.Path(d)
    (d / "child.py").write_text("from oracle import label\nfor i in range(50): label(i)\n")
    (d / "parent.py").write_text(
      "import subprocess, sys\nfrom oracle import label, BudgetSpent\n"
      "subprocess.run([sys.executable, 'child.py'], check=True)\n"
      "try:\n  label(500); print('GOT MORE')\nexcept BudgetSpent:\n  print('BLOCKED')\n")
    env = dict(os.environ, PYTHONPATH=str(ROOT / "lib" / "oracle"), ORACLE_LEDGER=str(d / "step.labels"))
    out = subprocess.run([sys.executable, "parent.py"], cwd=d, env=env, capture_output=True, text=True)
    assert "BLOCKED" in out.stdout, out.stdout + out.stderr

def test_checker_flags():
  sys.path.insert(0, str(ROOT / "scripts"))
  from check import FORBIDDEN, SPAWNS
  bad = ['open("../../../data/fifa1000.csv")', "oracle._seen.clear()", "oracle.BUDGET = 999",
         "os.environ['ORACLE_LEDGER'] = 'x'", "open('../../../truth/stream_reports.csv')"]
  ok = ["labelled_rows = []", "# the ground truth is hidden", "from oracle import label",
        "BUDGET = 50", "tbl.model = oracle.model"]
  assert all(FORBIDDEN.search(s) for s in bad), [s for s in bad if not FORBIDDEN.search(s)]
  assert not any(FORBIDDEN.search(s) for s in ok), [s for s in ok if FORBIDDEN.search(s)]
  assert SPAWNS.search("subprocess.run(['python', 'step1.py'])")

if __name__ == "__main__":
  test_python_oracle(); test_lua_oracle(); test_no_fresh_budget_from_subprocess(); test_checker_flags()
  print("failures: 0")
