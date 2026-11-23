"""Climb the ask ladder with an LLM: treatments t1 and t2 (plain Python).

  t1: LLM writes step k. It sees its earlier steps' code. Not told to reuse.
  t2: same, plus one instruction: reuse the earlier code as much as you can.

For each treatment, run r, and step k (= ask k from docs/requirements.md):
  1. Ask `claude -p` once, in a fresh empty temp folder, with no tools,
     no saved session, and a one-line system prompt. Every call starts with
     no memory, so runs never share context (uproj.md's reset rule).
  2. Save the code to treatments/<t>/r<r>/step<k>.py
  3. Run it (python step<k>.py) and record whether it worked.
  4. Log new lines, tokens, cost, and time to results/ladder.csv
  5. git commit and tag <t>-r<r>-step<k>

Usage:
  python scripts/run_ladder.py                       # t1,t2  asks 1-8  3 runs
  python scripts/run_ladder.py --asks 4 --runs 1     # smaller
  python scripts/run_ladder.py --summary             # print the results table

Safe to stop and rerun: finished steps are skipped.
"""
import argparse, csv, json, os, pathlib, re, shutil, subprocess, sys, tempfile, time

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "fifa1000.csv"
REQS = ROOT / "docs" / "requirements.md"
FIELDS = ["treatment", "run", "step", "ask", "new_loc", "runs_ok",
          "in_tokens", "out_tokens", "cost_usd", "llm_secs", "run_secs", "model"]

SYSTEM = "You are a Python programmer. Reply with one python code block and nothing else."

BACKGROUND = {"t1": "plain Python 3, standard library only (no third-party packages)",
              "t2": "plain Python 3, standard library only (no third-party packages)"}
REUSE = {"t1": "",
         "t2": ("\nReuse the code from the earlier steps as much as you can: import and "
                "call their functions instead of rewriting them. Write as little new "
                "code as possible.\n")}

def asks():
  "The numbered asks from docs/requirements.md, as {number: text}."
  out = {}
  for line in REQS.read_text(encoding="utf-8").splitlines():
    m = re.match(r"\|\s*(\d+)\s*\|\s*(.+?)\s*\|\s*\w+\s*\|$", line)
    if m: out[int(m[1])] = m[2]
  return out

def prompt(t, k, ask, run_dir):
  data = os.path.relpath(DATA, run_dir).replace("\\", "/")
  lines = DATA.read_text(encoding="utf-8").splitlines()
  earlier = ""
  for j in range(1, k):
    f = run_dir / f"step{j}.py"
    if f.exists():
      earlier += f"\n# ---- file: step{j}.py ----\n{f.read_text(encoding='utf-8')}\n"
  return f"""We are building tools for a youth football scout, one feature per step.

Data: a CSV file at the path "{data}" (relative to the working folder).
1,000 players, all columns numeric. Header and two rows:
{lines[0]}
{lines[1]}
{lines[2]}
Columns ending in "+" are goals to maximize, "-" are goals to minimize:
OVR+ is the player's overall rating (higher is better), Age- is age (younger is better).

Background code: {BACKGROUND[t]}.

Earlier steps' files (they are in the same folder as the new file):
{earlier if earlier else "(none, this is the first step)"}

Step {k}. The scout asks: "{ask}"

Write ONE new file, step{k}.py, that answers this ask. Do not change earlier files.
Running `python step{k}.py` from the working folder must demo the answer on the
data and print the results. It must finish in under 60 seconds.
{REUSE[t]}
Reply with only the complete contents of step{k}.py in one python code block."""

def ask_llm(text, model):
  "One fresh, memoryless claude -p call. Returns (code, info dict)."
  exe = shutil.which("claude") or "claude"
  cmd = [exe, "-p", "--output-format", "json", "--tools", "", "--no-session-persistence",
         "--system-prompt", SYSTEM, "--model", model]
  with tempfile.TemporaryDirectory() as empty:
    t0 = time.time()
    p = subprocess.run(cmd, input=text.encode("utf-8"), capture_output=True,
                       cwd=empty, timeout=900)
    secs = time.time() - t0
  out = json.loads(p.stdout.decode("utf-8"))
  if out.get("is_error"):
    raise RuntimeError(out.get("result", "claude -p failed"))
  reply, use = out.get("result", ""), out.get("usage", {})
  blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", reply, re.S)
  code = max(blocks, key=len) if blocks else reply
  inn = (use.get("input_tokens", 0) + use.get("cache_creation_input_tokens", 0)
         + use.get("cache_read_input_tokens", 0))
  return code, dict(in_tokens=inn, out_tokens=use.get("output_tokens", 0),
                    cost_usd=round(out.get("total_cost_usd", 0), 4),
                    llm_secs=round(secs, 1))

def run_step(run_dir, k):
  "Run step<k>.py. Returns (worked?, seconds)."
  t0 = time.time()
  try:
    p = subprocess.run([sys.executable, f"step{k}.py"], cwd=run_dir,
                       capture_output=True, timeout=120)
    ok = p.returncode == 0
    (run_dir / f"step{k}.out.txt").write_bytes(p.stdout + p.stderr)
  except subprocess.TimeoutExpired:
    ok = False
    (run_dir / f"step{k}.out.txt").write_text("TIMEOUT after 120s\n")
  return int(ok), round(time.time() - t0, 1)

def new_loc(f):
  "Lines of code: not blank, not just a comment."
  return sum(1 for l in f.read_text(encoding="utf-8").splitlines()
             if l.strip() and not l.strip().startswith("#"))

def git(*a):
  return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True)

def done(results, t, r, k):
  if not results.exists(): return False
  with open(results, newline="") as f:
    return any(row["treatment"] == t and row["run"] == str(r) and row["step"] == str(k)
               for row in csv.DictReader(f))

def log(results, row):
  new = not results.exists()
  results.parent.mkdir(parents=True, exist_ok=True)
  with open(results, "a", newline="") as f:
    w = csv.DictWriter(f, FIELDS)
    if new: w.writeheader()
    w.writerow(row)

def summary(results):
  "Mean new lines per step, per treatment, plus totals."
  rows = list(csv.DictReader(open(results, newline="")))
  ts = sorted({r["treatment"] for r in rows})
  steps = sorted({int(r["step"]) for r in rows})
  print("mean new lines of code per step (runs that worked / runs)\n")
  print("step  " + "".join(f"{t:>16}" for t in ts))
  for k in steps:
    cells = []
    for t in ts:
      got = [r for r in rows if r["treatment"] == t and int(r["step"]) == k]
      if not got: cells.append(f"{'-':>16}"); continue
      mean = sum(int(r["new_loc"]) for r in got) / len(got)
      ok = sum(int(r["runs_ok"]) for r in got)
      cells.append(f"{mean:>9.0f} ({ok}/{len(got)})")
    print(f"{k:>4}  " + "".join(cells))
  print()
  for t in ts:
    got = [r for r in rows if r["treatment"] == t]
    print(f"{t}: {sum(int(r['in_tokens']) for r in got):,} tokens in, "
          f"{sum(int(r['out_tokens']) for r in got):,} out, "
          f"${sum(float(r['cost_usd']) for r in got):.2f}, "
          f"{sum(float(r['llm_secs']) for r in got) / 60:.1f} min of LLM time")

def main():
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--treatments", default="t1,t2")
  ap.add_argument("--asks", type=int, default=8, help="climb asks 1..N")
  ap.add_argument("--runs", type=int, default=3, help="repeats per treatment")
  ap.add_argument("--model", default="sonnet")
  ap.add_argument("--out", default=str(ROOT / "treatments"))
  ap.add_argument("--results", default=str(ROOT / "results" / "ladder.csv"))
  ap.add_argument("--no-git", action="store_true", help="skip commits and tags")
  ap.add_argument("--summary", action="store_true", help="just print the results table")
  a = ap.parse_args()
  results = pathlib.Path(a.results)
  if a.summary: return summary(results)

  todo = asks()
  for t in a.treatments.split(","):
    for r in range(1, a.runs + 1):
      run_dir = pathlib.Path(a.out) / t / f"r{r}"
      run_dir.mkdir(parents=True, exist_ok=True)
      for k in range(1, a.asks + 1):
        if done(results, t, r, k):
          continue
        print(f"{t} run {r} step {k}: {todo[k]}", flush=True)
        try:
          code, info = ask_llm(prompt(t, k, todo[k], run_dir), a.model)
        except Exception as e:
          print(f"  LLM call failed, skipping the rest of this run: {e}")
          break
        f = run_dir / f"step{k}.py"
        f.write_text(code, encoding="utf-8")
        ok, run_secs = run_step(run_dir, k)
        row = dict(treatment=t, run=r, step=k, ask=todo[k], new_loc=new_loc(f),
                   runs_ok=ok, run_secs=run_secs, model=a.model, **info)
        log(results, row)
        print(f"  {row['new_loc']} new lines, runs: {'yes' if ok else 'NO'}, "
              f"${info['cost_usd']}, {info['llm_secs']}s", flush=True)
        if not a.no_git:
          git("add", str(run_dir), str(results))
          git("commit", "-q", "-m", f"{t} run {r} step {k}")
          git("tag", "-f", f"{t}-r{r}-step{k}")
  summary(results)

if __name__ == "__main__":
  main()
