# Running rounds (for any teammate, or their Claude)

This is everything you need to run part of the experiment on your own machine
and have it logged exactly like everyone else's runs. Follow it in order. Do
not change any file under `scripts/`, `data/` or `lib/`: every run must use the
same prompts, data and checks.

## What a "round" is

A round runs one full 10-step ladder for each of the six LLM treatments
(t1 to t6). Round `r` produces run `r` of every treatment, so after round 3,
every treatment has N=3. The six treatments go in a set order (from the
round number, so it is the same on every machine; from round 3 on, every
treatment takes every position once per 6 rounds). That way, if a usage
limit stops us early, every treatment still has the same N.

One round is about 60 `claude -p` calls and takes roughly 25 to 40 minutes if
no usage limit is hit.

## Who runs which rounds

| Rounds | Who |
|---|---|
| 1 to 3 | teammate 1, the repo owner (running first) |
| the rest, up to 10 | teammate 2, or whoever has usage left, agreed with teammate 1 before starting (for example 6 to 10) |

Only run your own rounds. Two people running the same round would create
clashing files and tags. If you want to take over someone else's round, ask
them first.

A round's progress is in `results/runs/<treatment>-r<round>.csv`. If that file
exists, someone has started that run.

## One-time setup

1. **Get the latest code.**
   ```bash
   git checkout main
   git pull
   ```
2. **Python 3** with scikit-learn and numpy:
   ```bash
   pip install scikit-learn numpy
   ```
3. **Lua 5.1** (for t5 and t6, which use the course's ezr library).
   - Windows: Lua for Windows (installs `C:\Program Files (x86)\Lua\5.1\lua.exe`,
     which the script finds by itself).
   - Mac/Linux: install Lua 5.1 so `lua5.1` or `lua` is on the PATH.
   - If the interpreter is somewhere else, set `LUA` to its full path.
   - Check it: `lua -v` (or the full path) should print `Lua 5.1...`.
   - The runner checks this itself and will not run t5/t6 on any other Lua.
     A newer Lua (5.2 to 5.4) breaks code that is valid in 5.1: rounds 6 to 8
     first ran on Lua 5.4 and had to be re-executed under 5.1.
   - If you cannot get Lua 5.1 working, tell teammate 1 and use the "No Lua"
     command below. Do not swap in another Lua version.
4. **Claude Code CLI**, logged in to your Claude Pro account (`claude` on the
   PATH; run `claude` once by hand if it has never been logged in).
5. **Git identity** set to your own name and email
   (`git config user.name`, `git config user.email`). The script records who
   ran each step from `user.name`.

## Check your setup is clean (2 calls, about 1 minute)

The course's reset rule says every LLM call must start with no memory and no
extra context. The script turns off settings files, CLAUDE.md, MCP servers and
skills on every call, then warns if a call still looks too big. Test it in a
throwaway folder (nothing is committed):

```bash
python scripts/run_ladder.py --scratch ../scout-test --rounds 99 --treatments t2 --steps 2
```

You should see two steps with `runs: yes, answer: yes`, up to 50 labels, about
**1,700 to 4,000 tokens in**, and **no line starting with `WARNING`**. If you see a
WARNING, or tens of thousands of input tokens, stop and tell teammate 1 before
running real rounds. Then delete `../scout-test`.

## Run your rounds

```bash
python scripts/run_ladder.py --rounds 6-10     # use the rounds agreed with teammate 1
```

That is the whole job. The script:

- runs each step with a fresh, memoryless `claude -p` call (model: Sonnet),
- saves code and output to `treatments/<t>/r<round>/`,
- logs one row per step to `results/runs/<t>-r<round>.csv`,
- makes one git commit per step and tags it `v2-<t>-r<round>-step<k>`,
- if a Pro usage limit is hit, logs it to `results/limits.csv`, waits 10
  minutes, and retries the same step, so it pauses by itself.

It can take hours. Leave it running (for example in its own terminal, or with
your Claude Code session running it in the background).

**If it stops** (you close the terminal, the laptop sleeps, an error): run the
exact same command again. Finished steps are skipped and it picks up where it
left off. If a run's LLM call fails for a reason other than a usage limit, the
script skips the rest of that run and moves on; rerunning the command retries it.

**No Lua** (only if teammate 1 agreed): run the four Python treatments, and teammate 1
will run t5 and t6 for your rounds.
```bash
python scripts/run_ladder.py --rounds 6-10 --treatments t1,t2,t3,t4
```

## When you finish (or want to share progress)

```bash
python scripts/run_ladder.py --summary     # check the table looks sane
git pull --rebase                          # get the others' runs first
git push origin main --tags                # share your commits and tags
```

Everyone's runs write to different files, so `git pull --rebase` should never
conflict. If it does, stop and tell teammate 1 rather than resolving it by hand.

Then send teammate 1 the `--summary` table and `results/limits.csv` (if it exists).

## Do not

- Edit prompts, data, the step list, or the scripts.
- Run rounds that are not yours.
- Use a different model (`--model`) or Lua version.
- Run `claude -p` some other way for the experiment, or rerun a finished step
  because you did not like its result. Bad results are results.
- Run `scripts/make_data.py` (it is only for rebuilding data that is already
  committed).
- Touch `v1/` or `pilot/` (earlier tries, kept for the record).

## What gets logged (for the report)

Per step, in `results/runs/*.csv`: new lines of code, running total, whether
it ran, whether it printed a usable answer, output lines, how many earlier
steps it imports, input/output tokens, the CLI's cost estimate, LLM seconds,
run seconds, labels bought (at most 50), exact model, place in the shuffled order, who ran it, and when.
`scripts/check.py` scores every saved answer afterwards, at no LLM cost.
