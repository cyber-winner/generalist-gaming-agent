# Team & Score-Improvement Guide

Practical step-by-step guide for collaborating cleanly and systematically raising our Public LB score (`v94` -> `v95+`).

## 1. First-Time Local Setup

Requirements: Python `3.12` (see `pyproject.toml`).

```bash
git clone <private-repo-url>
cd generalist-gaming-agent
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e . pytest
.venv/bin/pytest -q
```

Expected baseline test result: **`70 passed`**.

*(If `competition/` or `holdout/` game bundles are missing locally, download/unpack them locally — they are `.gitignore`d so they stay out of Git.)*

## 2. How Kaggle Team Quotas Work (Important!)

- **Weekly GPU Quota (`~30h/week`) is PER USER ACCOUNT**, not pooled across the team.
  - Have each teammate run exploratory benchmarks on **their own Kaggle account** so nobody burns out one person's weekly RTX PRO 6000 hours.
  - Keep Kaggle kernels and code datasets **`is_private: true`**, and follow **1 Kaggle account per person**.
- **Daily Submissions (`5/UTC day`) and Pending Cap (`2` max concurrent `PENDING`) are SHARED BY THE ENTIRE TEAM.**
  - Never hit Submit without checking `kaggle competitions submissions -c generalist-gaming-agent` and confirming with the team.

## 3. Running & Inspecting Experiments

### Local Checks (0 GPU Cost)
Always run before every push (see [CONTRIBUTING.md](../CONTRIBUTING.md) for the exact purity & compile commands). To run a single local game (requires Playwright browsers + local/remote VLM server):

```bash
.venv/bin/python scripts/run_local.py sample --agent src/agent.py --game off_line --frames
```

### Remote GPU Benchmark on Kaggle (`scripts/deploy_kaggle.py`)

Only deploy after local `pytest` and purity checks pass:

```bash
# Sync src/ to your Kaggle code dataset (Slot A or Slot B)
.venv/bin/python scripts/deploy_kaggle.py --slot b sync-code -m "v95: <short description>"

# Wait until dataset status reports 'ready' BEFORE pushing kernel
.venv/bin/kaggle datasets status cyberwinner/gga-agent-code-b

# Launch RTX PRO 6000 offline run
.venv/bin/python scripts/deploy_kaggle.py --slot b push-kernel

# Poll status, then download, strip __pycache__/ duplicates, write SUMMARY.txt, and archive cleanly
.venv/bin/python scripts/deploy_kaggle.py --slot b status
.venv/bin/python scripts/deploy_kaggle.py --slot b pull-output --archive v95_experiment
```

*(If running on a teammate's Kaggle account, pass/edit your own dataset/kernel slug or clone the private runner notebook under your account so the run consumes **your** GPU quota.)*

### Analyzing Results (`14g` Core vs `10g` Unseen Split)

`pull-output` automatically removes duplicate staged code/`__pycache__` clutter and saves `<run_dir>/SUMMARY.txt`. You can also generate an organized side-by-side comparison anytime:

```bash
.venv/bin/python scripts/analyze_run.py runs/kaggle_v95_experiment --compare runs/kaggle_v94_ozertuu_fixes --write-summary
```

This prints:
- Per-game `14g`/`10g` split, JSON score vs normalized score, Coach calls, `CTL_START` / `CTL_REJECT`, opening `worked` state, and first Coach timestamp.
- **`0.000` / Failure Triage** section isolating every zero-score game's start state and tail trace.
- Side-by-side **Delta Comparison** against the baseline run across `24g` / `14g` / `10g`.

Track **four metrics together** (not just overall mean, because `v82` `0.400 LB` vs `v85` `0.356 LB` proved overall `24g` alone can mislead if you overfit old games):

1. **`10g` Mean** (the 10 newer `js13kGames` holdouts — see [`docs/BENCHMARKS.md`](BENCHMARKS.md); `v82` scored `0.5017`, `v94` hit **`0.5097`**).
2. **`24g` & `14g` Non-zero Count & Mean** (`v94` hit `20/24` nonzero).
3. **`COACH` & `CTL_START` / `CTL_REJECT` Counts** in `runs/<run>/holdout_results/*.err` (`CTL_REJECT` must stay `0`).
4. **Trace Inspection on `0.000` Games** (`cat runs/<run>/holdout_results/<game>.err`).

## 4. Current Open Bottlenecks (`v94` Trace Diagnosis -> `v95` Ideas)

Inspecting `runs/kaggle_v94_ozertuu_fixes/holdout_results/*.err` surfaced 4 concrete, generalizable failures to tackle next:

1. **Coach Starvation (`COACH = 0` on `16/24` holdout games):**
   - Total Coach completions dropped to `15` across `24` games (`bridge_the_gap` got first Coach at `t=26.2s`, `gauntlet_13c` got first Coach + `CTL_START` at `t=28.4s` leaving only `1.6s`, while `dive_and_pick` and `hyperspace` had `COACH = 0`).
   - Continuous `ACT_SECONDS = 0.0` Actor calls (`~0.44s` each) compete on the single GPU against `COACH_THINK = 2000` after `PROBE_OPEN_S = 15s`. Finding a way to give Coach earlier GPU headroom *without* crippling Actor responsiveness (`v93` tests `ACT_SECONDS = 0.25`) or compressing Coach prompts (`<350 words` hurt `v84`/`v85`) is the highest-leverage experiment.
2. **Menu Exit Suppressed by `allow_actions` (`sopwith_back = 0.000`):**
   - At `t=8.0s`, Coach explicitly identified `'Title/menu screen...'` and recommended `ACT: click 143 485`, yet Actor kept playing keyboard holds.
   - Check why [`_read_advice`](../src/gga_agent/core_engine.py#L2343-L2350) gates `coach_menu_ops` inside `if allow_actions:` when `scene_delta > BIG_CHANGE` can clear `coach_reply_can_act`.
3. **Exhausted Start Probes (`hyperspace = 0.000`):**
   - `StartStepAgent` exhausted `PROBE_OPEN_S = 15s` on center vertical clicks (`worked=None`), then handed off to blind center clicks with `COACH = 0`.
4. **Stagnant Loop Controller (`terraform = 0.000` with `COACH = 3`, `CTL = 1`):**
   - Controller repeated `[ctl] tap ArrowLeft` while `"Ready"` overlaid the planet and score stayed `Habitability 0%` for 9+ seconds. General controller stagnation / score-stuck detection or varied probe triggers could break loops without hardcoded game logic.

Remember: test **one idea at a time**, pass `pytest -q`, check **`10g`** + `COACH` telemetry, and only submit when clear gains justify spending one of our `5` daily team submissions.
