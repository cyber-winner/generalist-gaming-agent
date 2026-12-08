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

## 4. Open Bottlenecks & Verified Lessons (`v95` -> `v96`)

1. **Never throttle `ACT_SECONDS` (`0.25` hurt `v83`, `v93`, and `v95`):**
   - `v95` tested `ACT_SECONDS=0.25`, `BIG_CHANGE=0.22`, and `COACH_THINK_FAST=1300` on top of `v94`. `COACH` stayed identical (`18 == 18`), while `Extra 10g` dropped **`0.5097 -> 0.3407`** (`rainbow_dash 1.0 -> 0.0`, `stay_off_the_line 1.0 -> 0.202`). Keeping `ACT_SECONDS=0.0`, `BIG_CHANGE=0.28`, and `COACH_THINK=2000` is strictly required.
2. **Resolved in `v96` Code & Protocol Fixes:**
   - `s.lead()` now returns `Blob` (`Point`) instead of raw `tuple`, fixing `terraform` `CTL_REJECT=1` (`AttributeError: 'tuple' object has no attribute 'x'`) seen in `v95`.
   - `Compiler.single` `drag`/`scroll` schemas now match `competition/gga/protocol.py` (`['x', 'y', 'x2', 'y2']`, non-zero `dy`) with smooth `V34_DRAG_FIX` segment scaling.
   - `V34_COACH_CACHE_FB` preserves SGLang's vision KV prefix on fallback retries; `plan_stale_scene` triggers immediate re-plan after `BIG_CHANGE` invalidation; `on_reload` preserves `LEARNED` notes & `CoachConvo` across reloads (keep `GGA_ENABLE_SAMPLE_SMOKE=1` on by default so sample solver verification stays logged).
3. **Remaining Open Frontier Targets (`v96+`):**
   - Exhausted opening `StartStepAgent` probes on `start=None` (`o1_agent.py` exemptions on `self.opening`) and zero-progress controller recovery when `SCORE:` stalls across multiple Coach replies.

Remember: test **one idea at a time**, pass `pytest -q`, check **`10g`** + `COACH` telemetry, and only submit when clear gains justify spending one of our `5` daily team submissions.
