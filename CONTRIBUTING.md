# Contributing & Experiment Workflow

Before editing code or launching a Kaggle GPU run, follow this workflow to keep experiments reproducible and protect our team's shared daily submission limit (`5/day`) and weekly GPU quotas.

See [docs/TEAM_GUIDE.md](docs/TEAM_GUIDE.md) for full onboarding instructions and [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the code walkthrough.

## Golden Rules

1. **Strict Competition Purity (`src/gga_agent/`):**
   - Everything inside `src/gga_agent/` must stay **100% game-agnostic** (pixel colors/blobs, OCR/VLM visual understanding, general HUD/menu/control heuristics only).
   - **Never** reference holdout or unseen game names, titles, or hardcoded coordinates for specific games anywhere in `src/gga_agent/`.
2. **One Hypothesis Per GPU Commit:**
   - Change **one coherent mechanism at a time** so `24g` / `14g` / `10g` score deltas stay interpretable.
   - Always check the **`10g` extra holdout split** (`docs/BENCHMARKS.md`) alongside overall `24g`, `COACH` completion count, and `CTL_REJECT` count (`0` target).
3. **Coordinate Submissions & GPU Budget:**
   - Kaggle **GPU quota is per user account** (~30h/week each). Run exploratory commits on your own account when possible.
   - Kaggle **Leaderboard submissions are shared across the team**: max **5 submissions/UTC day** and max **2 concurrent `SubmissionStatus.PENDING` entries**. Only submit if a run passes offline smoke checks and shows a clear signal over our current baseline.

## Pre-Push Checklist (Run Locally — 0 GPU)

```bash
# 1. Syntax compile check
.venv/bin/python -m py_compile src/agent.py src/gga_agent/core_engine.py src/gga_agent/o1/*.py tests/test_core_engine.py

# 2. Purity check across unseen-game code
rg -n "boing_kat|bridge_the_gap|captain_katamov|dive_and_pick|falling_down|far_from_ground_control|glitched_15|lovely_drive|pulse|radius_raid|reverse_ground_battle|roads|sopwith_back|terraform|backspace_figadore|cat_out|gauntlet_13c|hyperspace|junojs|lazer_car|rainbow_dash|starship_toggle|stay_off_the_line|super_section" src/gga_agent/ || echo "PURITY CHECK: CLEAN"

# 3. Entrypoint import check
.venv/bin/python -c "import sys; sys.path[:0] = ['src', 'competition']; import agent; print('IMPORT OK:', type(agent.Agent().fallback).__name__)"

# 4. Full unit test suite (all 70 tests must pass)
.venv/bin/pytest -q
```

## Git Conventions

- Keep commit messages descriptive with version tags for Kaggle runs (e.g., `v95: ...`).
- Update [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) and [`README.md`](README.md) once a Kaggle run completes and is archived in `runs/`.
- Never commit `kaggle.json`, `.env`, `runs/`, `dist/`, or `.claude/`.
