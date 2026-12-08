# AGENTS.md

Repository instructions for AI coding assistants working in `generalist-gaming-agent`.

## Core Architecture & Default Runtime

- **Submission entrypoint:** `src/agent.py` wraps `sample_solvers.dispatch.Agent` (`src/sample_solvers/`).
  - The 4 public sample games route to deterministic solvers when `GGA_ENABLE_SAMPLE_SOLVERS=1`.
  - All unseen games (and offline holdout evaluations with `GGA_ENABLE_SAMPLE_SOLVERS=0`) route to **`src/gga_agent/core_engine.py`** (`StartStepAgent` / `QwenAgent` / `CtlTracker`, `GGA_ENGINE=core`, default since `v78`) paired with **`src/gga_agent/o1/`** (`o1_agent.py`, `o1_perception.py`, `o1_actions.py`, `o1_pickers.py`).
- **Legacy modules (`GGA_ENGINE=autopilot`):** `src/gga_agent/agent.py`, `autopilot.py`, `dsl.py`, `gemma_server.py`, `lifecycle.py`, `perception.py`, `protocol_utils.py`, `vlm_client.py`. Keep them compatible with existing unit tests (`tests/test_agent_unit.py`, `test_autopilot.py`, `test_dsl.py`, `test_gemma_server.py`), and make active gameplay edits in `core_engine.py` / `o1/` unless specifically targeting `autopilot`.
- **Kaggle offline runner:** `kaggle/submission_runner.py` stages `src/` from `cyberwinner/gga-agent-code` (Slot A) or `cyberwinner/gga-agent-code-b` (Slot B), serves `Intel-Qwen3.8-Flash-Next-W4A16-AutoRound` + `albucino-Qwen3-8-flash-next-drafter` via `SGLang` on NVIDIA RTX PRO 6000 (`enable_internet: false`), runs 24 holdout + 4 sample checks off-rerun, and serves `GGAInferenceServer` on competition reruns.
- **External kernel cache dependency:** Keep `"ozertuu/gga-sglang-cache-builder"` inside `kaggle/kernel-metadata.json` unchanged; it is a public Kaggle wheel cache dependency required for offline SGLang setup.

## Non-Negotiable Constraints

1. **Strict Competition Purity (`src/gga_agent/`):**
   - Never add game slugs, titles, descriptions, hardcoded coordinates, or per-game branches inside `src/gga_agent/`. Every heuristic in `core_engine.py` and `o1/` must be strictly generalist (pixels, OCR/VLM cues, scene diffs, generic menu/HUD signals).
   - Never hardcode or tune logic specifically to individual holdout game names; only `src/sample_solvers/` handles the 4 public sample games.
2. **One Hypothesis Per GPU Run:**
   - Do not bundle unrelated prompt, timing, and logic edits into a single Kaggle push. Keep changes minimal, isolated, and A/B verifiable against `v82` (`0.400` Public LB) and `v94` (`0.5097` `10g`).
3. **Protect Kaggle Quotas & Submission Slots:**
   - Never push Kaggle kernels unless the user asks or a clear local check succeeds. GPU quota is **per user account**; competition submissions are **shared by the team** (**5/UTC day**, max **2 concurrent `PENDING`** submissions).
   - When deploying via `scripts/deploy_kaggle.py --slot <a|b>`, verify dataset `status == ready` (`kaggle datasets status <dataset_id>`) **before** calling `push-kernel`.
4. **Never Expose Secrets or Large Artifacts:**
   - Never read into commits or push `.env`, `kaggle.json`, `runs/`, `dist/`, `.claude/`, `competition/`, or `holdout/`. Check `git status -s` before committing.

## Mandatory Local Verification (Run After Edits — 0 GPU)

Before committing or pushing to Kaggle, run all four checks and confirm zero failures:

```bash
# 1. Syntax compilation
.venv/bin/python -m py_compile src/agent.py src/gga_agent/*.py src/gga_agent/o1/*.py src/sample_solvers/*.py scripts/*.py kaggle/submission_runner.py tests/*.py

# 2. Purity scan on unseen-game modules
rg -n "boing_kat|bridge_the_gap|captain_katamov|dive_and_pick|falling_down|far_from_ground_control|glitched_15|lovely_drive|pulse|radius_raid|reverse_ground_battle|roads|sopwith_back|terraform|backspace_figadore|cat_out|gauntlet_13c|hyperspace|junojs|lazer_car|rainbow_dash|starship_toggle|stay_off_the_line|super_section" src/gga_agent/ || echo "PURITY CHECK: CLEAN"

# 3. Entrypoint import smoke test
.venv/bin/python -c "import sys; sys.path[:0] = ['src', 'competition']; import agent; ag = agent.Agent(); print('IMPORT SMOKE OK:', type(ag.fallback).__name__)"

# 4. Full unit test suite (all 72 tests must pass)
.venv/bin/pytest -q
```

## Analyzing Runs & Documentation Discipline

- Pull and archive remote runs cleanly (strips `__pycache__`/duplicate code and writes `SUMMARY.txt`):
  ```bash
  .venv/bin/python scripts/deploy_kaggle.py --slot b pull-output --archive <tag>
  .venv/bin/python scripts/analyze_run.py runs/kaggle_<tag> --compare runs/kaggle_v94_ozertuu_fixes
  ```
- Watch **`10g` Extra holdout mean** alongside `24g` / `14g`, non-zero count, `COACH` completions, and `CTL_REJECT = 0` (`Zero / Non-OK Triage` section).
- Keep [`README.md`](README.md), [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md), [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md), and [`docs/TEAM_GUIDE.md`](docs/TEAM_GUIDE.md) synchronized after completed Kaggle runs or structural changes, using relative links (no local absolute paths in repo docs).
