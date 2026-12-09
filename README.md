# Generalist Gaming Agent (GGA)

A two-tier visual VLM + micro-controller gaming agent built for the Kaggle **Generalist Gaming Agent** competition (`#68` Public LB at **`0.400`** with `v82`; `v94` scored a **`0.5097`** `10g` unseen holdout peak). Unseen games use **zero game-specific logic**—all decisions come strictly from raw screenshots, game descriptions, controls, and pixel diffs.

## How It Works

The submission entrypoint (`src/agent.py`) wraps `sample_solvers/dispatch.py`:
- **Public sample track** (`4` sample games when `GGA_ENABLE_SAMPLE_SOLVERS=1`): fast deterministic solvers in `src/sample_solvers/`.
- **Unseen generalist track** (every competition game and `holdout/` run): `StartStepAgent` -> `QwenAgent` in [`src/gga_agent/core_engine.py`](src/gga_agent/core_engine.py) paired with pixel menu probing in [`src/gga_agent/o1/`](src/gga_agent/o1/o1_agent.py) (`GGA_ENGINE=core`, default since `v78`).

At runtime inside each unseen episode:
1. **Menu & Opening Probe (`StartStepAgent` + `o1/`)**: Detects opening/title menus via grid ink signatures (`o1_perception.py`), probes clicks/keys during `PROBE_OPEN_S = 15.0`, and triggers one-shot `coach_menu_ops` recovery when a title/menu screen returns.
2. **Fast Real-Time Actor (`QwenAgent`, `ACT_SECONDS = 0.0`)**: Queries `Qwen3.8-Flash-Next` (`56` tokens max) to output `0–999` normalized DSL commands (`tap`, `hold`, `click`, `move`, `drag`, `sequence`) with a `0–999` grid overlay.
3. **Asynchronous Thinking Coach (`COACH_THINK = 2000`, `PLAN_MAX_TOKENS = 1000`)**: Maintains multi-frame episode context in `CoachConvo`, sets `MODE: live | turns`, and optionally synthesizes a stateful Python blob controller (`def control(s):`) managed by `CtlTracker`, `ctl_trial`, and `Controller`.

For full architectural details and tunable parameters, see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Repository Layout

```text
.
├── AGENTS.md                        # AI coding assistant instructions & purity rules
├── CONTRIBUTING.md                  # Teammate rules, pre-push checklist, commit workflow
├── README.md
├── pyproject.toml                   # Python 3.12 dependencies
├── docs/
│   ├── ARCHITECTURE.md              # Active core_engine + o1 flow, tunables, legacy autopilot map
│   ├── BENCHMARKS.md                # Full v4–v94 progression + 14g vs 10g split analysis
│   └── TEAM_GUIDE.md                # Teammate setup, Kaggle quota/submit workflow, v95 roadmap
├── src/
│   ├── agent.py                     # Submission entrypoint (DispatchAgent + StartStepAgent)
│   ├── sample_solvers/              # Deterministic solvers + dispatcher for the 4 sample games
│   └── gga_agent/
│       ├── core_engine.py           # Active two-tier VLM + Controller engine (v78+, default)
│       ├── o1/                      # Resolution-independent Scene perception & start-menu probes
│       └── agent.py, autopilot.py,  # Legacy System 0/1/2 engine (GGA_ENGINE=autopilot)
│           dsl.py, gemma_server.py, # and shared unit-tested components
│           lifecycle.py, perception.py,
│           protocol_utils.py, vlm_client.py
├── kaggle/
│   ├── kernel-metadata.json         # Slot A NvidiaRtxPro6000 notebook metadata
│   └── submission_runner.py         # Offline SGLang server + holdout suite + GGAInferenceServer
├── scripts/
│   ├── analyze_run.py               # Inspect sample telemetry & holdout scores
│   ├── deploy_kaggle.py             # Dual-slot (--slot a/--slot b) Kaggle sync/push/pull CLI
│   └── run_local.py                 # Local Playwright evaluation launcher
└── tests/
    ├── test_core_engine.py          # Core engine regression & invariant suite
    ├── test_agent_unit.py
    ├── test_autopilot.py
    ├── test_dsl.py
    └── test_gemma_server.py
```

## Quick Start & Pre-Push Checks

Requires Python `3.12` (see `pyproject.toml`):

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e . pytest
```

Run the full local verification suite (**0 GPU cost**) before committing or pushing to Kaggle:

```bash
# Syntax compile + import smoke + purity check + full 70-test suite
.venv/bin/python -m py_compile src/agent.py src/gga_agent/core_engine.py src/gga_agent/o1/*.py tests/test_core_engine.py
.venv/bin/python -c "import sys; sys.path[:0] = ['src', 'competition']; import agent; print('OK:', type(agent.Agent().fallback).__name__)"
.venv/bin/pytest -q
```

## Local Evaluation & Kaggle Workflow

- **Local runs** (requires local Playwright browsers & VLM server):
  ```bash
  .venv/bin/python scripts/run_local.py sample --agent src/agent.py --game off_line --frames
  .venv/bin/python scripts/analyze_run.py runs/kaggle_v94_ozertuu_fixes --compare runs/kaggle_v82_ozertuu_fixes
  ```
- **Remote Kaggle RTX PRO 6000 deployment** (see [docs/TEAM_GUIDE.md](docs/TEAM_GUIDE.md) before pushing so we conserve weekly GPU hours and shared `5/day` team submissions):
  ```bash
  .venv/bin/python scripts/deploy_kaggle.py --slot b sync-code -m "v95: <change>"
  .venv/bin/kaggle datasets status cyberwinner/gga-agent-code-b   # wait for 'ready'
  .venv/bin/python scripts/deploy_kaggle.py --slot b push-kernel
  .venv/bin/python scripts/deploy_kaggle.py --slot b pull-output --archive v95
  ```

## Key Benchmark Milestones

| Version | Highlights | Offline Holdout (`24g` / `14g` / `10g`) | Kaggle Public LB |
| :--- | :--- | :--- | :--- |
| `v29` | Best early AutoPILOT baseline (`send_prev`, `0.25/0.12` wait) | `0.4501` (`14g`) | `0.156` |
| `v47` | AutoPILOT + `8k` trim + mouse-gated `turns` + steer | `0.4775` (`14g`) | `0.147` (`#59390989`) |
| `v57` | Expanded 24-game holdout (`14g` + `10g`) + sample solver dispatch | `0.4377` (`24g`) / `0.3728` (`14g`) | `0.326` (`#59402903`) |
| `v60` | Verified Coach stall guard (`_take_verified_coach_act`) | **`0.4898`** (`24g`) / `0.4814` (`14g`) | `0.313` (`#59417203`) |
| `ozertuu_ref` | Reference `StartStepAgent` / `QwenAgent` / `CtlTracker` baseline | `0.4561` / `0.4561` / `0.4562` | `0.367` (`#59476532`) |
| `v78` | Two-tier `core_engine.py` port + 5 menu/polarity/turn fixes | `0.4598` / **`0.4929`** / `0.4133` | `0.373` (`#59476370`) |
| **`v82`** | Unconstrained `2000+1000` Coach + `ACT_SECONDS=0.0` | `0.4701` / `0.4475` / `0.5017` (JSON) | **`0.400`** (`#59496168`, `#68`) |
| `v85` | `PROBE_OPEN_S=10.0` + `CtlState.dist(*args)` + `<350w` cue | `0.4616` / `0.4494` / `0.4787` (JSON) | `0.356` (`#59496161`) |
| `v93` | Paced `ACT_SECONDS=0.25` parity + safety fixes + `coach_menu_ops` | `0.3605` (`0.3752` JSON) / `0.4966` (`10g`) | **`0.380`** (`#59523730`) |
| `v94` | `v82` backbone + 5 surgical bugfixes (`20/24` nz, `0` rejects) | `0.4375` (`0.4575` JSON) / **`0.5097`** (`10g`) | `0.372` (`#59525603`) |
| `v95` | `v94` + `ACT_SECONDS=0.25`, `BIG_CHANGE=0.22`, `150/60s` timeouts, `COACH_THINK_FAST=1300` (`Slot B Kernel v16`; `0.25` hurt `10g` & `s.lead()` tuple error) | `0.3700` (`0.3847` JSON) / `0.3407` (`10g`) | Not submitted |
| `v96` | Restore `ACT_SECONDS=0.0`/`BIG_CHANGE=0.28`/`COACH_THINK=2000`, `s.lead()->Blob`, `protocol.py` `drag`/`scroll`, `V34_COACH_CACHE_FB`, `plan_stale_scene`, `on_reload`, md `_read_advice`, bare `def control` (`Slot B v17`; `0` rejects, `COACH=20`, `CTL=10`) | `0.4060` / **`0.4896`** / `0.2890` | `0.344` (`#59550354`) |
| `v97` | Background `warmup_bg()` from `t=0.2s`, candidate-scaled `opening_limit` (`2.8s` on 1-key openings) + `opening_dropped` guard, whole-frame `Controller.scene_still` (`Slot B v18`; `COACH=25`, `CTL=15`, **`0` rejects**, **`45.0%`** KV cache; `stay=1.0`, `lazer=0.432`, `cat_out=1.0`; hit `rainbow_dash` `>15s` `worked` bug) | `0.3743` / `0.3980` / `0.3411` | Not submitted |
| `v98` | Keep `warmup_bg()`, static-gated proven Game Over `self.worked` retry past `15s`, drop false `scene_still` stops, widen `opening_limit` (`4.0s`), add `_screen_is_menu` negation guard (`Slot B v19`; `0.4075` `10g`, `19/24` nz, `COACH=22`, `CTL=16`, `0` rejects; `[no-model]` `click 500 500` after `<1.5s` menus & `4`-step wait hurt `14g`) | `0.3280` / `0.2712` / `0.4075` | Not submitted |
| `v99` | Diagnostic `ready()` `2.5s` join + `static_steps>=2` retry on `v98` stack (superseded before run by `v100` clean reset) | Superseded | — |
| `v100` | Clean reset onto `v94` (`0.5097` `10g`) / `v82` (`0.400` LB) backbone (`0` rejects, `COACH=18`, `CTL_START=9`, `4/4` sample `100.0%` lag1) + keep surgical fixes (`lead->Blob`, `protocol drag/scroll`, `on_reload`, markdown/`_screen_is_menu`) + `CONVO_TRIM_AT=60000/4`, `REFLECT` lessons, stall-only `384px` Actor diff, flash `CTL_RESUME` (`Slot B v21`; `19/24` nz: `pulse=1.0`, `boing_kat=0.935`, `lovely=0.882`, `stay=0.810`, `cat_out=0.793`, `roads=0.724`) | `0.3818` / `0.4262` / `0.3196` | `0.334` (`#59595133`) |
| `v101` | Pure `v94` (`0.5097` `10g`) / `v82` (`0.400` LB) backbone (`44k/3` convo, `_new_game` on reload, clean `SYSTEM_PLAN`, single-frame Actor, `0` errors) + safe bugfixes (`lead->Blob`, `protocol drag/scroll`, markdown/`_screen_is_menu`, `150/60s` timeouts) + flash `CTL_RESUME` (`Slot B v22`; `16/24` nz: `dive=1.0`, `boing=1.0`, `pulse=1.0`, `roads=0.998`, `junojs=0.804`, `cat_out=0.793`, `captain=0.625`; hit `CTL_REJECT=1` `type` & `rainbow_dash=0.0` `>15s` Game Over) | `0.3830` / `0.4458` / `0.2952` | Not submitted |
| `v102` | `v101` + candidate-scaled `_open_probe_limit` (`4.0s`–`9.1s`, freeing `2-3`-key openings `11s` earlier) + one-shot `known_retry` (`self.worked` once after `static_steps >= 2`, `0.4..3.0s` on returning Game Over past opening window) | Pending push | — |

Full `v4`–`v94` benchmark log & tag history live in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

## Documentation

- [AGENTS.md](AGENTS.md) — AI coding assistant instructions, architecture map, and safety rules.
- [CONTRIBUTING.md](CONTRIBUTING.md) — Golden competition rules, purity scan, and commit workflow.
- [docs/TEAM_GUIDE.md](docs/TEAM_GUIDE.md) — First-time setup, quota coordination, trace debugging, and `v95+` targets.
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — Engine internals, module roles, and key `core_engine.py` parameters.
- [docs/BENCHMARKS.md](docs/BENCHMARKS.md) — Complete `v4`–`v94` progression and `14g` vs `10g` analysis.

## License

Released under the [MIT License](LICENSE).
