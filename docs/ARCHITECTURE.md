# Architecture Guide

This repository implements a pure-generalist visual VLM agent for the Kaggle **Generalist Gaming Agent (GGA)** benchmark.

## High-Level Request & Episode Flow

```mermaid
flowchart TD
    Obs["Game Observation (JPEG frame + info + last_action)"] --> Wrapper["src/agent.py -> sample_solvers/dispatch.py"]
    Wrapper -->|"Public sample game & GGA_ENABLE_SAMPLE_SOLVERS=1"| Solver["sample_solvers/*.py (4 sample games)"]
    Wrapper -->|"Unseen game (or holdout GGA_ENABLE_SAMPLE_SOLVERS=0)"| Switch{"GGA_ENGINE"}
    Switch -->|"core (default v78+)"| Start["StartStepAgent (core_engine.py)"]
    Switch -->|"autopilot (legacy v4-v77)"| Legacy["AutopilotAgent (gga_agent/agent.py)"]

    Start -->|"Opening menu / on_start_gate <= PROBE_OPEN_S (15s)"| O1["o1_agent.py TwoTierAgent + Scene probes"]
    Start -->|"Gameplay active"| Qwen["QwenAgent._step() (core_engine.py)"]

    Qwen -->|"Async background thread (COACH_THINK=2000)"| Coach["CoachConvo + BackgroundCoach"]
    Coach -->|"Parses SCREEN, LEARNED, PLAN, MODE, ACT, CODE"| Advice["_read_advice()"]
    Advice -->|"CODE: python fn"| Ctl["CtlTracker + Controller (pixel blob control)"]
    Advice -->|"MODE: turns + mouse op"| Turn["turn_hold settle/live-exit loop"]
    Advice -->|"SCREEN matches menu + ACT"| Menu["One-shot coach_menu_ops recovery"]
    Qwen -->|"Between Coach replies (ACT_SECONDS=0.0)"| Actor["Fast Actor VLM + parse_program() 0-999 DSL"]
```

## Active Module Map (`GGA_ENGINE=core`, default `v78+`)

| Component | Path | Responsibility |
| :--- | :--- | :--- |
| Submission entrypoint | `src/agent.py` | Exposes `Agent`, selects `StartStepAgent` (default `"core"`) or legacy `"autopilot"`. |
| Dual-track dispatcher | `src/sample_solvers/dispatch.py` | Routes the 4 public sample games to `src/sample_solvers/*.py`; routes every unseen game (`GGA_ENABLE_SAMPLE_SOLVERS=0` during holdout) to `core_engine.StartStepAgent`. |
| **Core two-tier engine** | `src/gga_agent/core_engine.py` | **Main brain (`v78`–`v94`):** `FlashNextBackend`, `CoachConvo`, `BackgroundCoach`, `CtlTracker`, `CtlState`, `ctl_trial`, `Controller`, `QwenAgent`, and `StartStepAgent` (`Agent`). |
| Start/menu pixel detector | `src/gga_agent/o1/o1_agent.py`, `o1_perception.py`, `o1_actions.py`, `o1_pickers.py` | Resolution-independent grid `Scene` diffs, ink-based menu state tracking (`_menu_state`), and `starter_options()` clicking/key probing (`PROBE_OPEN_S = 15.0`). |

## Key Tunables in `src/gga_agent/core_engine.py`

Measured across `v78`–`v94` Kaggle experiments (current `v94` values):

| Constant / Parameter | `v94` Value | Role & Empirically Measured Effect |
| :--- | :--- | :--- |
| `FlashNextBackend.timing["ACT_SECONDS"]` | `0.0` | Sync actor inter-step delay (`0.0` matches `v82`'s `0.400` LB; `0.25` in `v83`/`v93` reduced `14g` coverage). |
| `COACH_THINK` / `PLAN_MAX_TOKENS` | `2000` / `1000` | Unconstrained Coach reasoning & response length (`v82` `0.400` LB, `v94` `0.5097` `10g`). Capping `<350 words` (`v84`/`v85`) or tightening `<1600` (`v89`) regressed generalization. |
| `PROBE_OPEN_S` | `15.0` | Seconds `StartStepAgent` may probe opening menus/loading screens before yielding fully. |
| `BIG_CHANGE` | `0.28` | Scene change threshold (using polarity-flip safe `min(delta, inv_delta)`) resetting `CtlTracker` & `coach_reply_can_act`. |
| `TURN_SETTLE_S` / `TURN_SETTLE_MAX_S` | `0.8` / `3.0` | Settle window in `MODE: turns`; exits early once post-`TURN_QUIET_S` mean diff exceeds `TURN_LIVE_EPS = 0.008` or screen hits `MENU_SCREEN_RE`. |
| `_TB_TIP` | Appended to `SYSTEM_ACT` & `SYSTEM_PLAN` | Turn-based/grid HUD planning cue (removing it in `v92`/`v93` dropped `14g` sharply). |

## Legacy Modules (`GGA_ENGINE=autopilot`, `v4`–`v77`)

Retained cleanly for backwards compatibility and unit test coverage (`tests/test_agent_unit.py`, `tests/test_autopilot.py`, `tests/test_dsl.py`, `tests/test_gemma_server.py`):

- `src/gga_agent/agent.py`, `autopilot.py`, `dsl.py`, `gemma_server.py`, `lifecycle.py`, `perception.py`, `protocol_utils.py`, `vlm_client.py`.

## Offline Kaggle Runtime (`kaggle/`)

- [`kaggle/submission_runner.py`](../kaggle/submission_runner.py): Stages uploaded dataset code (`gga-agent-code` / `gga-agent-code-b`), launches `SGLang` on **NVIDIA RTX PRO 6000** serving `Intel-Qwen3.8-Flash-Next-W4A16-AutoRound` + `albucino-Qwen3-8-flash-next-drafter` offline (`enable_internet: false`), runs 4 sample + 24 holdout benchmarks when not a competition rerun, and starts `GGAInferenceServer` during scored submissions.
- [`kaggle/kernel-metadata.json`](../kaggle/kernel-metadata.json): Slot A Kaggle runner config (`cyberwinner/gga-agent-runner`). Slot B (`cyberwinner/gga-agent-runner-b`) is generated cleanly by `scripts/deploy_kaggle.py --slot b`.
