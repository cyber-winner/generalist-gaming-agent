# Generalist Gaming Agent (GGA)

A pure-generalist real-time VLM + AutoPILOT browser gaming agent developed for the Kaggle **Generalist Gaming Agent** competition. No game-specific solvers, heuristics, or per-title branches are used anywhere in the agent.

## Architecture

The runtime uses a three-layer asynchronous design operating strictly on raw browser screenshots, game briefs, and control metadata:

- **System 0 (`src/gga_agent/perception.py`)**: Visual telemetry (`VisualMetrics`, `compute_visual_metrics`), saliency extraction (`find_salient_targets`), normalized `0-999` grid overlays (`annotate_grid_999_jpeg`), multi-frame trails (`ScreenTrail`), and resolution-independent `MenuMemory` (`96x60` layout matching for start/menu replay).
- **System 1 (`src/gga_agent/agent.py`, `src/gga_agent/dsl.py`, `src/gga_agent/vlm_client.py`)**: Fast non-blocking Actor querying a local OpenAI-compatible VLM server (`Intel-Qwen3.8-Flash-Next-W4A16-AutoRound` + `albucino-Qwen3-8-Flash-Next-drafter` via SGLang, with earlier iterations on Gemma-4 12B/31B) and compiling structured `0-999` DSL actions (`compile_dsl`).
- **System 2 (`src/gga_agent/vlm_client.py`, `src/gga_agent/autopilot.py`)**: Asynchronous Thinking Coach (`AUTOPILOT_COACH_EXT`) generating strategy guidance and optional AutoPILOT visual micro-control programs (`Controller`, `trial_controller`) with effect/stagnation validation.
- **Lifecycle & Protocol (`src/gga_agent/lifecycle.py`, `src/gga_agent/protocol_utils.py`, `src/gga_agent/gemma_server.py`)**: Episode start/reset/end-screen handling, negation-aware control parsing (`controls_mention_mouse`), opener modality checks (`_opener_or_unstuck_action`), and local inference server utilities.

## Repository Layout

```text
.
├── src/
│   ├── agent.py                  # Submission entrypoint
│   └── gga_agent/
│       ├── agent.py              # Main Agent loop, MenuMemory, Actor/Coach coordination
│       ├── autopilot.py          # AutoPILOT Controller synthesis & sandboxed execution
│       ├── dsl.py                # 0-999 normalized action DSL parser & compiler
│       ├── gemma_server.py       # Local VLM server wrapper / health helpers
│       ├── lifecycle.py          # Episode lifecycle, end/start/menu transitions
│       ├── ozertuu_core.py       # StartStepAgent / QwenAgent / CtlTracker two-tier engine (default v78+)
│       ├── o1/                   # Menu detection, start candidates, and visual telemetry helpers
│       ├── perception.py         # VisualMetrics, ScreenTrail, MenuMemory, overlays
│       ├── protocol_utils.py     # Control/protocol parsing (e.g. controls_mention_mouse)
│       └── vlm_client.py         # Actor & Coach prompt construction and VLM client
├── kaggle/
│   ├── kernel-metadata.json      # Kaggle notebook configuration (NvidiaRtxPro6000)
│   └── submission_runner.py      # Offline Kaggle runner + SGLang launcher + holdout evaluator
├── scripts/
│   ├── analyze_run.py            # Per-episode latency and lag telemetry analyzer
│   ├── deploy_kaggle.py          # Dataset sync + Kaggle kernel push helper
│   └── run_local.py              # Local evaluation runner
├── tests/
│   ├── test_agent_unit.py
│   ├── test_autopilot.py
│   ├── test_dsl.py
│   ├── test_gemma_server.py
│   └── test_ozertuu_v78.py
├── pyproject.toml
├── .gitignore
└── LICENSE
```

## Benchmark & Leaderboard Progression

Measured on the 14-game offline holdout suite (unless noted) and official Kaggle Public Leaderboard submissions:

| Version | Backend / Highlights | Holdout Mean (Normalized) | Kaggle Public LB |
| :--- | :--- | :--- | :--- |
| `v4` | Early Gemma-4-31B System 0+1+2 baseline | `0.3052` (14/14) | — |
| `v9` | Gemma-4-31B + `0-999` DSL + reticle + Coach cooldown | `0.4331` (14/14) | `0.043` |
| `v12` | Gemma-4-31B-QAT + fixed wait + 1-tick effect attribution | `0.6415` (6/6) | `0.114` |
| `v18` | Gemma-4-31B tuned baseline | `0.4106` (14/14) | — |
| `v19` | `Qwen3.8-Flash-Next` + MTP drafter + AutoPILOT (`1500` think) | `0.3978` (14/14) | `0.126` |
| `v28` | `Qwen3.8` + AutoPILOT + loop/idle/2x-death guards | `0.4181` (14/14) | `0.141` |
| `v29` | Best offline 14g & Public LB baseline (`send_prev` + `0.25/0.12` wait) | **`0.4501`** (14/14) | **`0.156`** |
| `v34` | AutoPILOT + `s.lead()` trajectory tuning | `0.3831` (14/14) | — |
| `v36` | Menu hints + `CODE: none` flying/rotation guard + `800px` test | `0.3847` (14/14) | — |
| `v38` | `MenuMemory` instant click replay + `1024px` + rich Actor prompt | `0.3363` (14/14) | — |
| `v39` | `v29` prompt/cadence/think core + `MenuMemory` + negation/opener guards | `0.2418` (14/14) | — |
| `v40` | `0.40s` static wait, `confirmed_menu` gate, clean key extraction, `move` steering | `0.2421` (14/14) | — |
| `v41` | `v29` Actor prompt/`send_prev` + `896px` + `0.28/0.10` wait + Coach `temp=0.25` + `v40` fixes | `0.3061` (14/14) | — |
| `v42` | `800px` Actor + `0.32/0.08` wait + 1-img fast moving turns + full brief/diffs + Coach `temp=0.25` | `0.4270` (14/14) | `0.154` |
| `v43` | Fix Actor deadline race + `noop_streak` unstuck dead-code + `0.36s` `800px` wait | `0.4042` (14/14) | — |
| `v44` | Sparse cell-DFS + JPEG `draft` (`p50ms` down to `18–81ms`, `roads=1.000`, `blarglike=105st`) + `0.28/0.08` `800px` wait | `0.3706` (14/14) | — |
| `v45` | `0.33/0.10` `800px` wait + restore `% 3`/`step>=5` `send_prev` + `MenuMemory`/`confirmed_menu`/DSL recovery | **`0.4689`** (14/14) | `0.120` |
| `v46` | Experiment: `700` think cap + non-thinking post-`CODE: none` + `0.31/0.08` wait (9 truncations & lost deep Strategy/Platformer thinking; reverted) | `0.3418` (14/14) | — |
| `v47` | Restore `v45` core + `8k` trim + mouse-gated `MODE: live \| turns` + heading steer (`roads=1171`, `dive=4`, `pulse=1.0`, `terraform=0.193`) | **`0.4775`** (14/14) | `0.147` (`#59390989`) |
| `v48` | Experiment: `2.4k` full-history image trim (broke KV reuse & Strategy `captain=0.031`), `0.45s` `turns` settle, 3-tick auto-exit, pitch/rotation burst rule | `0.3850` (14/14) | — |
| `v49` | Experiment: `0.65s` `turns` settle + `uses_keyup` `CODE: none` + `v48` pitch burst + 2D shooter `CODE:` (`radius_raid=0.360`, `roads=1.0`, `falling=0.480`, `turns` & pitch burst still throttled `dive/bridge/captain/reverse`) | `0.3497` (14/14) | — |
| `v50` | Experiment: `ask_reflect`/`reflections` + `cycle_warning` + prompt additions (`dive/falling/pulse` regressed vs `v47`; reverted) | `0.3206` (14/14) | — |
| `v51` | Clean `v47` (`0.4775`) core + surgical `trap_keys` & `WASD 'a'`/`hero's` key parsing + mouse-only `turns` gate (`not candidate_keys`) + 2D `s.lead()` shooter `CODE:` + 15-tick idle controller exit | `0.4618` (14/14) | — |
| `v52` | Clean `v51` + silent `intro_wait_s` AutoPILOT gate (`controls_intro_wait_s`), `s.moving()` shooter fallback, `<350 words` / `1300` think cap (`Arcade=1.0`, `Shooter=0.269`, `reverse=0.526`) | `0.4233` (14/14) | — |
| `v53` | Experiment: `16k/3` CoachConvo caused `6` truncations (`max_in=18k`); `scene_shifted` & discrete `tap` hijack dropped `bridge`/`glitched` (`boing=0.935`, `falling=0.480`, `keep` crash guard fixed `off_line`) | `0.3525` (14/14) | — |
| `v54` | Restore `CoachConvo(8k, 2)` & `1500` think cap (`Coach trunc=1`, `boing=1.0`, `bridge=1.0`); `17–20s` Coach stalls + dir-key block on `MODE: turns` held `terraform=0.0`/`reverse=0.053` | `0.3023` (14/14) | — |
| `v55` | Fast non-thinking `c#00` warmup orientation + `1100` think cap, explicit 4-way arrow/WASD grid gate on `MODE: turns`, live 2-action oscillation unstuck (`_vlm_oscillation_streak`) | Superseded in queue by `v56` | — |
| `v56` | Dual-track upgrade (`dosjan`-learned + `4` MIT sample solvers): wide-gap `8s/3s/NOW` Coach frame history, `896px` gridded `CHANGES` diff (`_GRID_LAYER_CACHE`), `REFLECT:`/`ScreenTrail`/`score_history`/`title`/`genre` wired to Actor+Coach, `scroll`/`clear` DSL, reload learning preservation, `1024px`/3-img Coach warmup, SGLang crash watchdog, isolated `sample_solvers` dispatch (`GGA_ENABLE_SAMPLE_SOLVERS=0` on holdout) | Cancelled in queue | — |
| `v57` | `v56` + expanded holdout (**24 unseen non-trivial games**) + `protocol_utils` fixes: `cat_out=1.0`, `junojs=1.0`, `rainbow_dash=1.0`, `backspace=1.0`, `pulse=1.0`, `bridge=1.0`, `roads=0.856`, `boing=0.613`, `radius=0.520`, `stay_off_the_line=0.511`, `terraform=0.229`, `glitched=0.250` (`0.3728` 14g baseline); 4 sample solvers `100%` lag1 (`1.8–25.8 ms`) | `0.4377` (24/24) / `0.3728` (14g) | **`0.326`** (`#59402903`) |
| `v58` | `a387` 5-check pixel-verified Coach stall guard (`_take_verified_coach_act`: request snapshot `<2.1` pixel diff, `<=12s` from request frame, crop & noop verified), auto-exit false `MODE: turns` on live motion (`step_diff>=2.5`), and snappy post-turn-3 static wait budget (`<=0.70s`) — `21/24` non-zero (`falling=0.480`, `stay=1.0`, `boing=1.0`, `captain=0.406`, `dive=0.333`, `reverse=0.474`), 4 sample solvers `100%` lag1 (`1.8–26.0 ms`) | `0.4564` (24/24) / `0.4370` (14g) | `0.306` (`#59405398`) |
| `v59` | Startup-cooldown `screen_noops` clear (`_startup_noop_cleared`), consecutive `MODE: turns` live-exit guard, static-gated Coach repeat fallback, `'a'`/`speeds up`/`switch space` key fixes, plus `(e.g. wait 300)` Actor prompt experiment (Actor `wait` weakened live action games `falling_down`/`stay_off_the_line`/`rainbow_dash`; `lovely_drive=0.314`, `terraform=0.193`, `super_section=0.166` improved) | `0.3789` (24/24) / `0.3789` (14g) | — |
| `v60` | Restore `v58`'s `0.4564` `ACTOR_SYSTEM_PROMPT`/`AUTOPILOT_COACH_PROMPT` and `<=0.70s` post-turn-3 unescaped wait while retaining `v59`'s startup NOOP reset, consecutive `MODE: turns` exit guard, static repeat gate, `protocol_utils` fixes + off-rerun `GGA_TRACE_STDERR=1` holdout telemetry (`dive=1.0`, `junojs=0.825`, `bridge=0.667`, `rainbow=1.0`, `radius=0.600`, `roads=0.774`, `stay=1.0`, `lazer=0.321`) | **`0.4898`** (24/24) / **`0.4814`** (14g) | `0.313` (`#59417203`) |
| `v61` | Trace-driven generalist upgrade from `v60` stderr logs: live `probe_stats` (`_extract_effect_tokens`, `dead_inputs`, `untried_keys`, `effect_summary`) + `score_alert`, `static_steps>=10 & noop_streak>=10` hover-`move`/drag sweep (`falling_down=1.000`, `starship=0.262`, `boing=0.935`, `roads=0.786`), stale Actor discard (`_pop_fresh_actor`), opposing clause trim (`parse_actor_reply`); early Section 1 hijack & unqualified `dead_inputs` regressed `pulse`/`radius_raid`/`lovely_drive`/`dive_and_pick` | `0.4298` (24/24) / `0.4085` (14g) | — |
| `v62` | Surgical fix for `v61` regressions while keeping `v61` wins: require a `>=2.0%` working peer in `GameState.dead_inputs`, unlock `opening_escaped` on `CoachAdvice` `playing` screens, restore `v60` Section 1 repeat rules so active `AutoPILOT` controllers & keyed games never hijack, and scope dead-click `_reflex_explore_action` hover/drag sweep post-controller (`backspace=1.0`, `pulse=1.0`, `junojs=0.912`, `stay=0.822`, `roads=0.792`, `reverse=0.684`, `lazer=0.432`, `terraform=0.181`) | `0.4832` (24/24) / `0.4317` (14g) | — |
| `v63` | Trace-driven fixes from `v62` stderr logs: match `game_over` (`_`) + hyphenated screens in `_MENU_SCREEN_RE` (`_turn_hold` exit on `game_over`), add pure-generalist pause-toggle trap detection & active-play `pause_guard` (`_note_pause_key`, `_guard_pause_action`), record `step_diff >= 1.5` early feedback into `probe_stats`, require `opening_escaped` for dead-click `# 1d` sweep, and keep `probe_queue` offline/pre-escape only (`junojs=1.0`, `backspace=1.0`, `pulse=1.0`, `bridge=0.667`, `reverse=0.684`, `radius=0.320`) | `0.4512` (24/24) / `0.4018` (14g) | — |
| `v64` | Fix stale `[paused]` bypass in `_guard_pause_action` (allow single unpause only on static screen `>=3s`, scrub `_paused_overlay` on `step_diff >= 2.5`), require positive score before Coach `playing` unlocks `opening_escaped`, and remove `# 1d` start-menu spam (`super_section=0.332`, `boing_kat=1.000/103`, `pulse=1.000/66`, `falling_down=0.480`, `terraform=0.193`, `captain=0.344`; zero-score gate blocked `dive_and_pick` escape) | `0.4226` (24/24) / `0.4074` (14g) | — |
| `v65` | Refine `v64`: unlock `opening_escaped` on Coach `playing` when `score > 0 or opening_diff >= 1.2 or static_steps < 4` (`dive_and_pick=0.667`, `boing=1.0`, `pulse=1.0`, `backspace=1.0`, `falling=0.480`, `lazer=0.432`), track `_last_non_dir_key` (`<=5s`) + Coach `paused` unpause key, prefer directional keys in `pause_guard` | `0.4704` (24/24) / `0.4316` (14g) | — |
| `v66` | Experiment: `24k` Coach KV trim + Mamba cache `64` + `KEEP_PREFIX_THINK=1` (`700` think clipped Turn-2 `CODE`), deferred non-intro `CODE` install, `menu_replay` pause guard, `stalled_untried_probe` | `0.4243` (24/24) / `0.4209` (14g) | — |
| `v67` | Restore `1100` think + `t>=7s` `CODE` gate + duplicate `>=3s` `score_history` (`falling=0.480`, `boing=1.0`, `pulse=1.0`, `rainbow=1.0`, `stay=1.0`, `backspace=1.0`, `bridge=0.667`; Turn-2 truncations hurt `dive`/`junojs`/`radius`) | `0.4367` (24/24) / `0.3946` (14g) | — |
| `v68` | Header-only `confirmed_menu`, unconditional `>=3s` `pause_guard` cooldown, pure-mouse deferred `CODE`, `900` think (`dive=1.0`, `roads=1.0`, `pulse=1.0`, `backspace=1.0`, `super_section=0.335`; `900` clipped 4 Turn-2 calls) | `0.4367` (24/24) / `0.4264` (14g) | — |
| `v69` | Experiment: `1100` think + `KEEP_PREFIX_THINK=0` + `CODE: keep` `no controller active` `ctl_note` nudge (`junojs=0.947`, `boing=0.935`, `stay=1.0`; nudge overwrote working Actor runs on `backspace`/`dive_and_pick`) | `0.3707` (24/24) / `0.3174` (14g) | — |
| `v70` | Restore Mamba-16 + `8k` Coach trim (`1100` think, `KEEP_PREFIX_THINK=0`), remove `CODE: keep` `ctl_note` nag, add `60s` `_ctl_quick_deaths` recovery cooldown for `600s` runs (`roads=1.0`, `bridge=1.0`, `pulse=1.0`, `backspace=1.0`, `cat_out=1.0`, `junojs=1.0`, `stay=1.0`, `boing=0.903`) | `0.4700` (24/24) / `0.4529` (14g) | — |
| `v71` | Compound-sequence `_action_keys` pause guard (`super_section=0.446`), `fast_ctl_due` (`3.5s` gap at `t>=7s`, `radius=0.440`), `24s` Coach timeout (`0` drops), `10s` Coach interval (saturated Coach `+50%` thinking calls, hurting Actor games) | `0.4018` (24/24) / `0.3696` (14g) | — |
| `v72` | External Claude Sonnet 5 audited fixes (`scene_change` `CtlTracker` reset, transient-error `CoachConvo` memory preservation, pure-mouse stall probes, declining-score probes, directional probe alternation, `20s` / `A <-> B` controller eject; `dive_and_pick=1.0`, `rainbow_dash=1.0`, `boing_kat=1.0`, `falling_down=0.480`, `reverse=0.684`, `lazer_car=0.432`, `terraform=0.181`) + Slot B multi-runner deployment | `0.4553` (24/24) / `0.4196` (14g) | — |
| `v73` | Combine `v72` Claude-audited fixes + `v71` pause guard/`fast_ctl_due`/`24s` timeout with `v70`'s `15s` Coach interval (`GGA_COACH_INTERVAL_S=15.0`); restored `pulse=1.0` & `out>=640` clips (`27 -> 18`), `21/24` non-zero (`menu_replay` stalled `rainbow_dash`/`bridge_the_gap`) | `0.4266` (24/24) / `0.4131` (14g) | — |
| `v74` | Block learned `pause_keys` inside Python `Controller` execution (`_step_controller`) and avoid false `_ctl_quick_deaths` strikes on scoring `>6s` repeat loops (`boing_kat=0.903`, `rainbow_dash=0.857`, `pulse=0.938`, `bridge=0.667`; `pause_guard` still deadlocked `super_section` after `[resumed]` header scrub) | `0.4271` (24/24) / `0.4033` (14g) | — |
| `v75` | Pure `ozertuu/gga-agent-0-351` alignment A/B: raise live Actor wait (`0.10 -> 0.27s`, static `0.45s`), unlock `40k` / `keep_pairs=3` Coach KV prefix & `1800+950` thinking/output budget (`temp=0.6`, `top_p=0.95`, `KEEP_PREFIX_THINK=1`, `quality=90`), preserve helper `def`s in `extract_controller_source`, and add compact turn-based/grid HUD tactics (`Slot A`) | Cancelled in queue | — |
| `v76` | Merge `v75` + Claude-audited `worktree-v75-fix` & `v74` trace repairs (`0` deadlocks across all 24 games; `pulse=1.0`, `boing_kat=1.0`, `rainbow_dash=1.0`, `junojs=1.0`, `captain_katamov=0.344`, `lazer_car=0.327`, `radius_raid=0.200`, `reverse=0.579`; `1800+950` think budget & `KEEP_PREFIX_THINK=1` slowed Coach `p50=9.52s / p90=25.79s`, dropping `falling_down`/`super_section`/`stay_off_the_line`) | `0.4290` (24/24) / `0.3961` (14g) | `0.337` (`#59452786`) |
| `v77` | Restore fast Coach (`950+700`, `KEEP_PREFIX_THINK=0`, `14k/2` trim, `allow_think=False` `<6.5s`, `<300 words`), Event `0.33s` Actor wait (`wait_vlm_skip` dropped `17.1% -> 2.8%`, `<=150ms` `20 -> 52`, Coach `103` calls `3.73s p50`), `1`-img moving priority, `800px` warmup, `wait<=2500ms`, timer filter, pre-jump invalidation (`bridge=1.0`, `stay=0.672`, `starship=0.262`, `radius=0.240`; `950` think + `20s` stalled-CODE burn clipped `pulse`/`reverse`/`falling`) | `0.4220` (24/24) / `0.3829` (14g) | **`0.351`** (`#59456771`) |
| `ozertuu_ref` | Verbatim `ozertuu/gga-agent-0-351` (`scriptVersionId=378721190`) `StartStepAgent` / `QwenAgent` / `CtlTracker` baseline on Slot A (`Kernel v73`; `ACT_SECONDS=0.25`, `COACH_THINK=2000`, `PLAN_MAX_TOKENS=1000`, `44k` stateful `CoachConvo`, `21/24` non-zero) | `0.4561` (24/24) / `0.4561` (14g) | `0.367` (`#59476532`) |
| `v78` | Port `ozertuu_core.py` + `o1/` into `src/gga_agent/` + 5 fixes: hold-mouse start guard (`bridge_the_gap` `0 -> 1.0`), menu flicker hysteresis & `worked` distance gate, `BIG_CHANGE=0.28` + `min(delta, inv_delta)` polarity-flip protection, live-motion `turn_hold` auto-exit, indented import handling in `ctl_compile`, `ACT_SECONDS=0.0`, `COACH_THINK=1400`, `PLAN_MAX_TOKENS=850`, `<350w` cue (`captain=1.0`, `cat_out=1.0`, `backspace=0.75`, `glitched=0.50`, `radius=0.40`, `21/24` nz) | `0.4598` (24/24) / **`0.4929`** (14g) | **`0.373`** (`#59476370`) |
| `v79` | Experiment: early `t=1s` background Coach during start probes, `ctl_running` menu guard, `1100+800` + `<250w` budget (`coach_reads_menu` poisoned early on `boing`/`rainbow`/`stay`) | `0.3165` (24/24) / `0.3156` (14g) | — |
| `v80` | Exact `v78` base + `ctl_running` menu protection + `notes_asked_t < menu_since` gate (fixed `falling_down=1.0`, `stay=0.96`, `lovely_drive=0.902`, `dive=0.667`; `2250` cap still stalled Coach fallbacks on `pulse`/`rainbow_dash`/`bridge`) | `0.4154` (24/24) / `0.4744` (14g) | — |
| `v81` | Experiment: `v80` + `1200+800` Coach budget & `<280w` above `Reply in...` (`rainbow=1.0`, `roads=1.0`; over-throttled `captain`/`pulse`/`stay`/`lovely_drive`) | `0.3749` (24/24) / `0.3574` (14g) | — |
| `v82` | `v80` base + restore unthrottled `COACH_THINK=2000`, `PLAN_MAX_TOKENS=1000`, remove word limit, `75s`/`35s` HTTP timeouts, `ACT_SECONDS=0.0` (**new all-time 24g JSON best** `0.4701`, `0.5017` 10g; `dive=1.0`, `rainbow=1.0`, `stay=1.0`, `pulse=0.625`, `junojs=0.704`, `radius=0.520`; `terraform` threw `CtlState.dist` TypeError) | **`0.4701`** (24/24) / `0.4475` (14g) | **`0.400`** (`#59496168`, `#68`) |
| `v83` | A/B vs `v82`: toggle `ACT_SECONDS=0.25` (fewer Coach turns `13 vs 18`; hurt `bridge_the_gap`/`dive_and_pick`/`backspace`/`radius_raid`, helped `junojs=0.990`/`pulse=1.0`) | `0.3999` (24/24) / `0.3538` (14g) | — |
| `v84` | `v82` + flexible `CtlState.dist(*args)` fix + `v78` bottom `<350w` focus cue (`COACH=33`, fixed `terraform`/`lovely_drive=0.843`, `<350w` regressed `rainbow_dash`/`backspace`/`radius_raid`/`dive_and_pick`) | `0.3756` (24/24) / `0.4110` (14g) | — |
| `v85` | A/B vs `v84`: lower `PROBE_OPEN_S=10.0` for 5s earlier Coach+Actor handoff (`+0.0860` over `v84`; all-time best `analyze_run.py` reader `0.4616`, `21/24` nz, `0` `CTL_REJECT`s; `backspace=1.0`, `pulse=1.0`, `rainbow=1.0`, `reverse=0.211`, `lazer=0.324`) | `0.4616` (24/24) / `0.4494` (14g) | `0.356` (`#59496161`) |
| `v86` | Combine `v82`'s unthrottled `2000+1000` Coach prompt with `v85`'s `PROBE_OPEN_S=10.0` & flexible `CtlState.dist(*args)` (`ACT_SECONDS=0.0`, `Slot B Kernel v11`; removing `<350w` dropped Coach calls `34 -> 20`, `CTL_START=6`, `first_coach=24.2s`; `super_section` idled on blank `[LOADING ...]` screen) | `0.3422` (24/24) / `0.3267` (14g) | — |
| `v87` | `v86` + `turn_hold` / `sopwith_back` fixes: skip `turn_hold` when `SCREEN:` reads menu/mode cards, and lower post-`TURN_QUIET_S` live-motion exit threshold to `TURN_LIVE_EPS=0.008` (`Slot A Kernel v76`; eliminated `sopwith_back` `14.2s` `turn-wait` freeze; `cat_out=1.0`, `dive_and_pick=1.0`, `stay=1.0`, `junojs=0.861`, `reverse=0.263`, `radius=0.480`, `lazer=0.324`, `COACH=18`) | `0.4334` (24/24) / `0.4463` (14g) | — |
| `v88` | Combine `v85` (`0.4616`, `<350w` bottom cue, `PROBE_OPEN_S=10.0`, `dist(*args)`, `2000+1000`, `ACT_SECONDS=0.0`) + `v87`'s verified `turn_hold` menu & `TURN_LIVE_EPS` fixes (`Slot B Kernel v12`; `junojs=1.0`, `rainbow=1.0`, `stay=1.0`, `pulse=0.938`, `lazer=0.324`, `COACH=27`; `super_section=0.0` missed `on_menu` on dark `[LOADING ...]` frame `< MIN_INK`, `captain=0.031`) | `0.4286` (24/24) / `0.3885` (14g) | — |
| `v89` | `v88` + `COACH_THINK=1600`, `PLAN_MAX_TOKENS=900` (`Slot A Kernel v77`; `lovely=0.882`, `rainbow=1.0`, `pulse=0.750`, `captain=0.406`, `radius=0.400`, `COACH=28`; tightening `<2000+1000` still weakened `dive`/`lazer`/`stay`) | `0.3955` (24/24) / `0.3909` (14g) | — |
| `v90` | Restore `v88` (`2000+1000`, `<350w` bottom cue, `PROBE_OPEN_S=10.0`, `dist(*args)`, `turn_hold` fixes) + single-digit key parse fix (`tap 2` / `hold 2`) + dark `< MIN_INK` loading-frame `StartStepAgent` probe fallback (`Slot B Kernel v13`; `0` `CTL_REJECT`s, `COACH=39`, `CTL_START=12`, `19/24` nz, `4/4` sample `100%` lag1; `backspace=1.0`, `boing=1.0`, `pulse=1.0`, `rainbow=1.0`, `roads=1.0`, `stay=0.847`, `cat_out=0.828`, `junojs=0.602`; `captain=0.031`, `super_section=0.0`) | `0.4366` (24/24) / `0.4108` (14g) | — |
| `v91` | `v90` + `PROBE_OPEN_S=6.0` vs `10.0` (`Slot A Kernel v78`; `0` `CTL_REJECT`s, `COACH=36`, `CTL_START=21` `+75%`, `20/24` nz, `4/4` sample `100%` lag1; helped `lazer_car=0.432`, `stay=1.000`, `lovely=0.471`, `super_section=0.187`; `temp=0.6` variance & `dive_and_pick=0.333`/`roads=0.731`/`pulse=0.750`/`backspace=0.500`/`radius=0.160` lowered mean; `sopwith_back` trace exposed `_ctl_advice` missing `scr_menu` guard) | `0.3963` (24/24) / `0.3487` (14g) | — |
| `v92` | `v90` + `kindasomethin` (`0.415`) clean runtime parity (remove `coach_reply_can_act=False` discard on `BIG_CHANGE`, remove `5s` `''` controller kill, remove `ctl_trial` dry-run reject, restore `TURN_SETTLE 1.2/4.0`, lean `SYSTEM_ACT` without `_TB_TIP`) + `scr_menu` guard in `_ctl_advice` (`Slot B Kernel v14`; `COACH=30`, `CTL=14`, `0` rejects, `4/4` sample `100%` lag1; `super_section=0.314`, `captain=0.406`, `rainbow=1.0`, `cat_out=0.793`, `stay=0.768`; `pulse=0.125`/`falling=0.0`/`bridge=0.0`/`reverse=0.0`/`roads=0.548` pulled `14g`) | `0.3214` (24/24) / `0.2235` (14g) | — |
| `v93` | Full `kindasomethin` (`0.415`) engine parity (`ACT_SECONDS=0.25`, `BIG_CHANGE=0.22`, `PROBE_OPEN_S=15.0`, `TURN_SETTLE 1.2/4.0`, unconstrained `2000+1000` prompt without `<350w`/`_TB_TIP`, no `allow_actions` suppress/`5s` kill/`ctl_trial`) + our verified `v78`/`v90` safety fixes (`StartStepAgent`, polarity-flip, digit keys, `dist(*args)`, `scr_menu` `_ctl_advice`, one-shot `coach_menu_ops`) (`Slot A Kernel v79`; **`0.4966` 10g**, `COACH=22`, `CTL=9`, `0` rejects, `4/4` sample `100%` lag1; `boing=1.0`, `cat_out=1.0`, `junojs=1.0`, `stay=1.0`, `lovely=0.902`, `captain=0.375`, `super_section=0.231`; `ACT=0.25`+`15s` reduced `30s` `14g` Coach count on `bridge`/`falling`/`pulse`/`reverse`) | `0.3605` (24/24) / `0.2632` (14g) | `PENDING` (`#59523730`) |
| `v94` | `v82` (`0.400` LB `#68` winner) exact backbone (`ACT_SECONDS=0.0`, `COACH_THINK=2000`, `PLAN_MAX_TOKENS=1000`, no `<350w` cap, `PROBE_OPEN_S=15.0`, `BIG_CHANGE=0.28`, `TURN_SETTLE 0.8/3.0`, `_TB_TIP` on both `SYSTEM_ACT`/`SYSTEM_PLAN`, `coach_reply_can_act=False` on `BIG_CHANGE`, `ctl_trial` dry-run) + ONLY the 5 verified bugfixes (`CtlState.dist(*args)`, `TURN_LIVE_EPS=0.008` + `scr_menu` `_turn_advice`, digit keys + dark `< MIN_INK` loading probe, `scr_menu` `_ctl_advice` + no `5s` `''` kill, one-shot `coach_menu_ops`) (`Slot B Kernel v15`; **`0.5097` 10g all-time best**, `0.4575` 24g JSON, `0.4202` 14g, `20/24` nz, `COACH=15`, `CTL=8`, `0` rejects, `4/4` sample `100%` lag1; `backspace=1.0`, `boing=1.0`, `pulse=1.0`, `rainbow=1.0`, `roads=1.0`, `stay=1.0`, `cat_out=0.828`, `junojs=0.630`, `lovely=0.471`, `captain=0.406` via `coach-menu`, `super_section=0.200`) | `0.4375` (`0.4575` JSON 24/24) / `0.4202` (14g) | `PENDING` (`#59525603`) |

## Version History Note

Git tags `v4` through `v19` and `v21` through `v94` reconstruct the chronological evolution directly from archived Kaggle run snapshots (`v4`–`v38`) and active workspace releases (`v39`–`v94`). Early bootstrap versions `v1`–`v3` (prior to local run archival) and unarchived intermediate run `v20` are not included in the tag history.

## Setup & Local Usage

Requires Python `3.12` (see `pyproject.toml`):

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e . pytest
pytest -v
```

Syntax check and dual-slot Kaggle deployment (`--slot a` / `--slot b`):

```bash
python -m py_compile kaggle/submission_runner.py src/gga_agent/*.py scripts/deploy_kaggle.py
python scripts/deploy_kaggle.py --slot a sync-code && python scripts/deploy_kaggle.py --slot a push-kernel
```

## License

Released under the [MIT License](LICENSE).
