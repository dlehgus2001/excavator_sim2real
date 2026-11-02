# Continuous excavation implementation and brief validation

Date: 2026-10-21. Baseline: `50d3abd`. Coding dispatch: `task_bb62aab61dc8` /
`ctx_e6a636d11f7d`. Design rationale remains owned by the retained designer/reviewer session.

The implementation imports, all 36 core tests pass, a 1,024-step PPO rollout/update/export completes,
and bounded **real Isaac** runs exercise the existing 380-brick scene and existing front OS1 LiDAR.
**There is no trained tracking or scooping success claim.** The smoke PPO's deterministic actions
are below the emulated dead zone, so its applied rate commands are zero. A separate DLS oracle
demonstrates nonzero articulation motion. No complete excavation cycle was observed.

## Files delivered

| File | Implemented behavior |
|---|---|
| `excavator_core/interface.py` | 71 appended lines defining only new `CX_*` constants; original contents retained |
| `excavator_core/terrain_target.py` | Latest-observation elevation/support, rolling scan confidence, open/close morphology, component/plane/ROI scoring, H/S/F selectors, rejection counters |
| `excavator_core/waypoints.py` | FK bucket-axis pitch, shortest-angle error, IK-checked pre-dig goal, cylindrical three-point references, arrival/progress metrics |
| `excavator_core/tracker.py` | 38-D observation, Eq.2 reward terms, batched FK/actuator model, seeded auto-reset env, DLS oracle, numpy deterministic MLP inference |
| `excavator_core/motion.py` | Shared EMA/dead zone/rate mapping, single-source authority, two-zero-tick handoff, watchdog, lead/limit clamps, Fixed Dig/Dump, chunk/replay interfaces |
| `excavator_core/mission.py` | Pure OBSERVE/MOVE/DIG/CARRY/DUMP scheduler, failure/completion transitions, existing-style brick heuristics |
| `learning/train_tracker_ppo.py` | Bundled SB3 vector adapter/PPO, reward and loss logging, finite/change/save-load smoke checks, provenance/config |
| `learning/export_policy.py` | Actor + normalization export to numpy NPZ, optional 1,000-observation parity check |
| `learning/eval_tracker.py` | Reproducible task bank and separate DLS/PPO measurements; configurable evaluation deadline |
| `sim_isaac/_boulder_scene.py` | Protected teleop helper import shim, restoring argv and SimulationApp in `finally`; never calls teleop main |
| `sim_isaac/run_continuous_excavation.py` | Existing-scene mission/task modes, shared tracker deployment, bounded simulation, renderer resume probe, logs/status/errors |
| `tools/run_bounded_smoke.ps1` | Hidden launcher, outer process-tree timeout, stdout/stderr/process status capture |
| `tools/replay_target_selection.py` | Offline H/S/F replay from saved non-pickled terrain arrays |
| `tools/audit_continuous.py` | Protected-path/prefix guard, artifact/log integrity and policy hash manifest |
| `tests/test_continuous.py` | 12 core contract tests in addition to the original 24 |
| `docs/continuous_excavation_design.md` | Implementation status and dispatch-specific smoke scope updated; original rationale retained; pitch-error example sign corrected |

No installs were required. Core uses only standard Python and numpy; torch/SB3 stay in `learning/`.
The package's existing explicit `excavator_core` packaging includes these new modules without a
`pyproject.toml` change.

## Commands and evidence

Run from the repository root. Generated evidence is under git-ignored `runs/`; it is intentionally
not committed as source. `runs/continuous_audit.json` aggregates JSON statuses, numerical-log checks,
the protection audit and the exported policy SHA-256.

```powershell
$env:PATH = 'C:\conda_envs\exc_core;C:\conda_envs\exc_core\Library\bin;C:\conda_envs\exc_core\Scripts;' + $env:PATH
C:\conda_envs\exc_core\python.exe -m pytest tests --override-ini addopts= -q

& C:\isaacsim\python.bat learning\train_tracker_ppo.py --timesteps 1024 --n-envs 8 --seed 0 --out runs\tracker_smoke
& C:\isaacsim\python.bat learning\export_policy.py --run runs\tracker_smoke --verify

C:\conda_envs\exc_core\python.exe learning\eval_tracker.py --dls --tasks 10 --seed 123 --max-steps 200 --write-tasks runs\tasks_P01-P10.json --out runs\dls_eval_smoke.json
C:\conda_envs\exc_core\python.exe learning\eval_tracker.py --policy runs\tracker_smoke\policy.npz --tasks 10 --seed 123 --max-steps 200 --out runs\ppo_eval_smoke.json

powershell -NoProfile -ExecutionPolicy Bypass -File tools\run_bounded_smoke.ps1 -RunArgs '--headless --tracker ppo --policy runs/tracker_smoke/policy.npz --terrain lidar --select-s 8 --max-sim-s 10 --max-wall-min 2' -Out runs/isaac_ppo_lidar_final -TimeoutSec 180
powershell -NoProfile -ExecutionPolicy Bypass -File tools\run_bounded_smoke.ps1 -RunArgs '--headless --mode tasks --tracker ppo --policy runs/tracker_smoke/policy.npz --tasks-file runs/tasks_P01-P10.json --max-sim-s 5 --max-wall-min 2' -Out runs/isaac_ppo_tasks_final -TimeoutSec 180
powershell -NoProfile -ExecutionPolicy Bypass -File tools\run_bounded_smoke.ps1 -RunArgs '--headless --mode tasks --tracker dls --tasks-file runs/tasks_P01-P10.json --max-sim-s 8 --max-wall-min 2' -Out runs/isaac_dls_tasks_smoke -TimeoutSec 180
powershell -NoProfile -ExecutionPolicy Bypass -File tools\run_bounded_smoke.ps1 -RunArgs '--tracker ppo --policy runs/tracker_smoke/policy.npz --terrain lidar --select-s 8 --max-sim-s 10 --max-wall-min 2' -Out runs/isaac_gui_lidar_smoke -TimeoutSec 180

C:\conda_envs\exc_core\python.exe tools\replay_target_selection.py runs\isaac_ppo_lidar_final\log.npz --out runs\selector_replay_final.json
C:\conda_envs\exc_core\python.exe tools\audit_continuous.py
git diff --check
```

### Core tests

`runs/core_tests.txt`: **36 passed in 1.23 s**, including the original 24 unchanged tests. Coverage:
batched FK vs protected FK/chain at 1e-9, FK pitch convention, wrap-aware midpoint/carry height,
pre-dig IK, observation layout, finite/reset/limit behavior, dead-zone/braking/bonus reward terms,
authority/watchdog/zero/lead semantics, Fixed Dig stage/hold/timeout behavior, ACT chunk contract,
mission transitions, temporal confirmation/margin/dropout/far replacement, noisy cone stability,
drop-zone exclusion, rolling confidence and a hand-computed numpy MLP.

The cone test integrates scans with 0.05 m height noise and 10% cell dropouts through the actual rolling
TerrainMap; it does not replace rolling confidence with single-frame zero/one values.

### Tiny PPO and export

`runs/tracker_smoke/{smoke_status.json,export_status.json,config.json,progress.csv,model.zip,vecnormalize.pkl,policy.npz}`:

- Bundled torch `2.11.0+cu130`, SB3 `2.9.0`, CPU, eight environments × 128 steps = **1,024 transitions**.
- Three PPO epochs, 2×256 Tanh actor/critic, batch 1024, learning rate 1e-4 and remaining paper defaults.
- Parameters finite and changed. Loss finite: 4507.85547; value loss 9023.71908;
  approximate KL 4.48243e-5. These are pipeline observations, not convergence evidence.
- Deterministic model save/load max action difference **0**; inference finite.
- Numpy export vs SB3 deterministic inference on 1,000 env observations: max action difference
  **1.3038516e-8**, below 1e-5.
- Training/checking took about 0.83 s inside Python, excluding interpreter imports. No 100k or 2M
  training was run. The paper default remains 80×128 = 10240 transitions per rollout; only smoke
  environment count was overridden.

`runs/dls_eval_smoke.json` and `runs/ppo_eval_smoke.json`, seed 123, ten tasks, 200-step/10 s deadline:

| Tracker | Completed | Mean recorded time | Mean terminal error |
|---|---:|---:|---:|
| DLS oracle | 10/10 | 2.64 s | 0.60049 m |
| Tiny PPO | 0/10 | 10.00 s (timeouts) | 2.30672 m |

The end tolerance is the documented scaled 0.625 m. DLS results are not PPO results. The ten task
definitions are saved in `runs/tasks_P01-P10.json` and reused by Isaac.

### Real Isaac: existing brick scene and OS1, headless

Final evidence: `runs/isaac_ppo_lidar_final/{summary.json,log.npz,terrain_frames.json,stdout.log,stderr.log,process_status.json}`.

- Actual Isaac 6.2.0, 380 existing helper-spawned bricks, existing ground/drop zone and existing
  excavator USD. All four DOFs resolved by name, base aligned/pinned and the existing gains reused.
- Existing front OS1 at world **(12.688, 0, 3)**, existing 10° pitch and 512×10 Hz profile; no sensor
  modifications. 78 scans over an eight-second selection window, around 24k points/scan.
- Selected raw target **(5.788, -0.900, 0.5112) m**; IK-checked executed pre-dig goal
  **(6.4584, -1.0183, 2.00045) m**. Raw target is 2.74396 m from the remaining brick centroid,
  inside the original pile base radius and outside the drop disk plus margin. This is a geometric
  diagnostic, not proof of a productive digging location or a height-estimation accuracy measurement.
- OBSERVE → MOVE at 7.9 s; **41 finite PPO inference/command submissions**; process exited 0 at the
  ten-second simulation bound, without outer timeout. Wall time 86.65 s including startup/shutdown.
- Raw PPO max absolute action **0.00849301**; **all applied commands zero** after the shared 0.08
  dead zone. Maximum joint tracking error **0.00237665 rad**, nominal-model tip RMS divergence
  **0.00454589 m**, final divergence **0.00423016 m** therefore describe a near-static hold.
- Two zero ticks precede the MOVE source's first accepted application at 7.95 s; E6 records this.
- Explicit probe: 12 physics steps without rendering, then 12 rendered warm-up steps → **24,430
  LiDAR points**. This verifies resumed data availability; it does not establish timestamp freshness
  or a completed post-dump re-observation cycle.
- Status `bounded_stop`; MOVE unfinished; DIG/CARRY/DUMP not visited; captured/delivered **0/0**.

Initial short-window evidence is retained separately at `runs/isaac_ppo_lidar_smoke/`: a two-second
window ended normally as `no_target` after 19 real scans. Rejection counters show fragmentation and
local fit/score rejection, rather than a LiDAR failure. The final run used the paper's eight-second
selection window. No thresholds or protected sensor settings were weakened to obtain a target.

### Real Isaac: paired PPO and moving DLS diagnostics

`runs/isaac_ppo_tasks_final/`: no bricks or LiDAR in task mode; P01 runs five simulated seconds,
**100 finite PPO control steps**, process exit 0 / no timeout. Raw max action 0.0113363, applied
commands zero. P01 terminal error 1.94275 m, unfinished. Max joint error 0.00269532 rad, nominal-model
tip RMS 0.00614586 m. This is additional inference/hold evidence, not motion success.

`runs/isaac_dls_tasks_smoke/`: same saved bank, eight simulated seconds, **160 DLS control steps**,
nonzero applied command max approximately **1.0**. P01/P02/P03 complete in 1.000/2.883/1.983 s with
terminal distances 0.61963/0.61914/0.61129 m; P04 is interrupted by the overall bound at 3.07315 m.
P05–P10 were not attempted. Max measured joint tracking error **0.0175019 rad**, nominal-model tip
RMS divergence **0.138697 m**, final divergence 0.125410 m. Process exit 0, no timeout, finite state
and two-zero-tick handoffs. This is the useful nonzero-motion error diagnostic; it uses **DLS**, not PPO.

E2 is computed online from the applied command stream through the nominal first-order rate model
(same timestep/limits as training), aligned with post-step articulation measurements. It is not a
contact/payload validation, and the summary aggregates across task segments where applicable.

### GUI and offline selection replay

`runs/isaac_gui_lidar_smoke/` exited 0 after a ten-second simulation bound (~52.6 s wall time),
selected a target and ran 41 finite PPO steps. `gui_state.json` and `gui_scene.png` capture the actual
Isaac window: excavator, bucket above the drop zone, brick pile and ground were visible. The capture
was during initial scene/settling; it is a brief scene sanity check, not a watched full digging cycle
or a 60-second scoop inspection. GUI and headless numerical outcomes are reported separately.

`runs/selector_replay_final.json`, final headless 78-map sequence, final selector code:

| Selector | Output fraction | Adjacent-valid XY jumps >0.1 m | Mean adjacent XY |
|---|---:|---:|---:|
| Highest H | 0.96154 | 15 | 0.04614 m |
| Spatial S | 0.38462 | 8 | 0.49755 m |
| Temporal F | 0.62821 | 0 | 0 m |

Retention can emit a temporal target when no per-frame spatial target exists. Output coverage on
real bricks is substantially below the paper's soil result; the table establishes observed behavior
on this sequence only. Local per-filter rejection counts remain in `terrain_frames.json`.

## Protection and compatibility audit

`runs/continuous_audit.json` reports:

- Protected path diff vs `50d3abd`: **empty**, including assets, sensors, geometry, existing demo,
  existing tests, setup/readme/project rules and bootstrap/teleop scripts.
- Original `interface.py` is an identical prefix after checkout newline normalization;
  `git diff --numstat` is **71 insertions, 0 deletions**, and all newly assigned names start `CX_`.
- Existing source files are never rewritten by the scene shim. Runtime assertions verify the same
  SimulationApp instance is reused, `sys.argv` and the original app class are restored, and teleop
  `main()` is not called. Default helper parser values remain available (380 bricks).
- All recorded numeric control arrays are finite; terrain unknown cells intentionally remain NaN.
- `git diff --check` is clean. Existing tests pass without Isaac/torch.

The earliest process-wrapper receipts have `exit_code: null` because PowerShell released the native
handle before reading the code; their simulation summaries/logs are retained. The launcher was
corrected to retain that handle. All final paired/headless/GUI/DLS receipts record exit 0 and no
timeout. Bundled Gym emits a numpy-2 maintenance warning and Isaac emits existing VC++ runtime,
interface-version, USD/deprecation and MotionBVH warnings; no infrastructure failure blocked the
final runs. Nothing was silently replaced with mocks, truth terrain, different sensors or installs.

## Paper adaptations and remaining limits

PPO is the waypoint tracker, target selection is deterministic, and **ACT is absent**. DIG is
explicitly labeled the paper's **Fixed Dig substitution**, using the paper feedback form with the
design's joint-space entry/pull/curl/lift targets. Chunk/replay hooks are interfaces, not learned ACT.
No brick teleop demos or ACT training data were invented.

Other documented adaptations remain: joint angles/rates replace hydraulic cylinders, paper distances
use κ=2.5, the protected map stays at 0.20 m cells, training uses numpy kinematics plus lag/dead-zone
randomization, and fixed dump is a specified interpretation. These are not an exact reproduction of
the paper's robot, soil, actuator dynamics or learned digging skill.

Fixed Dig/Dump and the complete scheduler are tested in core, but actual DIG/contact/scooping,
CARRY/DUMP completion, delivery and multi-cycle re-observation remain unverified. Truth mode bins
brick centers (+0.15 m); sparse center-only data can fail the designed point-support/morphology gates
and must not be treated as a guaranteed target oracle. Target z error vs an actual surface remains
unmeasured. Longer training, threshold adaptation and GUI tuning of digging targets belong to
separately requested follow-up work with the retained designer's review.
