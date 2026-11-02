# Brick → existing box PPO: validation

Implemented 2026-10-21. **No training was executed.** The original 380-brick scene and latest-code reduced smoke both pass their actual JSON/wrapper checks; 51 core tests pass. This implements direct physical scoop/carry/deposit control, but does not demonstrate a learned task cycle.

## Implementation and preservation

- Numpy-only `excavator_core/brick_box.py`: oriented corners, supported/bucket-clear over-wall deposits, 10-sample persistence, revocable count and anti-repeat accounting, 57-D privileged observations, reward, flags and joint-target integration.
- `sim_isaac/brick_box_env.py`: one actual PhysX scene, fixed base, named DOFs, four direct rate actions integrated into unchanged position drives. No scripted dig/ACT, attachment, pose or velocity writes in `step()`. Only reset and explicit smoke fixtures restore poses.
- `learning/train_brick_box_ppo.py`: PPO, atomic paired model/VecNormalize/config checkpoints with hashes, compatible resume, frozen inference normalization and unique checkpoint run directories. Existing init destinations fail before scene startup. Resume checks brick count and reports a saved/CLI seed difference. `--max-wall-s` is available. Learning requires both `--train` and `BB_ALLOW_TRAIN=1`; neither was enabled.
- The wrapper enforces an external process-tree timeout and requires a fresh `summary.status=passed` as well as exit zero. Isaac shutdown can return zero after an internal failure.

All 50 protected non-interface baseline files match `runs/brick_box_baseline.json`. The prior **22,372 bytes** of `interface.py` remain identical; only `BB_*` constants were appended. The original excavator, LiDAR configuration, drive gains, materials, geometry, helpers and earlier uncommitted PPO tracker work are preserved. No installs or commits were made.

Default count is the original **380**, using the exact deterministic five-type original pile generation. Only explicit `--smoke-count` reduces it. The box is the unchanged `add_drop_zone(stage,4,3,1.5,wall_h=.8)` at `/World/DropZone`: 48 static collider panels, no bound panel physics material, visual pad without collider, ground as floor. No `/World/Box` is created.

**Observations are privileged simulator material states. LiDAR is present and read for diagnostics, not a policy input.** IMU and measured joints/effort are read too.

## Reset and design corrections

The dense original pile did not meet the draft's strict speed threshold after brief settling. With coordinator agreement, reset is a **stationary snapshot initialization, not proof of static equilibrium**: bounded settling, record pre-zero speed, reject nonfinite state, excessive OBB SAT penetration (> .03 m), ground penetration, box occupancy, insufficient bucket clearance or base drift, then zero brick/joint velocities once while preserving poses. Subsequent physics evolves freely. Actual supported/slow deposit persistence is still required.

Other corrections: support must reach ground or a grounded chain of still overlapping bricks; first-ever deposit alone resets shaping; initial shaping best equals initial potential; deposited bricks are excluded from shaping. Stack support uses projected AABBs and can under-credit tilted stacks; it is a geometric approximation, not contact-force proof. A revoked success may resume after the one-second terminal hold, which does not increment policy time. Base pose uses the existing articulation tensor link view because a second rigid view on that link is invalid in Isaac 6.2. The design document records these amendments.

## Commands executed

```powershell
$env:PATH='C:/anaconda3/Library/bin;'+$env:PATH
python -m pytest tests -q
python learning/train_brick_box_ppo.py --help
python learning/train_brick_box_ppo.py
python sim_isaac/smoke_brick_box.py --help
C:/isaacsim/python.bat -m pip show stable-baselines3 gymnasium
C:/isaacsim/python.bat -c "import sim_isaac.brick_box_env; import learning.train_brick_box_ppo"
```

Result: **51 passed (36 existing + 15 new)**; CLI, dry configuration, compile/import checks passed. Existing Isaac runtime provides SB3 2.9.0/Gymnasium 1.4.0. Reusing an existing init destination was checked and rejected before SimulationApp construction:

```powershell
C:/isaacsim/python.bat learning/train_brick_box_ppo.py --init-checkpoint runs/brick_box_smoke_headless2/init_1792580900355984600
```

Physical checks, always inference-only:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File tools/run_brick_box_smoke.ps1 -Gui -Steps 4 -Out runs/brick_box_smoke_gui_final -TimeoutSec 240
powershell -NoProfile -ExecutionPolicy Bypass -File tools/run_brick_box_smoke.ps1 -SmokeCount 24 -Steps 1 -Out runs/brick_box_smoke_headless_latest -TimeoutSec 150
```

| Evidence | Original 380 GUI | Latest 24 headless |
|---|---:|---:|
| JSON status / wrapper summary_passed | passed / true | passed / true |
| Process wall time | 109.10 s | 70.96 s |
| Zero/random/untrained policy samples | 4 each | 1 each |
| `check_env`, reset, forced truncation/hold/reset | pass | pass |
| Eight isolated joint ±response probes | pass | pass (≥50% effective target) |
| Exact-zero returned brick/joint velocities | pass | pass |
| Model timesteps / optimizer calls | 0 / 0 | 0 / 0 |
| Model parameters / normalization | unchanged | unchanged |
| Policy final deposit count | 0 for all | 0 for all |
| Max sampled base drift | 5.31e-6 m / 2.07e-5 rad | 3.51e-6 m / 8.54e-6 rad |
| LiDAR final read | 24,265 points | 24,229 points |

Each run's `summary.json`, `process_status.json`, `stdout.log` and `stderr.log` are under the named ignored run directory. PPO learn/train, Tensor backward and Adam step are patched to raise. Before/after model SHA256 is `acd2786212b72ee974a0fd682f737ca5cd3f784c746f0db58f1809e3d0f95e16`; untrained paired checkpoint save/load also preserves it.

Original-380 reset recorded residual speed **.279361 m/s** and maximum OBB penetration **.001930 m** before the one-time zero initialization. All eight actual isolated responses below use only that joint at ±.2 for .4 s. Targets include limit/lead clipping; all measured responses are ~97–107% of effective target. Full q/targets, limits, named DOF indices and measured effort are in `isolated_joint_responses`.

| Joint | Target − / measured − (rad) | Target + / measured + (rad) |
|---|---|---|
| boom | −.036000 / −.034984 | .036000 / .038567 |
| stick | −.072000 / −.073353 | .072000 / .074004 |
| bucket | −.108000 / −.108049 | .108000 / .108019 |
| cab | −.079200 / −.077246 | .079200 / .077175 |

Fence/deposit probes reuse one existing brick as an explicit fixture outside `step()`, then reset the full scene. The dropped brick rests at z .0992246 m versus half-height .0992250; first still/credit samples are 13/22 (10 consecutive samples). Initial-inside and held-above-rim fixtures are rejected. The strengthened latest fence probe launches at 2 m/s, records near-impact speed 1.99667 m/s, and requires the leading oriented corner outside the **outer** face: observed minimum x **5.532329 ≥ 5.53 m**, not merely a centroid-inside check. Physical fixture credit is not policy success.

Historical failures are retained: `brick_box_smoke_headless` hit the invalid second rigid view; `brick_box_smoke_gui_original{,2,3}` failed strict reset validation. `original3`'s exit-zero-only result was mistakenly reported as passing and immediately corrected; its JSON says failed. The successful original run is **`brick_box_smoke_gui_final`**. Historical `headless2` commanded `[.2,0,0,.2]`, so its near-zero stick/bucket changes were expected, not failed commands.

A small latest-code GUI regression (`brick_box_smoke_latest`, 49.75 s) also passed S1–S3 changes; bounded asynchronous viewport capture produced no file. **No PNG artifact is claimed.**

## Usage and limits

Run `tools/run_brick_box_smoke.ps1` for the original scene; explicitly add `-SmokeCount 24` for a lighter smoke. `-Gui` opens the GUI. Default CLI prints configuration and exits without learning. To create a separately requested untrained original-scene checkpoint:

```powershell
C:/isaacsim/python.bat learning/train_brick_box_ppo.py --headless --init-checkpoint runs/brick_box_init --max-wall-s 180
C:/isaacsim/python.bat learning/train_brick_box_ppo.py --headless --resume runs/brick_box_init --predict-steps 8 --max-wall-s 180
```

These two usage examples were not executed here; paired save/load was tested inside the smoke. Training remains a separate opt-in decision. Reward weights, goal count and support tolerances are provisional. No convergence, learned full scoop/carry/deposit, long-horizon reliability, LiDAR-only control or sim-to-real claim is made. Existing Visual C++/legacy Gym/RTX motion-BVH warnings remain; protected runtime/sensor configuration was not changed to suppress them.