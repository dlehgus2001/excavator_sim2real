# Brick → box with end-to-end PPO on the physical Isaac scene — minimal design

Status: **DESIGN ONLY** (2026-10-21). Nothing is trained. The implementation may build the training entrypoint
and checkpoint/resume, but must **never call `model.learn()`, backprop or an optimizer step** (user's decision).
Only an inference smoke test is allowed, and it claims nothing about whether the task is learned.
This replaces the "PPO waypoint tracker + scripted/ACT dig" split. The prior tracker work (`tracker/motion/waypoints/
mission/terrain_target.py`, `learning/*tracker*`, `CX_*` in `interface.py`, uncommitted) is **left untouched**. Its
numpy kinematic actuator proxy is **not reused** (review P2-1 found its actuator lag does not match Isaac).

## 1. Sources (local PDFs → git-ignored `outputs/papers/pp{7,10,11,12}.txt`, `=====PAGE n` markers)
Page numbers are PDF page indices ([11]: same as printed; [7]: printed = 21180 + n).
- **[11]** Molaei et al., *Data-driven rock capture … model-free RL*, Autom. Constr. 185 (2026) 106869. PPO (p.4;
  SB3, p.7) outputs **joint-speed** commands in [-1,1], scaled by per-joint maxima (p.6). Uses 3 arm joints; cab and
  tracks are not actuated (p.5). The 17-D observation has joint pos/speed/force, bucket, **rock CoM from the
  simulator** and goal, plus cab pitch/roll, normalised to [-1,1] (p.5–6, Table 2). The "guiding" reward = −rock–goal
  distance, −energy τ·q̇, −Δaction, −tilt, plus a goal reward, with no motion phases (p.6–7). Goal = proximity + tilt
  (p.6). Episodes are truncated when the rock leaves the workspace or at max length (p.7). 60 Hz (p.7). About 8 M
  steps → success ≈ 0.8 (p.8). The bucket is pre-positioned (p.11, App. A). Authors' limitations: privileged rock CoM
  (p.10); no failure/timeout penalty; history and curriculum suggested (p.11).
- **[12]** Werner et al., *Size Doesn't Matter: Material-State RL*, arXiv:2609.12677. Rewards come from the **simulated
  material state** (p.6 §IV-D). Progress is paid **only against the best-so-far distance** to suppress exploits from
  "transient unsupported" states (p.6–7). Also: an action penalty and a curriculum (p.6), timeout + workspace-bound
  termination (p.7 §IV-E), PPO γ .99, λ .95, clip .2 (p.7), and terrain observed only while the shovel is high (p.4).
- **[10]** Zhao et al., *From Target Selection to Digging*, arXiv:2609.29750. The PPO tracker has 4 actions
  (3 cylinder speeds + swing rate), a 38-D observation including the previous action, obs normalisation and a
  256×2 MLP (p.4). Weights: Δa² .05, a² .01, step .001 (p.4). Digging is ACT, not RL (p.3); this design removes that
  split. Zero command at handoff (p.6).
- **[7]** Shin et al., IEEE TASE 22 (2025): PPO in a Gym env (p.8), step + terminal reward (Eq. 8, p.7), normalised
  inputs (p.6), tanh actions clamped to safe ranges (p.7). Its actions are abstract FEE angles; only the reward
  structure is borrowed.

**Our adaptations (not from papers):** a pinned base and 4 joints including the cab (pile and box are at different
azimuths); rate actions integrated into the **unchanged** position drives; a 10 Hz policy (`CONTROL_HZ`); deposit in
the existing box instead of [11]'s goal point (which counts holding the rock near the goal, i.e. hovering, as success;
here hovering earns nothing); the deposit metric (§5); reset snapshots; and "no reachable brick left" → **terminated**
(where [11] uses truncate, p.7), so the value function is not bootstrapped past a dead end.

## 2. Files (new unless noted) and the code to leave alone
| File | Content |
|---|---|
| `excavator_core/brick_box.py` (**numpy only**) | `BoxSpec`, brick corners, deposit tracker, obs builder, reward, termination, action→target integration |
| `excavator_core/interface.py` (append `BB_*`) | constants with tags; keep the existing uncommitted `CX_*` diff |
| `sim_isaac/brick_box_env.py` | `BrickBoxEnv(gymnasium.Env)`: scene, PhysX I/O, calls core |
| `learning/train_brick_box_ppo.py` | SB3 PPO config, checkpoint/resume, training **guarded off** |
| `sim_isaac/smoke_brick_box.py` | the only runtime check allowed (§9) |
| `tests/test_brick_box.py` | Isaac-free (§10). Baseline today is **36 passed** (CLAUDE.md's 24 is stale) |

Do **not** edit `collect_boulder_demo.py` (including `add_drop_zone`), `sim_sensors.py`, `_bootstrap.py`, the
assets, the `DRIVE_*` gains or the `LIDAR_*` settings. Reuse the helpers via `_boulder_scene.load_scene_helpers(app)`
(`make_pile`, `random_quats`, `make_brick_material`, `spawn_bricks`, **`add_drop_zone`**, `BoulderIO`) and
`_bootstrap` (`load_api`, `align_base_z`, `pin_base_to_world`, `set_arm_drive_gains(I.DRIVE_*)` before
`world.reset()`). SB3 and gymnasium are **not in the system Python**. Check the bundled `<ISAAC>\python.bat -m pip
show stable-baselines3 gymnasium`. If either is missing, ask the coordinator; do not install on your own.

## 3. Scene (one physical env, headless, `physics_dt = 1/60`)
- Ground, gravity, dome light, excavator USD, `align_base_z(BASE_Z_V1)`, `pin_base_to_world`, drive gains exactly as
  in `collect_boulder_demo`. Wheels are held.
- Bricks: `BB_N_BRICKS = 24` `[SIM/TODO]`, deterministic 5 types (layout_scale .189, mult 1.5, 3 kg, friction .7,
  longest side ≈ 0.57 m) in a small `make_pile` at `PILE_NOMINAL` xy (4,−3). Paths stay `/World/Boulders/bNNN`.
  Keep the half-extents per brick for the metric.
- **Box = the existing drop zone, unchanged.** Call `add_drop_zone(stage, 4.0, 3.0, 1.5, wall_h=0.8)`, which is
  exactly `collect_boulder_demo`'s argparse defaults (`DROP_NOMINAL` xy). Its actual collision layout, from source:
  - `pad`: a visual disk (r 1.5, 0.04 thick, **no collider**). The floor is the ground plane at z = 0.
  - 48 static `Cube` panels (CollisionAPI, no RigidBody) whose centres sit on radius 1.5. Each is 0.236 m tangential
    × **0.06 m thick** × 0.8 m high, so neighbours overlap into a closed 48-gon fence. The inner faces are at apothem
    **1.47 m**, the top at **z = 0.8**.
  - The metric uses `BB_BOX_R_IN = 1.5 − 0.03 = 1.47` and `BB_BOX_WALL_TOP = 0.8`, derived and tagged `[SIM: add_drop_zone
    defaults]`.
  - The smoke test reads the 48 panel transforms back and asserts they match these numbers.
  - The fence is static and has no physics material bound (as in source); do not add one.
- **Sensors stay present.** The front-tripod `OusterSim` is created as with `--lidar` (all `I.LIDAR_*` unchanged) and
  read every `BB_LIDAR_READ_EVERY` steps for info only. The IMU and `read_joints` are kept. The asset server needs
  internet; if it is unavailable, report `info["lidar"]="unavailable"`.

## 4. Action contract (4-D, physical)
`a ∈ [-1,1]^4` in `JOINT_NAMES` order (boom, stick, bucket, cab), with `rate = a ⊙ BB_RATE_MAX`, where
`BB_RATE_MAX = CX_RATE_MAX_POS = (.45,.90,1.35,.99) rad/s [FIT ep_0044]`. For each of `ACTION_REPEAT = 6` substeps:
`q_tgt ← clip(q_tgt + rate·dt, JLIM)`, then **anti-windup** `q_tgt ← clip(q_tgt, q_meas ± BB_TGT_LEAD = 0.15 rad)`
`[SIM]`, then `apply_action(ArticulationAction(joint_positions=q_tgt, joint_indices=arm))` with DOFs found **by
name**. PhysX drives (1.6e7/2.5e4, max 2e5) produce the motion, and contact can stall a joint. The **measured** q,
q̇ and effort feed the observation. There is no action filter; smoothness comes from the reward.

## 5. Honest deposit metric (core; cylindrical, from the existing geometry)
For brick *i* (pose p, quat q, half-extents h), take its 8 world corners `c = p + R(q)(±h)`. Let ρ(c) be the
horizontal distance to the box centre (4,3). Brick *i* is **settled-in-box** at step t iff all of the following hold:
1. **Footprint (orientation-aware):** `max_corners ρ ≤ R_IN − ε` (ε = .02). A brick straddling or rotated across the
   fence fails.
2. **Height:** centroid z < WALL_TOP, and min corner z ≥ −ε (on the ground or stacked; nothing tunnelled through).
3. **At rest:** |v| < .05 m/s and |ω| < .2 rad/s (batch view `get_velocities`).
4. **Not carried:** every corner is > `BB_BUCKET_CLEAR_M = 1.1` from the bucket segment (FK pivot→tip; 1.9 m wide
   bucket). A brick resting in a lowered bucket counts as hovering, so the policy must withdraw the bucket to get
   credit.
5. **Entered over the fence:** a per-brick flag `over_wall` comes from the last control step when the centroid was
   outside the footprint: true iff that step's min corner z > WALL_TOP − ε. A brick pushed or tunnelled through the
   fence was at ground level then, so the flag stays false.
6. **Not initially in box:** bricks inside at reset are excluded for the episode. Reset validation rejects such
   states anyway.
7. **Persistence:** 1–6 must hold for `BB_SETTLE_STEPS = 10` consecutive control steps (1 s). Credit is **not
   latched**: `D_t` is the current count, so a brick knocked out loses credit.

The task metric is `D_final`, taken after `BB_FINAL_SETTLE = 60` physics steps holding `q_tgt`. The existing
`count_delivered` (centroid radius only) is weaker and only logged for comparison. "In bucket" (cavity radius 1.4,
z > .25, as in `count_captured`) feeds only shaping and info and is never success.

## 6. Observation contract (float32, 57-D, fixed order; normalisation constants live in core)
q boom/stick/bucket → [-1,1] (3) · cab sin,cos (2) · measured q̇ ÷ RATE_MAX (4) · lead (q_tgt−q) ÷ TGT_LEAD (4) ·
measured effort ÷ DRIVE_MAX_FORCE (4; zeros + `info["effort_ok"]=False` if unavailable) · previous action (4,
[10] p.4) · bucket cavity xyz in the base frame ÷ 8 m + bucket pitch sin,cos (5) · box centre − cavity ÷ 8 m (3) ·
**privileged:** 8 nearest non-deposited bricks, centroid − cavity ÷ 8 m, sorted by distance and zero-padded (24) ·
n_in_bucket/N, D_t/N, n_escaped/N (3) · t/T (1).

Cab roll/pitch ([11] p.6) are dropped because they are identically zero with a pinned base; the IMU is read for
info only. **Disclosure:** brick poses are PhysX ground truth, the same privilege as [11]'s rock CoM (p.4; a
limitation by the authors' own account, p.10). **LiDAR is not a policy input.** Later, the 24-D block can be replaced
with `lidar.py`/`LidarMap` pile features, or kept only for an asymmetric critic. `info["privileged_obs"]=True`
always.

## 7. Reset, reward, termination
**Reset (safe).** At construction: spawn, settle 200 steps (as in `collect_boulder_demo`), snapshot the brick poses.
Each `reset(seed)`:
1. Restore the snapshot plus a rigid whole-pile shift of ≤ .2 m and a yaw of ≤ 15° (no new overlaps). Zero all
   velocities.
2. Arm = `START_ARM` ±.05 and cab = `start_cab` logic (bucket on empty ground beside the pile) ±.15. Set q̇ = 0 and
   `q_tgt = q`. The robot is not pre-positioned at the pile (unlike [11] p.11).
3. Settle 30 steps, then validate: no NaN, max brick speed < .05, no brick within ρ < R_IN + .3, no brick within
   BUCKET_CLEAR, base drift < 1e-3 m.
4. On failure, retry 3×, then `world.reset()` + re-snapshot. If it still fails, raise.

**Reward per control step** (`BB_REWARD_W`, `[TODO]` unless cited):
- `10·(D_t − D_{t−1})`: oscillation nets zero, and knocking a brick out costs as much as a deposit earned.
- Guiding best-so-far progress ([11] p.6 + [12] p.6–7), with no phases:
  `Ψ = .3(1 − clip(d_reach/2)) + max_{i∈bucket}[.3·clip(Δz_i/1) + .4·clip(1 − ρ_i/ρ_i⁰)·1[min z_i > WALL_TOP]]`
  and `r_Ψ = 2·max(0, Ψ − Ψ_best)`. When D increases, set `Ψ_best ← Ψ` so the next cycle can earn again. Shaping
  per cycle (≤ 2) stays below one deposit.
- Penalties: −.01‖a‖², −.05‖Δa‖², −.001 per step ([10] p.4); −1e-7·|τ·q̇| ([11] p.6, scale TODO);
  −.1·‖lead/TGT_LEAD‖² above .5 (stall); −1 per newly escaped brick (r > 9 m from the cab axis or z < −.5).
- `terminated`: `D_t ≥ BB_GOAL_COUNT` (default 1 `[TODO]`; +10). NaN/blow-up (−10, then the next reset rebuilds).
  Bucket tip z < −.3 (−5). Base drift > 1e-3 m (an error flag). No reachable non-deposited brick (0).
- `truncated`: only `t ≥ BB_EPISODE_STEPS = 600` (60 s; the value is bootstrapped and there is no penalty, although
  [11] p.11 suggests one).
- `info`: D_t, D_final, in_bucket, escaped, reward_terms{}, base_drift_m, max_brick_speed, lidar count, effort_ok,
  privileged_obs.

## 8. Training entrypoint (built, **not run**)
`SimulationApp` first, then the env, then `DummyVecEnv([env])` → `VecNormalize`. Settings: `PPO("MlpPolicy",
net_arch=[256,256], n_steps=2048, batch_size=256, n_epochs=5, γ .99, λ .95, clip .2, lr 3e-4, max_grad_norm .5)`
(γ/λ/clip per [10] p.4 and [12] p.7; the rest `[TODO]`). `--init-checkpoint DIR` saves the **untrained** model,
VecNormalize and a config/seed JSON. `--resume DIR` does `PPO.load(…, env)` + `VecNormalize.load`, and a
`CheckpointCallback` is wired up. `model.learn()` runs only with `--train` **and** `BB_ALLOW_TRAIN=1`; otherwise the
script prints the config and exits 0. This dispatch never sets either. [11] needed about 8 M steps (p.8), so real
training is a separate decision.

## 9. Smoke test (the only runtime allowed): `smoke_brick_box.py --headless --policy {zero,random,untrained}`
JSON goes to `runs/brick_box_smoke/` (git-ignored). Each check passes or fails on numbers:
1. `check_env`. ≥ 2 episodes × ≤ 150 steps per policy, plus one forced mid-episode reset. Every reset validates.
2. obs (57,), float32, finite; rewards and every `reward_terms` value finite; flag types correct.
3. **Frozen base:** base_link drift ≤ 1e-3 m / 1e-3 rad over all steps.
4. **Existing box colliders** (panel transforms match §3), using probe bricks with the metric in the loop:
   - (a) dropped inside from 1.5 m: rests at z ≈ half-height and is credited only after 10 still steps with the
     bucket clear;
   - (b) launched at 2 m/s against the outside of the fence: stays outside;
   - (c) placed inside at reset: never credited;
   - (d) held still just above the rim: not credited.
5. **Untrained PPO:** `--resume` the init checkpoint and call `predict` per step. `PPO.learn`, `PPO.train` and
   `policy.optimizer.step` are monkey-patched to raise, and the parameter hash must be unchanged before and after.
6. LiDAR: the prim exists and one read returns > 0 points, or is reported "unavailable". It is never a silent pass.
Report `D_final` as observed (it should be 0). **No learned task success is claimed.**

## 10. Core tests (no Isaac; `test_no_isaac_imports` must cover `brick_box.py`)
- corners under rotation
- metric: credited only after persistence; one corner past R_IN → no; rotated brick near the fence → no; moving → no;
  within bucket clearance → no; `over_wall=False` → no; initially inside → never; knocked out → revoked
- reward: deposit delta, no best-so-far farming under an oscillating Ψ, Ψ_best reset
- terminated vs truncated
- action clamp and anti-windup
- obs dimension, padding, finite

## 11. Open items
Reward weights, `BB_N_BRICKS` and the goal count are `[TODO]` until a 60 s GUI check. A single 24-brick env may run
below real time. Requiring the bucket to withdraw before credit is deliberate but conservative. The privileged obs
blocks direct sim-to-real.

## 12. Implementation amendments (2026-10-21; authoritative over draft defaults)

Implemented without running learning. The user's scene correction sets the default brick count to the original
380 and reuses the exact original deterministic pile generation and `add_drop_zone` layout; 24 is only an explicit
smoke override. All earlier tracker work and protected scene/sensor/asset code remain unchanged.

Reset is a **stationary snapshot initialization, not proof of static equilibrium**. The dense original pile still
had residual speeds 0.13–0.41 m/s after a bounded extra-settling attempt; that strict-reset attempt failed and is
not a successful validation. As agreed with the coordinator, settle for the original bounded budget, record the
pre-zero speed, validate finite state, oriented-box penetration tolerance, ground/box/bucket clearance and fixed
base, then zero material and robot velocities once during reset. Preserve all poses, geometry and materials.
No velocity or pose writes occur during `step()`. Subsequent physical motion is unrestricted; only genuinely
supported, bucket-clear, slow deposits persisting for ten samples count. Reset rejects excessive oriented-box
penetration (> .03 m, provisional) rather than demanding an already motionless 380-brick pile.

The deposit metric additionally tests ground support or a grounded chain of still overlapping bricks. Stack
support uses projected AABBs and a contact-height tolerance, so it is a disclosed geometric approximation.
Best-so-far shaping resets only on a first-ever deposit of a brick; replacing the same brick cannot reset it.
The base is read from the existing articulation's PhysX tensor link view (a separate rigid view is invalid for
this Isaac 6.2 articulation). The smoke wrapper requires both a successful process and `summary.status=passed`;
Isaac shutdown can otherwise mask an internal failure with process exit zero.

Validation and exact commands are in `docs/brick_box_ppo_validation.md`. All validation is bounded smoke/core
testing, not convergence or evidence of a learned full scoop/carry/deposit cycle.
