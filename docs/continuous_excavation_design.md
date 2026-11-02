# Continuous autonomous excavation on the brick pile — minimal design

Status: **IMPLEMENTED, BRIEF SMOKE VALIDATION** (2026-10-21). Design rationale remains owned by the
retained designer/reviewer session; observed evidence and limitations are recorded in
`docs/continuous_excavation_validation.md`. No trained tracking or scooping success is claimed.
The coding dispatch supersedes the broader acceptance examples in §8–9: about 1,024–2,048 PPO steps,
finite loss/parameter/save-load/inference checks, core tests and bounded real Isaac/LiDAR plus a brief
GUI diagnostic. Do not run 100k training or impose a 90% policy-success gate for this dispatch.
Paper: Zhao et al., *From Target Selection to Digging: A Learning-Based Framework for Continuous
Autonomous Excavation*, arXiv:2609.29750v1, 24 Sep 2026 (8 pages). Page numbers below are PDF pages.
Text extraction (git-ignored): `outputs/paper_extract/paper_paged.txt` (pdftotext, `=== PAGE n ===`
markers), `paper_layout.txt` (layout mode, for the equations).

Goal of the implementation this doc specifies: the paper's target-select → approach → dig → carry →
dump → re-observe cycle, running on the **existing** brick scene and the **existing** front-tripod OS1
LiDAR. Two things are in scope: **scooping bricks** and **a short error check** (tracking, target and
sim-vs-model errors). Long training and trained-performance claims are out of scope.

---

## 0. TL;DR for the coder

1. The paper's **only RL component is PPO** for one shared, task-conditioned waypoint **tracker**
   (empty-bucket approach + loaded carry). **Digging is imitation learning (ACT)**, not RL. **Target
   selection is not learned** (deterministic scoring + temporal hysteresis). See §1.
2. We implement faithfully: the Temporal Target Selector (Eq. 1 + temporal logic), the three-point
   waypoint planner, the 38-D tracker observation, the Eq. 2 reward with every reported weight, PPO with
   every reported hyperparameter, the Eq. 4 mission scheduler, the shared motion interface, and the
   paper's own **Fixed Dig** baseline. ACT is **interface-only**: no demos, no ACT code (§3).
3. Training runs in an **Isaac-free numpy kinematic env** (in core). Deployment runs in Isaac through the
   same numpy obs/action code. A built-in **DLS tracker** (the paper's motion baseline) gives an Isaac
   smoke test that needs no trained policy.
4. Nothing existing gets edited, with one exception: a block of new constants is **inserted** into
   `excavator_core/interface.py` (0 deleted lines; see D1). Everything else is new files (§4).
5. The acceptance gates are smoke gates (§8). Every command is listed in §9.

---

## 1. What the paper actually does (evidence)

| Item | Paper fact | Where |
|---|---|---|
| System split | Temporal Target Selector (LiDAR elevation map) → waypoint planner → **RL Tracker** (approach, carry) → **ACT** (dig + lift) → **Fixed Dump** → re-observe | p.1 abstract; p.2 §III; p.3 Fig. 2; p.5 Fig. 3 |
| RL algorithm | **PPO [26]** trains **one** policy F shared by approach and loaded transport, conditioned on task mode and target pitch, "on randomized waypoint trajectories in simulation" | p.3 §III-B |
| RL obs (38-D) | cylinder pos+vel (6), swing sin/cos/rate (3), tip pos+vel (6), **three** waypoint-error vectors (9), path progress + tube deviation + terminal flag (3), task indicator (2), episode progress (1), previous action (4), current/target pitch + pitch error + pitch rate (4). "An adapter maps base-frame kinematics to training coordinates." | p.4 §IV-B.2 |
| RL action | 4 normalized refs: cylinder speeds + swing rate. Axis order **[boom, stick, bucket, swing]** | p.3 §III-B; p.4 §III-D |
| RL reward Eq. 2 | r = w_p·Δp − w_e·e − w_c·c^path − w_θ·e^θ − r^act − r^dz − r^stop + b | p.3 Eq. 2 |
| Reward weights | w_p,w_e,w_c,w_θ = 5, 0.3, 0.5, 0.2. e normalized by 1.13 m, e^θ by 180°. c = max(d_path/0.04 − 1, 0). r^act: 0.05·mean(Δa²) + 0.01·mean(a²) + 0.001 step cost. Bonus +1 per waypoint, +10 on path completion | p.4 §IV-B.2 |
| Dead-zone cost | ∝ 4z(1−z) for 0<\|a\|<D, z=\|a\|/D, else 0; D = min(1.1·d_dz, 1); weight 0.03; direction-specific | p.3, p.4 |
| Braking cost | final carry waypoint only: max(1 − d/0.5, 0)·[0.20 v² + 0.10 max(v·a_sw, 0)²], v and a_sw normalized swing velocity/command | p.4 |
| Pitch | target 70° approach, 180° transport; signed bucket-axis angle vs. the upper structure's forward axis in its sagittal plane (rotates with swing); shortest-angle error | p.3, p.4 |
| PPO hparams | MLP 2×256, observation normalization, 4 actions, **2 M steps**, batch/buffer 1024/10240, lr 1e-4, clip 0.2, GAE 0.95, γ 0.99, 3 epochs, horizon 128; deployment-matched speed limits and action filtering | p.4 §IV-B.2 |
| Sim timing | policy 20 Hz, sim timestep 0.01 s; arrival thresholds 40 cm (intermediate) and 25 cm (end) | p.5 §IV-C.3 |
| Target selector | H_d = max(0, H_s − H_g); mask = soil height, confidence and point support; morphological open+close; connected components; restrict by relative height, slope, boundary clearance and local observation. Eq. 1: S = w_h·ĥ + w_c·ĉ + w_e·e + w_rel·r_h − w_r·r̂ | p.2–3 §III-A |
| Selector settings | 10-cm cells; weights 0.35/0.25/0.20/0.10/0.10; scores clipped to [0,1]; relative height normalized by component max; soil ≥ 0.15 m, conf ≥ 0.70, rel. height [0.15, 0.80], slope [10°, 45°], score ≥ 0.45; ≥ 3 points/cell; association radius 3 cells, 3-frame confirmation, 0.10 replacement margin, ≤ 10-frame dropout retention; radius does not cap replacement displacement | p.4 §IV-B.1; p.5 §IV-C.1 |
| Target height | "A local surface fit supplies the selected target's height" | p.3 |
| Pre-dig goal | target → pre-dig goal via offset + workspace limits. Offline: 0.2723 m radially outward, 0.5957 m up. Physical: +0.6 m Z, approach orientation, 0.15 m pool-edge margin, X ≥ 0.9, Z ≥ −0.2 | p.3; p.5; p.6 |
| Waypoints | 3-point reference; midpoint averages endpoint radii and heights about the swing axis and bisects the shortest angular displacement; transport raises the midpoint to at least target height | p.6 §IV-C.6 |
| ACT dig | standard ACT [10], front RGB 640×480 + 11-D proprio (cyl disp+vel 6, joint angles 3, swing angle+rate 2) → chunk of 20 normalized joystick commands; execute 10, then re-query; no temporal ensembling; 104 real teleop episodes (13 007 frames, split 83/21); 400 k-step checkpoint; terminates at a 130-step cap or an inactive chunk; frozen at deployment | p.3 Eq. 3; p.4 §IV-B.3; p.5 §IV-C.4 |
| Fixed Dig (paper baseline) | cylinder-position feedback; entry (b,s,q)=(0.26,0.07,0.90), curl/pull (s,q)=(−0.20,−0.89), lift b=−0.30 (normalized); active axes get signed 0.5 velocity until within 0.07; inactive/completed axes 0; 0.15 s zero hold and 10 s timeout per stage | p.5 §IV-C.4 |
| Scheduler Eq. 4 | a_t = F(o_t) for q_t ∈ {move, carry}; a^D_t (ACT chunk) for dig; dump(p_t) for dump. Approach done → ACT; ACT done → carry; carry done → Fixed Dump → re-observe | p.4 §III-D |
| Motion interface | one controller transfers command authority; shared direction mapping, actuator limits, command watchdog. Handoff: revoke authority and confirm a zero command before the next policy acts (measured 150–264 ms) | p.4; p.6; p.7 |
| Selection timing | 8 s selection window; optional 12 s retry | p.6 |
| Baselines | target: global highest point, "Spatial Only"; motion: DLS kinematic controller; dig: Fixed Dig | p.5 |

**What the paper does NOT report** (each one becomes an explicit interpretation, §5): RL library,
activation function, entropy/value coefficients, episode length, the simulator's actuator model,
randomization ranges, action-filter form, the definition of the three waypoint-error vectors,
normalization of ĥ/ĉ/e/r̂, confidence definition, morphology kernel, ACT backbone/loss settings, ACT
control rate, Fixed Dump details, dead-zone threshold values.

---

## 2. Paper → brick adaptation map

| Paper element | Here | Fidelity |
|---|---|---|
| Scaled hydraulic machine, cylinders, STM32 | Full-size USD (boom 4.571 m), position-driven joints (stiffness 1.6e7), base pinned | **adapted**: "cylinder" → joint angle; hydraulic dead zone emulated (D3) |
| Soil pool, payload on a scale | 380-brick HCP pile at world(4,−3), drop zone world(4,3) r 1.5 m | **adapted**: payload = bricks captured/delivered (existing heuristics) |
| LiDAR elevation map (10 cm) | Existing front-tripod OS1 (`LIDAR_MOUNT="front"`) → new `TerrainMap` on the existing 0.20 m `lidar_grid_spec` | **adapted**: cell 0.20 m is protected (sparse-point rationale in `interface.py`). Association radius stays "3 cells" (= 0.6 m) |
| Temporal Target Selector | Implemented as specified | **faithful**, plus documented interpretations I-1…I-6 |
| Pre-dig offset, tolerances, normalizers | Paper lengths × κ (D2) | **scaled** |
| 3-point waypoint planner | Implemented as specified | **faithful** |
| RL Tracker obs/action/reward/PPO | Implemented as specified; joint coords replace cylinder coords | **faithful structure**, adapted coordinates |
| Simulator for PPO training | Numpy kinematic actuator env (Isaac-free) | **interpretation** (the paper says only "in simulation") |
| ACT dig + lift | **Not available** → paper's **Fixed Dig** baseline, adapted to joint space; ACT chunk executor + replay hook only | **substituted** (labeled everywhere) |
| Fixed Dump | Deterministic bucket uncurl + hold | interpretation |
| Mission scheduler, motion interface, watchdog, zero-confirmed handoff | Implemented | **faithful** |
| 5-scoop runs, payload statistics | 1–2-cycle smoke only | out of scope |

---

## 3. Runtime inventory (probed 2026-10-21 on this PC)

| Runtime | Status | Use |
|---|---|---|
| `C:\isaacsim` 6.2.0-rc.14+release.52805 (`VERSION` file) | present | Isaac runner |
| Isaac Python (`C:\isaacsim\python.bat`) | 3.12.14, numpy 2.3.1, **torch 2.11.0+cu130 (CUDA OK, RTX 5070 12 GB)**, **stable_baselines3 2.9.0**, gymnasium 1.4.0, rsl_rl 5.5.1, skrl 2.1.0, tensorboard 2.21, scipy 1.17, einops, torchvision 0.26 | PPO training, export, eval (no SimulationApp needed) |
| Host Python `C:\anaconda3\python.exe` | 3.14.6, numpy 2.4.6, pytest 9.0.3, **no torch** | `pytest tests` (24 passed at 50d3abd) |
| `C:\conda_envs\exc_core` | per coordinator: crashes natively in numpy FK unless its DLL dirs are put at the front of PATH; with that, 24 passed | alternative test runner (§9) |
| GPU | RTX 5070, 12227 MiB, driver 610.88 | |
| OS1 sensor asset | downloaded from the **online Isaac asset server** (CLAUDE.md) | `--terrain lidar` needs internet. `--terrain truth` is the offline fallback |
| **ACT implementation (lerobot etc.)** | **not installed** | ACT unavailable |
| **Brick teleop demos** (`demos/boulder_*.npz`) | **none in this worktree** (git-ignored, user-generated) | replay-dig only if the user records some |
| RGB-D in demo format | not recorded by `collect_boulder_demo.py` | ACT data does not exist |
| pdftotext (mingw64) | present; no PyMuPDF/pypdf | used for extraction |

Isaac Python **must not be started with `-I`**. Isolated mode drops the bundled package paths, so numpy
fails to import (observed).

---

## 4. File ownership

### 4.1 Protected (must show zero diff vs `50d3abd`)
`assets/**`, `demos/ep_0044.npz`, `excavator_core/{__init__,kinematics,lidar,gridmap,sensors}.py`,
`sim_isaac/{_bootstrap,sim_sensors,collect_boulder_demo,probe_excavator,probe_sensors,scene_bringup,view_demo}.py`,
`tests/test_core.py`, `tools/analyze_demo.py`, `pyproject.toml`, `CLAUDE.md`, `SETUP.md`, `README.md`.
Physical/sensor constants and settings (drive gains, LiDAR mount/pitch/res/grid, body boxes, filter
radii, CONTROL_HZ, PHYSICS_HZ) are used **unchanged**.

### 4.2 New / changed files (coder owns)

| File | Layer | May import | Purpose |
|---|---|---|---|
| `excavator_core/interface.py` | core | — | **insert-only** `CX_*` block right before `if __name__ == "__main__":` (D1) |
| `excavator_core/terrain_target.py` | core | numpy, core | `TerrainMap`, candidate features, Eq. 1, `TemporalTargetSelector`, baselines H/S |
| `excavator_core/waypoints.py` | core | numpy, core | paper pitch convention, pre-dig/dump goals, 3-point planner, path metrics |
| `excavator_core/motion.py` | core | numpy, core | action shaping (filter/dead zone/limits), `MotionInterface`, `FixedDig`, `FixedDump`, `ChunkExecutor`, `ReplayChunkPolicy` |
| `excavator_core/tracker.py` | core | numpy, core | 38-D obs builder, Eq. 2 reward, vectorized `KinematicArmEnv`, `DlsTracker`, numpy `MlpPolicy` |
| `excavator_core/mission.py` | core | numpy, core | Eq. 4 scheduler state machine, brick metrics (captured / in-zone) |
| `learning/vec_env.py` | learning | numpy, core, SB3, gymnasium | SB3 `VecEnv` adapter over `KinematicArmEnv` |
| `learning/train_tracker_ppo.py` | learning | + torch, SB3 | PPO training (§6.4) |
| `learning/export_policy.py` | learning | + torch, SB3 | SB3 → `policy.npz`, `--verify` parity check |
| `learning/eval_tracker.py` | learning | numpy, core (torch optional) | PPO vs DLS on fixed task bank (Table II/Fig. 5 analog) |
| `sim_isaac/_boulder_scene.py` | sim | Isaac | side-effect-free loader for `collect_boulder_demo` scene helpers (D4) |
| `sim_isaac/run_continuous_excavation.py` | sim | Isaac, core | cycle runner + paired-task mode, logs, summary |
| `tools/replay_target_selection.py` | tools | numpy, core | offline H / S / F jump statistics on logged map sequences (Table I analog) |
| `tests/test_continuous.py` | tests | numpy, core | Isaac-free and torch-free tests (§8 Tier 0) |
| `docs/continuous_excavation_design.md` | docs | — | this doc (designer) |
| `outputs/paper_extract/*` | ignored | — | extraction intermediates (designer) |
| `runs/**` | ignored | — | all generated outputs |

`learning/` is a new top-level directory. It **must never import isaacsim/omni/pxr/carb**, runs under
`C:\isaacsim\python.bat` without a SimulationApp (that is where torch lives), and puts `ROOT` on `sys.path`
the same way `_bootstrap.py` does. `excavator_core` must never import `learning`. The existing
`test_no_isaac_imports` already scans the new core files (`rglob`) and forbids `torch` there.

### Decisions for the reviewer
- **D1 — where the constants go.** Golden rule 3 says constants live only in `interface.py`, while the
  brief protects existing constants. Resolution: one insert-only block of new `CX_*` names; no existing
  line is modified. Guard: `git diff --numstat 50d3abd -- excavator_core/interface.py` must show
  **0 deletions**. Fallback, if the coordinator forbids touching the file: a new
  `excavator_core/excavation_spec.py` that holds the same block, with a header note citing the conflict.
- **D2 — length scale κ = 2.5** `[SIM]`. The paper does not report link lengths. κ is chosen so the
  paper's 25 cm end tolerance becomes about ⅓ of our 1.9 m bucket width (0.25κ = 0.625 m). Every paper
  length (normalizers, tube, tolerances, brake radius, pre-dig offset) is multiplied by κ. That gives a
  pre-dig offset of 0.68 m radial and 1.49 m up, consistent with the paper's physical "+0.6 m"×κ = 1.5 m.
  Smoke gates do not depend on κ being exact.
- **D3 — dead zone emulation.** Isaac position drives have no hydraulic dead zone. To keep the r^dz
  term meaningful and train/deploy identical, the **same** direction-specific dead zone (`CX_DEADZONE`,
  default 0.08 normalized, `[SIM]` stand-in for `[TODO]` real values) is applied in the training env
  **and** in `MotionInterface` before commands reach Isaac.
- **D4 — scene reuse without editing.** `collect_boulder_demo.py` parses args and creates a
  SimulationApp at import time, so it cannot be imported directly. `_boulder_scene.py` loads it through
  `importlib` with `sys.argv` reset to defaults and `isaacsim.SimulationApp` temporarily replaced by a
  lambda that returns the **already running** app. `main()` is never called. Helpers used:
  `make_pile, random_quats, make_brick_material, spawn_bricks, add_drop_zone, add_lidar_stand,
  sample_sizes, BoulderIO, START_ARM`. None of them reads the module-level `args` (verified by reading the
  source). Assert `mod.simulation_app is simulation_app`. If this fails on some Isaac build, copy those
  functions verbatim with a header `copied from collect_boulder_demo.py@50d3abd`.

---

## 5. Interpretations (non-paper choices, all tagged `[SIM]`)

| # | Gap in paper | Choice |
|---|---|---|
| I-1 | confidence c | per cell: fraction of the last W=5 integrated scans in which the cell was observed; point support = points in that cell's latest observation (≥ 3) |
| I-2 | ĥ normalization | ĥ = clip(mean₃ₓ₃(H_d) / H_REF, 0, 1), H_REF = 1.5 m (pile height; CLAUDE.md measured 1.54 m) |
| I-3 | clearance e | Chebyshev distance (cells→m) to the component boundary / E_REF, clipped; E_REF = 1.0 m (≈ half bucket width) |
| I-4 | r_h preference | r_h = clip(1 − \|rh − 0.475\| / 0.325, 0, 1) (peaks at the center of [0.15, 0.80]) |
| I-5 | roughness r̂ | RMS residual of a least-squares plane on the finite 3×3 neighbourhood / R_REF (0.3 m ≈ half a brick), clipped. Slope = angle of the same plane. Target z = plane value at the cell center ("local surface fit") |
| I-6 | morphology / ROI | 3×3 square open then close on the boolean mask; components with < 10 cells are dropped. ROI: cab-axis radius ∈ `CX_WORK_R_M`, outside the drop-zone disk + 0.5 m margin (delivered bricks must never become targets), neighbourhood fully observed |
| I-7 | soil threshold | 0.30 m (paper 0.15 m), matching the existing `detect_pile(min_height_m=0.3)` and the ~0.5 m brick size |
| I-8 | waypoint-error vectors | errors (base frame, /DIST_NORM) to waypoints k, min(k+1, K) and K (current, next, final) |
| I-9 | path progress obs | arc-length projection fraction ∈ [0,1]; the reward Δp is index progress (1/K per arrival), as the paper says |
| I-10 | action filter | EMA on the commanded action, a_f ← α·a_f + (1−α)·a, α = 0.3, in the tracker path of `MotionInterface` (also used by the env); obs "previous action" = raw a_{t−1} |
| I-11 | r^dz input | evaluated on a_f (what reaches the actuator) |
| I-12 | sim actuator | rate = deadzone(a_f)·v_max(dir); first-order lag τ = 0.10 s; integrate at 1/60 s × 3 substeps per 20 Hz action; clamp at joint limits (zero rate at a limit) |
| I-13 | rate limits | v_max = (0.45, 0.90, 1.35, 0.99) rad/s [boom, stick, bucket, cab], symmetric, = ep_0044 max \|q̇\| (`[FIT]`, measured here) |
| I-14 | episode | 200 steps (10 s @ 20 Hz); success when the final waypoint is within the end tolerance; timeout otherwise |
| I-15 | task sampling | start q ~ U(safe box); goal q: boom, stick ~ U(safe), bucket solved so pitch(q_goal) = mode pitch, clipped to limits; reject tip z < 0.3 m or r ∉ work range. Mode ~ Bernoulli(0.5). Randomize τ ∈ [0.05, 0.2] s and v_max ×U(0.9, 1.1) per episode |
| I-16 | PPO unknowns | SB3 defaults: Tanh, ent_coef 0, vf_coef 0.5, max_grad_norm 0.5, separate pi/vf [256, 256]. `VecNormalize(norm_obs=True, norm_reward=False, clip_obs=10)` |
| I-17 | Fixed Dig in joint space | paper numbers are cylinder-normalized and do not transfer. Same controller form, with joint-normalized u = 2(q−lo)/(hi−lo)−1. Entry target = IK(target − pen·ẑ, pitch 70°), pen 0.4 m. Curl/pull: stick +0.35 rad, bucket → 2.2 rad. Lift: boom −0.45 rad (negative = up, confirmed by IK). Tune with the 60 s GUI check |
| I-18 | Fixed Dump | at the dump pose: bucket → 0.0 rad at speed 0.5 until within tolerance, hold 1.0 s |
| I-19 | dump pose | above the drop-zone center, tip z = 2.5 m, pitch 180° (IK-reachable: residual 0 at r 4.6, z 2.5, checked) |

**Pitch convention, measured.** With the URDF chain, the paper's pitch (bucket axis = bucket pivot → tip,
positive = rotating down from the cab's forward axis) is exactly
φ(q) = φ₀ + deg(boom + stick + bucket), where φ₀ = deg(atan2(−P_TIP_IN_BUCKET.z, P_TIP_IN_BUCKET.x)) ≈ 80.1°
(FK check: q=0 → 80.1°, START_ARM → 117.4°, ep_0044 range 37.8–137.5°). For the paper's targets:
70° → b+s+k = −0.176 rad, and 180° → +1.744 rad. Both are IK-reachable at the pile radius (r 4.47 m).
Implement φ through FK (`arm_joint_positions`, J3→J4 in the cab plane) and test it against the closed form.
Never derive φ₀ from a literal; compute it from `P_TIP_IN_BUCKET`.

---

## 6. Module specifications

### 6.1 `interface.py` insert block (D1)
Section header comment: `# ── 연속 굴착 (docs/continuous_excavation_design.md) ──`. Paper values are
tagged `[SPEC]` with "Zhao et al. 2026 p.N" in the comment. Names (types: float, tuple, or dict of floats):

```
CX_TRACKER_HZ=20.0 [SPEC p.5]   CX_TRACKER_REPEAT=int(round(PHYSICS_HZ/CX_TRACKER_HZ))  # =3
CX_LEN_SCALE=2.5 [SIM D2]
CX_DIST_NORM_M=1.13*κ  CX_PATH_TUBE_M=0.04*κ  CX_WP_TOL_MID_M=0.40*κ  CX_WP_TOL_END_M=0.25*κ
CX_BRAKE_RADIUS_M=0.5*κ  CX_PREDIG_DR_M=0.2723*κ  CX_PREDIG_DZ_M=0.5957*κ        [SPEC×SIM]
CX_PITCH_APPROACH_DEG=70.0  CX_PITCH_CARRY_DEG=180.0                               [SPEC p.4]
CX_PITCH_OFFSET_DEG = degrees(arctan2(-P_TIP_IN_BUCKET[2], P_TIP_IN_BUCKET[0]))    [URDF derived]
CX_RATE_MAX_POS = CX_RATE_MAX_NEG = (0.45, 0.90, 1.35, 0.99)                       [FIT ep_0044]
CX_DEADZONE_POS = CX_DEADZONE_NEG = (0.08,)*4                                      [SIM D3 / TODO]
CX_ACTION_FILTER_ALPHA=0.3  CX_ACTUATOR_TAU_S=0.10  CX_EPISODE_STEPS=200           [SIM]
CX_REWARD_W = {progress:5, dist:0.3, path:0.5, pitch:0.2, dact:0.05, mag:0.01, step:0.001,
               dz:0.03, wp_bonus:1.0, done_bonus:10.0, stop_v:0.20, stop_va:0.10}  [SPEC p.4]
CX_PPO = {n_envs:80, n_steps:128, batch_size:1024, n_epochs:3, lr:1e-4, clip:0.2, gae:0.95,
          gamma:0.99, net:(256,256), total_steps:2_000_000}                        [SPEC p.4]
CX_SEL_W=(0.35,0.25,0.20,0.10,0.10)  CX_SEL_MIN_CONF=0.70  CX_SEL_MIN_POINTS=3
CX_SEL_RELH=(0.15,0.80)  CX_SEL_SLOPE_DEG=(10.0,45.0)  CX_SEL_MIN_SCORE=0.45
CX_SEL_ASSOC_CELLS=3  CX_SEL_CONFIRM=3  CX_SEL_MARGIN=0.10  CX_SEL_DROPOUT=10       [SPEC p.4]
CX_SEL_MIN_SOIL_M=0.30  CX_SEL_CONF_WINDOW=5  CX_SEL_H_REF_M=1.5  CX_SEL_E_REF_M=1.0
CX_SEL_R_REF_M=0.3  CX_SEL_MIN_CELLS=10  CX_SEL_DROP_MARGIN_M=0.5                  [SIM I-1..7]
CX_WORK_R_M=(3.0, 7.0)  CX_DUMP_Z_M=2.5                                            [SIM]
CX_FD_SPEED=0.5  CX_FD_TOL=0.07  CX_FD_HOLD_S=0.15  CX_FD_TIMEOUT_S=10.0           [SPEC p.5]
CX_FD_PEN_M=0.4  CX_FD_PULL_RAD=0.35  CX_FD_CURL_BUCKET_RAD=2.2  CX_FD_LIFT_RAD=0.45  [SIM I-17]
CX_DUMP_BUCKET_RAD=0.0  CX_DUMP_HOLD_S=1.0                                         [SIM I-18]
CX_ACT_H=20  CX_ACT_L=10  CX_ACT_CAP=130 [SPEC p.4-5]   CX_ACT_INACTIVE=0.05 [SIM]
CX_WATCHDOG_S=0.25  CX_MAX_LEAD_RAD=0.10  CX_HANDOFF_ZERO_TICKS=2                  [SIM]
CX_SELECT_WINDOW_S=8.0  CX_SELECT_RETRY_S=12.0 [SPEC p.6]  CX_MOVE_TIMEOUT_S=30.0 [SPEC p.5]
```

### 6.2 `terrain_target.py` (paper §III-A, p.2–4)
```python
class TerrainMap:                       # does NOT subclass or modify lidar.LidarMap
    def __init__(self, spec: GridSpec, conf_window=CX_SEL_CONF_WINDOW): ...
    @staticmethod
    def for_machine(geom) -> "TerrainMap"          # LD.lidar_grid_spec(geom)  (24 m, 0.20 m)
    def add_scan(self, scan, q, geom, base_yaw=0.0)  # pts, st = LD.filter_scan(...); self.add_points(pts)
    def add_points(self, pts_world) -> dict          # G.heightmap(pts, spec) → height (latest wins,
                                                     #   same semantics as LidarMap), count (latest obs),
                                                     #   seen ring buffer (W,n,n) for confidence
    def frame(self) -> TerrainFrame                  # height, count, conf, spec (copies)
    def reset(self)

@dataclass
class Candidate: xyz: np.ndarray; cell: tuple[int,int]; score: float; comp: int; feats: dict

def candidates(frame, geom, ground_z=0.0, drop_xy=None, drop_r=None) -> list[Candidate]  # desc score
def select_highest(frame, geom, ...) -> np.ndarray | None   # baseline H: max-z valid cell (conf, points, ROI)
def select_spatial(frame, geom, ...) -> Candidate | None    # baseline S: per-frame best candidate
class TemporalTargetSelector:                               # F
    def update(self, cands) -> Candidate | None; def reset(self); state: tracked, tracked_score,
    pending, pending_count, dropout
```
Pipeline inside `candidates`: H_d = max(0, H − ground_z) → mask = finite & H_d ≥ MIN_SOIL & conf ≥
MIN_CONF & count ≥ MIN_POINTS & ROI → open, then close (3×3) → 4-neighbour components (own BFS labeling;
`gridmap._largest_blob` only returns the largest) → drop small components → per cell: rh = H_d / max_comp(H_d),
plane fit (I-5) → slope, roughness, z_fit; clearance (I-3) → eligibility: rh ∈ RELH, slope ∈ SLOPE, full 3×3
observed → Eq. 1 score, clipped to [0,1] → keep score ≥ MIN_SCORE. Candidate xyz = (cell center xy, z_fit).

Temporal logic (exact):
```
best = cands[0] or None ; R = ASSOC_CELLS (Chebyshev cell distance)
if tracked is None:
    if best is None: pending = None; return None
    if pending and dist(best, pending) <= R: pending_count += 1; pending = best
    else: pending, pending_count = best, 1
    if pending_count >= CONFIRM: tracked, tracked_score, dropout, pending = pending, best.score, 0, None
    return tracked                                   # None until confirmed
assoc = max-score cand with dist(c, tracked) <= R
if assoc: tracked_score = assoc.score; tracked.xyz[2] = assoc.xyz[2]; dropout = 0      # xy stays fixed
else:
    dropout += 1
    if dropout > DROPOUT: tracked = None; pending = None; return None
chal = best if best and dist(best, tracked) > R and best.score > tracked_score + MARGIN else None
if chal: (pending_count += 1 if pending and dist(chal, pending) <= R else (pending := chal, 1))
         if pending_count >= CONFIRM: tracked, tracked_score, pending = chal, chal.score, None
else: pending = None
return tracked
```
The output XY moves only on acceptance or replacement (this is why the paper's F jumps ≈ 0). The
replacement displacement is not capped (p.4).

### 6.3 `waypoints.py` (p.3, p.5–6)
```python
def bucket_pitch_deg(q, geom) -> float          # FK-based, paper convention (see §5)
def pitch_error_deg(cur, tgt) -> float          # shortest angle, (-180, 180]
def predig_goal(target_xyz, geom, dr=CX_PREDIG_DR_M, dz=CX_PREDIG_DZ_M, r_lim=CX_WORK_R_M) -> xyz
    # radially OUTWARD from the cab axis by dr, up by dz, r clamped to r_lim; then IK(goal, pitch 70°):
    # if residual > 0.05 m, step r inward by 0.1 m until reachable (max 20 tries) else raise
def dump_goal(drop_xy, geom, z=CX_DUMP_Z_M) -> xyz
def three_point_path(p_start, p_end, geom, mode) -> (3,3)   # [start, mid, end]; mid r,z = mean,
    # θ_mid = θ_start + wrap(θ_end − θ_start)/2 ; mode=="carry": z_mid = max(z_mid, z_end)
@dataclass
class PathState: wps: (K+1,3); k: int = 1; done: bool = False
def path_metrics(tip, ps) -> dict(d_wp, d_path, progress_arc, terminal)
def advance(ps, tip, tol_mid=CX_WP_TOL_MID_M, tol_end=CX_WP_TOL_END_M) -> int   # arrivals this tick
```

### 6.4 `tracker.py` — obs, reward, env, DLS, numpy MLP (p.3–4)
Observation `OBS_LAYOUT` (38, in paper order; all base-frame relative to the cab-axis origin):
```
[0:3]  u_bsk  joint pos boom/stick/bucket normalized to [-1,1]     ┐ "cylinder pos+vel (6)" (adapted)
[3:6]  q̇_bsk / v_max                                                ┘
[6:9]  sin(cab), cos(cab), q̇_cab / v_max_cab
[9:12] tip / DIST_NORM        [12:15] tip_vel / (v_ref = 2.0 m/s [SIM])
[15:24] err to wp k, min(k+1,K), K  (/DIST_NORM)                    (I-8)
[24] progress_arc  [25] d_path / PATH_TUBE  [26] terminal flag
[27:29] one-hot mode [approach, carry]   [29] t / EPISODE_STEPS   [30:34] previous raw action
[34] φ/180  [35] φ*/180  [36] pitch_error/180  [37] φ̇ / 180 (deg/s)
```
Reward (Eq. 2, weights from `CX_REWARD_W`), per step:
`r = 5·Δp − 0.3·d_wp/DIST_NORM − 0.5·max(d_path/TUBE − 1, 0) − 0.2·|e_φ|/180 − r_act − r_dz − r_stop + b`,
`r_act = 0.05·mean((a−a_prev)²) + 0.01·mean(a²) + 0.001`,
`r_dz = 0.03·Σ_axes f(a_f)`, f = 4z(1−z) if 0 < |a| < D else 0, z = |a|/D, D = min(1.1·d_dz(dir), 1),
`r_stop` (carry and k == K only) = `max(1 − d_wp/BRAKE, 0)·(0.20·v² + 0.10·max(v·a_sw, 0)²)`,
v = q̇_cab / v_max_cab, `b = 1·arrivals + 10·[path done]`. `reward()` also returns a dict of terms,
which training logs.

`KinematicArmEnv(n_envs, seed, geom=K.geom_from_scene([0,0,BASE_Z_V1]))`: vectorized numpy;
`reset() -> (N,38)`, `step(a (N,4)) -> obs, rew, done, infos` with auto-reset and
`infos[i]["terminal_observation"]`, `["success"]`, `["terms"]`. The actuator model (I-12) **calls
`motion.shape_tracker_action`**, the same function `MotionInterface` uses. FK: use a batched helper
`fk_batch(q (N,4), geom)` written in this file. **Test it against `K.forward` / `K.arm_joint_positions`
to 1e-9** (`kinematics.py` is protected and loops in Python).

`DlsTracker.act(q, ps, mode, geom) -> a(4,)`: desired tip velocity = clip(k_p·(w_k − tip), v_tip_max),
desired pitch rate = k_φ·(−e_φ); solve (JᵀJ + λI)·q̇ = Jᵀ·[v; φ̇] with a numeric Jacobian of [tip, φ]
(weight 0.3 on the pitch row, as in `K.inverse`); a = q̇ / v_max, clipped. Defaults: k_p 1.5 s⁻¹,
v_tip_max 1.5 m/s, k_φ 1.0 s⁻¹, λ 1e-3 `[SIM]`. This is the paper's DLS baseline (p.5 §IV-C.2) and
our training-free oracle.

`MlpPolicy.from_npz(path).act(obs) -> a`: obs normalized with the saved mean/var/clip/eps → tanh(W0x+b0)
→ tanh(W1·+b1) → W_mu·+b_mu → clip [−1, 1] (deterministic mean action).

### 6.5 `motion.py` — shared motion interface + dig/dump skills (p.4–6)
```python
def q_to_u(q) / u_to_q(u)                           # joint-normalized coords [-1,1] over JLIM
def shape_tracker_action(a, a_f_prev, alpha) -> a_f   # EMA (I-10); vectorized
def apply_deadzone(a, dz_pos, dz_neg) -> a           # zero inside the direction-specific band
def rate_from_cmd(a, vmax_pos, vmax_neg) -> rad/s
class MotionInterface:
    def __init__(self, q_meas0, dt_ctrl)
    def handoff(self, source: str, q_meas, t)  # revoke; next CX_HANDOFF_ZERO_TICKS ticks output zero rate;
                                               # q_target := q_meas; filter reset; log (t_revoke, t_first_cmd)
    def command(self, a, t, source)            # rejected (logged) if source != active source
    def tick(self, q_meas, t) -> (q_target(4,), info)
        # watchdog: no command for CX_WATCHDOG_S → zero rate.  tracker path: filter → dead zone;
        # dig/dump path: dead zone only (joystick semantics). rate → q_target += rate·dt,
        # clamp to JLIM and to q_meas ± CX_MAX_LEAD_RAD (anti wind-up).
class FixedDig:   # paper p.5 controller form, I-17 targets
    def __init__(self, q_entry, q_now) ; def step(self, q_meas, t) -> (a(4,), done, stage)
    # stages: entry {boom,stick,bucket → u(q_entry)}, curl {stick, bucket}, lift {boom}
    # per active axis a = ±CX_FD_SPEED until |u−u*| ≤ CX_FD_TOL; others 0; stage end → 0.15 s zero hold;
    # 10 s stage timeout → advance (logged as timeout)
class FixedDump:  # I-18
class ChunkExecutor:   # ACT semantics: predict H=20, execute L=10 then re-query; stop at 130 steps or when a
                       # whole chunk has max|a| < CX_ACT_INACTIVE
class ReplayChunkPolicy:  # chunks from a demos/boulder_*.npz `acts` (absolute targets @10 Hz) converted to
                          # normalized rates (Δq/dt/v_max); optional, only if the user records demos
```

### 6.6 `mission.py` — Eq. 4 scheduler
`Stage = OBSERVE | MOVE | DIG | CARRY | DUMP | DONE | FAILED`. This is a pure state machine with no
simulator calls. The runner feeds it events (`target_ready`, `path_done`, `dig_done`, `dump_done`,
`timeout`). Transitions: OBSERVE —target→ MOVE —path_done→ DIG —done→ CARRY —path_done→ DUMP —done→
OBSERVE (next cycle) or DONE once `cycles` is reached. No target within `select_window` (+ an optional retry) →
DONE with status `no_target`. MOVE/CARRY timeout `CX_MOVE_TIMEOUT_S` → FAILED (`move_timeout`). Every
transition calls `MotionInterface.handoff` and records the stage durations. Brick metrics (pure numpy,
reimplementing `collect_boulder_demo.py:640-669`): `bucket_cavity`, `count_captured(cap_radius 1.4,
lift z 0.25)`, `in_zone(drop, r, wall_h)`, `count_delivered(pos, base)`.

### 6.7 `learning/` (PPO, p.4)
`train_tracker_ppo.py --timesteps N --n-envs 80 --seed S --out runs/tracker_<tag> [--device cpu]`:
`VecNormalize(CoreVecEnv(KinematicArmEnv(80)), norm_obs=True, norm_reward=False, clip_obs=10)`;
`PPO("MlpPolicy", n_steps=128, batch_size=1024, n_epochs=3, learning_rate=1e-4, clip_range=0.2,
gae_lambda=0.95, gamma=0.99, policy_kwargs=dict(net_arch=dict(pi=[256,256], vf=[256,256])))` (rollout
buffer 80×128 = 10240, matching the paper). Writes `model.zip`, `vecnormalize.pkl`, `config.json`
(all CX_* values + git sha) and `progress.csv` (SB3 logger: ep_rew_mean, success rate, reward terms,
approx_kl, clip_fraction, losses). The default device is cpu (a small MLP does not benefit from the GPU
and this avoids CUDA-init variance). `export_policy.py --run DIR [--verify]` writes `policy.npz`;
`--verify` compares numpy and SB3 `predict(deterministic=True)` on 1000 env observations, requiring max
abs diff ≤ 1e-5. `eval_tracker.py --policy P|--dls --tasks 50 --seed 123 [--write-tasks PATH]` uses a fixed task bank and
reports completion within 30 s, tracking time, terminal error and |Δpitch| (paper Table II columns), plus
the 10 paired 3-waypoint tasks (P01–P10) saved to `runs/tasks_P01-P10.json` for the Isaac paired run.

### 6.8 `sim_isaac/run_continuous_excavation.py`
Flags: `--headless --mode {cycle,tasks} --cycles 1 --tracker {dls,ppo} --policy runs/.../policy.npz
--dig {fixed,replay} --demo PATH --terrain {lidar,truth} --select-s 2.0 --n 380 --seed 42
--lidar-res 512 --tasks-file runs/tasks_P01-P10.json --max-wall-min 20 --out runs/continuous_<ts>`.

Scene: the same order as `collect_boulder_demo.py:516-675`. That is: World(physics 60 Hz) → ground → light
→ reference USD → `align_base_z(BASE_Z_V1)` → `pin_base_to_world` → `set_arm_drive_gains(I.DRIVE_*)`
→ pile (`make_pile` … `spawn_bricks` via D4) → `add_drop_zone` → OusterSim front mount exactly as the
existing `--lidar` default (`lidar_pose_fixed`, `/World/os1_front`, `add_lidar_stand`) → reset →
BoulderIO → 200 settle steps. **Start pose:** `START_ARM` with cab = drop azimuth (the arm is out of the
LiDAR's view of the pile, like the post-dump state). `--mode tasks` skips bricks and LiDAR.

Loop (60 Hz physics): `tick` the MotionInterface every physics step. The tracker acts every 3 steps (20 Hz),
FixedDig/Dump every 6 (10 Hz). OBSERVE renders and reads the LiDAR every 6 steps into TerrainMap → candidates →
selector, for `--select-s` seconds (the paper uses 8 s; the smoke uses 2 s, which is ≥ 3 confirmation frames).
`--terrain truth` instead rasterizes brick centers (+0.15 m) from BoulderIO, outside the drop zone,
with `TerrainMap.add_points` (no internet, no render). Outside OBSERVE, headless runs use `render=False`.
**Verify that RTX LiDAR still delivers data after render-off periods**, using ≥ 10 warm-up render steps
before reading. Executed target = `predig_goal(selected)`. MOVE: `three_point_path(tip, predig, approach)`.
CARRY: `three_point_path(tip, dump_goal, carry)`.

Logs (`--out`): `log.npz` per control tick (t, stage, q, q_target, cmd, a_raw, tip, wp k, d_wp,
d_path, φ, φ*), per-observe TerrainMap height/conf grids and candidate lists, BoulderIO snapshots at stage
boundaries. `summary.json`: per cycle — selected raw/executed target, selection frames, truth pile
centroid, stage durations and status, handoff times, captured_max, delivered delta, error metrics E1–E5 (§8).

`--mode tasks` (paper §IV-C.3 analog): loads `runs/tasks_P01-P10.json`, sets the initial q of each task
with `set_joint_positions` (bricks absent, arm in free space), runs the tracker until completion or 30 s,
and writes paired results next to the `eval_tracker.py` results for the same tasks. This gives the sim
(kinematic env) vs Isaac duration and terminal-distance comparison of Fig. 5.

### 6.9 `tools/replay_target_selection.py`
Reads the per-observe grids from one or more `log.npz` files and replays H, S and F. It reports frames,
output fraction, adjacent-valid-frame XY jumps > 0.1 m, and the mean adjacent XY displacement per sequence
(Table I analog). Numpy only.

---

## 7. Data flow (one cycle)

```
OBSERVE  LiDAR scan ─LD.filter_scan─▶ TerrainMap ─candidates(Eq.1)─▶ TemporalTargetSelector ─▶ g_i
MOVE     predig_goal(g_i) ─three_point_path(approach,70°)─▶ tracker (PPO|DLS) ─a(20Hz)─▶ MotionInterface ─▶ q_target ─▶ Isaac
DIG      FixedDig(IK entry) | ChunkExecutor(replay) ─a(10Hz)─▶ MotionInterface (handoff, zero-confirm)
CARRY    three_point_path(carry,180°, mid z ≥ end z) ─▶ tracker + r_stop-trained braking
DUMP     FixedDump ─▶ re-OBSERVE (arm over drop zone → pile visible to the front LiDAR)
```

---

## 8. Acceptance (smoke; no performance claims)

**Tier 0 — host, no Isaac, no torch** (`tests/test_continuous.py`; the existing 24 must stay green):
1. FK-based pitch equals φ₀ + deg(b+s+k) on random q (1e-9); `pitch_error_deg(179, −179) == +2` (target minus current, shortest angle).
2. `fk_batch` equals `K.forward` / `K.arm_joint_positions` (1e-9).
3. 3-point planner: mid radius and height = means, mid θ bisects the shortest arc including the ±π wrap; carry raises mid z.
4. `predig_goal` output is IK-reachable at 70° (residual < 0.05 m) for the default pile target.
5. Obs is 38-D, layout slices are contiguous and complete, and values are finite.
6. Reward terms: dead-zone cost peaks at 1 when z = 0.5 and is 0 at a = 0 and \|a\| ≥ D; r_stop = 0 unless carry and k == K; bonus 1 per arrival and 10 on completion; weights equal `CX_REWARD_W`.
7. Env: zero action keeps q constant (lag settles); limits are clamped; auto-reset provides `terminal_observation`.
8. DLS completion on a small seeded task bank is reported as an env/planner diagnostic; no percentage gate applies to the brief smoke dispatch.
9. Selector on a synthetic cone (`G.synthetic_cone`), with noise σ 0.05 m and 10 % random dropouts over 60 frames: F has ≤ 1 XY jump > 0.1 m and H has ≥ 10 (Table I behavior); F output fraction ≥ 0.9; no candidate inside the drop-zone disk.
10. Temporal rules: nothing is accepted before 3 frames; a challenger with margin < 0.10 never replaces; dropouts ≤ 10 keep the target and the 11th drops it; a far replacement is accepted (no radius cap).
11. MotionInterface: dead zone, rate limits, watchdog zero after 0.25 s, handoff outputs exactly N zero ticks and resets q_target to q_meas, lead clamp.
12. FixedDig on the kinematic plant: visits entry → curl → lift, inserts 0.15 s holds, and a stage times out at 10 s when the plant is frozen.
13. ChunkExecutor: re-queries after 10 of 20, stops at 130 or on an inactive chunk.
14. Scheduler: the full transition sequence, `no_target`, and `move_timeout`.
15. `MlpPolicy` loads a synthetic npz and matches a hand computation.

**Tier 1 — Isaac Python, no SimulationApp** (CPU, brief smoke):
- `train_tracker_ppo --timesteps 1024 --n-envs 8` performs one 128-step rollout/update: finite losses
  and parameters, changed weights, save/load deterministic parity, finite inference and saved artifacts.
  `export_policy --verify` compares 1,000 observations with maximum action difference ≤ 1e-5.
- Evaluate DLS and PPO separately on 10 seeded tasks and report measurements. The default paper
  configuration (80×128 rollout, 2 M steps) is available for separately requested work; no long training
  is part of this dispatch.

**Tier 2 — Isaac headless** (brief bounded diagnostics):
Attempt real bricks and the existing LiDAR, retain rejection counts and test render-off/resume. If
selection returns `no_target`, report it and run a separate bounded waypoint task proving that finite
PPO observations/actions reach the actual articulation. Never substitute mock or truth data silently.
The E0–E6 full-cycle criteria below are future evaluation targets, not gates for this brief dispatch;
full-cycle and scooping success remain unverified until observed. A brief GUI scene check is sufficient
for this scope, with visual evidence retained where feasible.
- 2a `--mode tasks --tracker dls` → gate E3: ≥ 8/10 tasks complete in both kinematic env and Isaac.
  Report the paired duration difference and terminal distance (Fig. 5 analog).
- 2b `--mode cycle --cycles 1 --tracker dls --dig fixed --terrain truth` (offline) → gates:
  - **E0** the run ends with status `ok`, without NaN or exceptions, and every stage is visited once.
  - **E1** joint tracking \|q_target − q_meas\| max < 0.05 rad in MOVE/CARRY (CLAUDE.md gain criterion). DIG is reported only (contact).
  - **E2** model gap: the Isaac command log replayed through `KinematicArmEnv` (τ, v_max nominal) from the same q₀. MOVE final tip divergence < `CX_WP_TOL_END_M`; report RMS (this is the sim-vs-training-model error).
  - **E3** MOVE and CARRY reach the final waypoint within tolerance in 30 s.
  - **E4** selected target XY lies within the truth pile base radius (pile_scale × spread ≈ 3.2 m at defaults) of the truth brick centroid, and outside the drop zone.
  - **E5 (scooping)** `captured_max ≥ 1` after DIG. Delivered count is reported only.
  - **E6** every handoff logs a zero-confirmed interval.
- 2c same as 2b with `--terrain lidar` (needs internet for the OS1 asset). Gates E0, E4, and in addition: LiDAR
  target z vs truth surface \|Δz\| reported.
- 2d (report only) `--tracker ppo --policy runs/tracker_smoke/policy.npz`.
- GUI, once (CLAUDE.md habit): `--cycles 2 --terrain lidar` and watch 60 s: the bucket enters the pile, bricks leave
  with the bucket, carry swings without hitting the drop wall, the dump drops bricks inside. Tune I-17/I-19
  only with this check, and record the tuned values in the `CX_*` block with `[SIM]` + date.

Failure handling: if E5 fails, tune `CX_FD_PEN_M` / curl and lift values (I-17) in the GUI. Do not change
brick physics, drive gains or LiDAR settings (protected).

---

## 9. Commands (PowerShell, repo root)

```powershell
# Tier 0 — host (either interpreter)
C:\anaconda3\python.exe -m pytest tests -q
$env:PATH = "C:\conda_envs\exc_core;C:\conda_envs\exc_core\Library\bin;C:\conda_envs\exc_core\Scripts;" + $env:PATH
C:\conda_envs\exc_core\python.exe -m pytest tests -q

# Protection guard (must print nothing / 0 deletions)
git diff --name-only 50d3abd -- assets demos pyproject.toml CLAUDE.md SETUP.md README.md tests/test_core.py tools/analyze_demo.py excavator_core/__init__.py excavator_core/kinematics.py excavator_core/lidar.py excavator_core/gridmap.py excavator_core/sensors.py sim_isaac/_bootstrap.py sim_isaac/sim_sensors.py sim_isaac/collect_boulder_demo.py sim_isaac/probe_excavator.py sim_isaac/probe_sensors.py sim_isaac/scene_bringup.py sim_isaac/view_demo.py
git diff --numstat 50d3abd -- excavator_core/interface.py

# Tier 1 — Isaac Python, no SimulationApp (never pass -I)
& C:\isaacsim\python.bat learning\train_tracker_ppo.py --timesteps 1024 --n-envs 8 --seed 0 --out runs\tracker_smoke
& C:\isaacsim\python.bat learning\export_policy.py --run runs\tracker_smoke --verify
& C:\isaacsim\python.bat learning\eval_tracker.py --dls --tasks 10 --seed 123 --max-steps 200 --write-tasks runs\tasks_P01-P10.json
& C:\isaacsim\python.bat learning\eval_tracker.py --policy runs\tracker_smoke\policy.npz --tasks 10 --seed 123 --max-steps 200

# Tier 2 — brief bounded Isaac smoke (process timeout also covers startup/shutdown)
powershell -NoProfile -ExecutionPolicy Bypass -File tools\run_bounded_smoke.ps1 -RunArgs '--headless --tracker ppo --policy runs/tracker_smoke/policy.npz --terrain lidar --select-s 8 --max-sim-s 10 --max-wall-min 2' -Out runs/isaac_ppo_lidar_final -TimeoutSec 180
powershell -NoProfile -ExecutionPolicy Bypass -File tools\run_bounded_smoke.ps1 -RunArgs '--headless --mode tasks --tracker ppo --policy runs/tracker_smoke/policy.npz --max-sim-s 5 --max-wall-min 2' -Out runs/isaac_ppo_tasks_final -TimeoutSec 180

# Original full-cycle evaluation examples, for separately requested follow-up work:
& C:\isaacsim\python.bat sim_isaac\run_continuous_excavation.py --headless --mode tasks --tracker dls --tasks-file runs\tasks_P01-P10.json
& C:\isaacsim\python.bat sim_isaac\run_continuous_excavation.py --headless --mode cycle --cycles 1 --tracker dls --dig fixed --terrain truth
& C:\isaacsim\python.bat sim_isaac\run_continuous_excavation.py --headless --mode cycle --cycles 1 --tracker dls --dig fixed --terrain lidar
& C:\isaacsim\python.bat sim_isaac\run_continuous_excavation.py --headless --mode cycle --cycles 1 --tracker ppo --policy runs\tracker_smoke\policy.npz --terrain truth
& C:\isaacsim\python.bat sim_isaac\run_continuous_excavation.py --mode cycle --cycles 2 --tracker dls --terrain lidar   # GUI 60 s check
& C:\isaacsim\python.bat tools\replay_target_selection.py runs\continuous_*\log.npz
```
`python.bat` can wait at a prompt after a failure. Run it from PowerShell with `&`, not through
`cmd //c` from MSYS bash (quoting breaks).

---

## 10. Risks and unknowns

- **ACT unavailable.** There are no demos, no RGB logging and no ACT code. Any "learned digging" claim is
  impossible in this scope; DIG is the paper's own Fixed Dig baseline. Future work: record RGB
  (`D435ifSim`, already in `sim_sensors`) + 11-D proprio with `collect_boulder_demo`-style teleop, then
  train ACT (lerobot or the original ACT repo) behind `ChunkExecutor`.
- **Brick contact vs. the kinematic training model.** The env ignores contact loads. E1 and E2 measure
  this gap; position drives at 1.6e7 should keep free-space error small, while DIG is reported only.
- **κ and I-17 values are guesses.** They are tagged `[SIM]`, and only GUI-tuned values may replace them.
- **LiDAR occlusion and render cadence.** The front mount sees the pile only while the arm is away (CLAUDE.md
  v1 lesson). OBSERVE therefore happens after DUMP. RTX behavior with `render=False` gaps is unverified.
- **Online OS1 asset.** Use `--terrain truth` when offline.
- **Selector thresholds tuned for soil.** Slope [10°, 45°] and roughness on a 0.2 m grid of 0.5 m bricks
  may reject most cells. If Tier 0 #9 passes but E4 finds no candidates in Isaac, log the per-filter
  rejection counts (add them to `stats`) before changing any value.
- **Wall time** with 380 bricks + RTX is unmeasured for 40 s sim cycles. If 2b exceeds 20 min, rerun
  with `--n 200` and record that in the summary. Do not change the scene defaults.

## 11. Review checklist (for the follow-up review by this session)
R1 protection guard clean; interface block insert-only. R2 core imports only numpy and core (test passes).
R3 every `CX_*` paper value matches §1 (p.4–6). R4 obs order and dimension match §6.4; reward terms match Eq. 2.
R5 the env and MotionInterface share `shape_tracker_action` and the dead zone. R6 temporal selector logic matches
§6.2 exactly (tests 9–10). R7 PPO kwargs match `CX_PPO`; buffer 10240. R8 the runner reuses the scene through D4
without editing `collect_boulder_demo.py`. R9 summary.json contains E0–E6 with numbers and no performance
wording. R10 every claim in the result report is backed by a run directory under `runs/`.
