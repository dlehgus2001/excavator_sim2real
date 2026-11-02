# Continuous excavation — implementation review

Reviewer: the designer session that wrote `docs/continuous_excavation_design.md`. Date: 2026-10-21.
Orca task `task_18d27d072cab`. Scope: the uncommitted working tree on top of `50d3abd`: new core,
learning, sim and tool files, `tests/test_continuous.py`, `docs/continuous_excavation_validation.md`
and the evidence under `runs/`. I edited no production code. My own checks were read-only and
lightweight: the host pytest run, numpy log analysis and one offline core script. No Isaac instance
was started.

Scope (coordinator-set): **brief error validation**. The design's 100 k-step training and 90 % gates
are replaced by a tiny PPO update, export parity and bounded real Isaac PPO actions. Training
performance is not a review criterion.

## Verdict

**PASS for the brief error-validation scope, with limitations.** I found no blocking code defect.
The validation doc's claims match the evidence I re-derived, including its explicit statement that
the smoke PPO's commands are zeroed by the dead zone. Two medium findings limit what the error
numbers mean (P2-1 actuator lag, P2-2 truth-terrain fallback). One medium finding is a robustness
limitation of the paper-faithful selector on bricks (P2-3). These should be fixed or stated before
any follow-up claims an end-to-end cycle or sim-vs-model agreement.

## Verified correct

| Area | Check | Evidence |
|---|---|---|
| Protected files | `git diff --name-only 50d3abd` over assets, demos, all protected core/sim/tests/docs paths → empty | my run; `runs/continuous_audit.json` |
| interface.py | 71 insertions, 0 deletions; all new names `CX_*`; values match design §6.1 and paper pp.4–6 | `git diff 50d3abd -- excavator_core/interface.py` |
| Tests | **36 passed** (24 original + 12 new), host Python, no Isaac/torch | my run of `python -m pytest tests -q` |
| Core purity | new core modules import only numpy and core; `test_no_isaac_imports` covers them | source |
| PPO hyperparameters | n_steps 128, batch 1024 (min'd for smoke), 3 epochs, lr 1e-4, clip 0.2, GAE 0.95, γ 0.99, pi/vf 2×256 Tanh, `VecNormalize(norm_obs, not reward, clip 10)` = paper p.4 + I-16 | `learning/train_tracker_ppo.py:74-78` |
| Observation | 38-D in paper order; joints replace cylinders; same `observation()` used in env and Isaac; pitch error sign = target − current, consistent in obs, reward and DLS | `excavator_core/tracker.py:30-44`; runner `:214` |
| Reward Eq. 2 | progress 5·(arrivals/K), distance 0.3·d/2.825, path 0.5·max(d/0.1−1,0), pitch 0.2·\|e\|/180, act 0.05/0.01/0.001, dead-zone 0.03·4z(1−z) with D=min(1.1·d_dz,1), braking only on the final carry waypoint, bonus 1/10 | `tracker.py:47-68` vs paper p.3–4 |
| Termination/reset | success or 200-step timeout; `TimeLimit.truncated` + unnormalized `terminal_observation` before per-env reset (SB3 bootstraps truncations); per-env τ/v-scale randomization | `tracker.py:116-145` |
| Action equivalence | env and `MotionInterface` share `shape_tracker_action` → `apply_deadzone` → `rate_from_cmd`; filter applied once per 20 Hz command, integration at 1/60 s | `tracker.py:121-128`, `motion.py:72-83` |
| Export | numpy MLP vs SB3 deterministic: max \|Δa\| **1.3e-8** on 1000 obs; save/load diff 0 | `runs/tracker_smoke/export_status.json`, `smoke_status.json` |
| Motion safety | single-source authority (rejections logged); 2 zero ticks with `q_target := q_meas` on handoff; watchdog 0.25 s; lead clamp ±0.10 rad; joint-limit clamp | `motion.py:27-83`; E6 in every summary |
| Temporal selector | 3-frame confirmation, 3-cell Chebyshev association, +0.10 replacement margin, >10-frame dropout drop, XY fixed while associated, no replacement-radius cap. Matches design §6.2 and paper p.4 | `terrain_target.py:163-207`; replay F: 0 jumps / 48 pairs |
| Fixed Dig | paper controller form: ±0.5 on active axes until \|u−u*\| ≤ 0.07, 0.15 s hold, 10 s timeout; joint-space targets I-17; labeled "NOT ACT" in code and in `summary.json["dig"]` | `motion.py:87-127` |
| Scene reuse | shim restores argv and SimulationApp class, asserts same app, never calls `main()`; recorded as `import_shim` in every summary | `_boulder_scene.py`; summaries |
| LiDAR | existing front mount (12.688, 0, 3), 10° pitch, 512×10 Hz; ~24.3 k points/scan, 78 scans; data resumes after 12 render-off steps (24 430 pts) | `runs/isaac_ppo_lidar_final/summary.json` |

## Findings

### P1-E: evidence scope, not a code bug. PPO never actuated Isaac
- Every MOVE tick in `runs/isaac_ppo_lidar_final`, `isaac_gui_lidar_smoke` and `isaac_ppo_tasks_final` (`log.npz`) has |a_raw| ≤ 0.011, below `CX_DEADZONE` 0.08. Logged `cmd` is exactly 0 on all 42 / 100 ticks, and q moved ≤ 0.003 rad. The cause is SB3's 0.01-gain action head after one update.
- "41 / 100 finite PPO ticks" therefore proves finite inference and plumbing up to `MotionInterface` only. The PPO E1 (0.0024 rad) and E2 (0.0045 m) values describe an idle, held arm.
- **Status:** the validation doc already states this correctly ("all applied commands zero … near-static hold"). Actuation evidence comes only from the DLS run, where `cmd` is nonzero on 72–97 % of ticks.
- **Condition:** any summary must keep this wording.
- **Coordinator disposition:** report it as a limitation. Do not scale the actor, and run nothing further. The MlpPolicy → nonzero Isaac actuation path therefore remains unexercised, which is a known limitation.

### P2-1: the training actuator lag does not match Isaac, so E2 mostly measures this mismatch
- **Reproduction:** least-squares fit of (q_target − q) ≈ τ·q̇ over MOVE ticks of `runs/isaac_dls_tasks_smoke/log.npz` with \|q̇\| > 0.2 rad/s. τ_eff = 0.0009 s (boom), 0.0012 s (stick), 0.0003 s (bucket), 0.0002 s (cab).
- The stiff 1.6e7 position drive responds within a step. Training randomizes τ ∈ U[0.05, 0.2] s, and the E2 reference model uses τ = 0.10 s (`CX_ACTUATOR_TAU_S`).
- The DLS E2 RMS of 0.139 m is therefore dominated by the model lagging behind Isaac, not by contact or dynamics. The paper's "deployment-matched" property holds for speed limits and the filter, but not for lag.
- **Fix (no new scope):** report E2 also with the fitted τ ≈ 0 model, and widen the τ randomization lower bound to include ~0 (`[SIM]`, keeping the `[TODO]` real-hydraulics value). τ is design choice I-12, so this is a design correction I am issuing.

### P2-2: the `--terrain truth` offline fallback cannot produce a target
- **Reproduction** (offline, core only): the existing `make_pile` layout (380 bricks, defaults), centers + 0.15 m, fed 20 times into `TerrainMap.add_points` → `candidates`.
- Result: `raw` 63 cells → **0 after morphology**, 0 candidates, target None. Center-only points are sparse: 1–5 per 0.2 m cell, and only 126 cells are observed.
- Design §6.8 and §9 still advertise this mode as the no-internet fallback. The validation doc correctly warns that it "must not be treated as a guaranteed target oracle", but no command in §9 can succeed.
- **Fix:** rasterize brick box top faces (dimensions and orientation are known at spawn) instead of centers, or mark the mode unsupported in the design doc. It was not used for any reported evidence.

### P2-3: the paper-faithful selector is fragile on bricks (limitation)
- Static scene, static arm, 78 LiDAR frames: per frame, `raw` ≈ 185 cells shrinks to 21–64 after open/close, and accepted candidates are 0 on most frames (`terrain_frames.json` stats).
- Replay: Spatial-Only output 0.38, Temporal 0.63 (0 jumps), compared with the paper's 98.7 % on soil. The 2 s window (`isaac_ppo_lidar_smoke`) ended `no_target`; 8 s succeeded.
- The selected target (5.788, −0.900, z 0.51) is a low flank cell 2.74 m from the brick centroid on the sensor-facing side. "Within pile radius" (3.17 m) is a weak check of target quality.
- No threshold was weakened, which is correct per the brief. Any brick-scale morphology or threshold change (e.g. skip the opening at 0.2 m cells) is `[SIM]` follow-up work and needs review.

### P3 (low)
1. **The selection window always runs its full length.** The target is accepted only at `t ≥ select_s − 0.1` (runner `:190`), so every cycle idles the full 8 s; the paper only *allows* 8 s. This costs time, not correctness.
2. **The episode-progress observation leaves its training range.** `steps/200` exceeds 1 after 10 s, while the MOVE timeout is 30 s and `eval_tracker` defaults to `--max-steps 600`. Clip it to 1, or set the horizon equal to the timeout.
3. **Tasks mode leaks state between tasks.** `start_task` resets neither `previous` (the previous-action obs) nor joint velocities after `set_joint_positions` (runner `:145-151`), so the first obs of task k+1 carries task k's action.
4. **Unreachable targets crash the run.** `predig_goal` raises `ValueError` on an unreachable target, which ends the run as `status: error` instead of trying the next candidate or `no_target`.
5. **Block placement differs from the design.** The `CX_*` block is appended after `if __name__ == "__main__":` (design D1 said before it). This is harmless, and the insert-only property holds.
6. **Arrival timing differs from training.** `advance()` runs at 60 Hz in Isaac and 20 Hz in the env. The effect on arrival timing is negligible.
7. **Two design Tier-0 tests have no pytest form.** Design tests #8 (DLS oracle) and #9 exist only as script evidence (`runs/dls_eval_smoke.json`: 10/10 in the env). This is acceptable under the replaced gates.

## Paper fidelity: faithful vs adapted (as implemented)

| Element | Implemented | Paper ref |
|---|---|---|
| Shared task-conditioned PPO tracker, 38-D obs, Eq. 2 with all weights, PPO hyperparameters | faithful in structure; joints replace cylinders; lengths ×κ=2.5 | pp.3–4 |
| Temporal Target Selector (Eq. 1 weights, thresholds, hysteresis) | faithful logic; 0.20 m protected cells; I-1…I-7 interpretations; 0.30 m soil threshold | pp.2–4 |
| 3-point waypoint planner, pre-dig offset | faithful; offset ×κ | pp.5–6 |
| Eq. 4 scheduler, motion interface, watchdog, zero handoff | faithful in form; zero-confirm is by construction (no hardware ack) | pp.4, 6 |
| ACT dig + lift | **absent**: paper's Fixed Dig baseline in joint space (I-17); chunk/replay are interfaces only | pp.3–5 |
| Training simulator | numpy kinematic model with emulated dead zone and lag (the paper does not specify its simulator); lag mismatched to Isaac (P2-1) | p.3 |
| Payload / 5-scoop evaluation | not attempted; DIG/CARRY/DUMP never visited in Isaac; captured/delivered 0/0 | pp.5–7 |

## What the evidence supports
- **Supported:**
  - Correct plumbing from LiDAR to TerrainMap to selector to pre-dig goal to the tracker interface, on the real scene and sensor.
  - Finite PPO inference in Isaac with exact export parity.
  - DLS-driven articulation through the shared motion interface: 3 of 4 attempted tasks done, max joint tracking error 0.0175 rad (< 0.05 criterion).
  - Protected-file integrity, and a stable temporal selector (0 jumps).
- **Not supported:** any PPO tracking ability, DIG/scooping, CARRY/DUMP, delivery, multi-cycle re-observation, and sim-vs-model agreement (P2-1).
