# Review — brick → box end-to-end PPO implementation (against `brick_box_ppo_design.md`)

Reviewer: the design session (2026-10-21). This was a read-only review plus lightweight core checks. No simulation
or training was run by the reviewer.

Files reviewed: `excavator_core/brick_box.py`, the `BB_*` block in `interface.py`, `sim_isaac/brick_box_env.py`,
`learning/train_brick_box_ppo.py`, `sim_isaac/smoke_brick_box.py`, `tests/test_brick_box.py`, plus the run outputs in
`runs/brick_box_smoke_*`.

## Re-review (supersedes the first pass's B1/B2)

**B1 — WITHDRAWN as stated.** The coder confirmed that the historical `headless2` command was `[.2, 0, 0, .2]`, not +0.2
on all four joints. With that command, the recorded response `[0.0384, 0.000348, 1.77e-5, 0.0772]` is correct: boom and
cab tracked about 100 % and the uncommanded stick and bucket stayed near zero. My mistake was projecting the later
source code backward onto the run. The current smoke adds `joint_response_probes`: each joint alone at ±0.2 for 4
steps, asserting requested target displacement > 1e-3, response > 10 % of requested, and final tracking error < 0.05
rad. Together these imply ≥ about 30 % response.

**B2 — superseded by the coordinator's snapshot-reset contract.** The contract is a bounded settle, then one
reset-time velocity zeroing, with the pre-zero speed disclosed and no writes during `step`. The code matches it:
- `reset_prezero_max_speed` and `reset_static_equilibrium_claim=False` are reported in info.
- The OBB separating-axis penetration check `max_box_penetration ≤ 0.03 m` (corner order and 15 axes checked) is in
  place, plus min corner z ≥ −0.02, box margin, bucket clearance and base drift.
- `step()` and the terminal hold only apply drive targets and step physics.
- The smoke asserts no spontaneous deposit after a stationary reset.
- `original3` is no longer evidence.

**Validation doc**: the boom/cab-only response row is correct for that command, so that item is withdrawn. The
380-brick default claim still needs the final artifact (below).

## Should fix (none block the user's test; status as of code 20:19:26)

| # | Finding | Repro / fix |
|---|---|---|
| S1 ✅ fixed (per-run `run-*` subdir via `mkdtemp`; `--init-checkpoint` preflight) | A fresh `--train` into an existing `--checkpoints` dir crashes at the **first** checkpoint (`save_pair` raises `FileExistsError` for `step_N`) after 10k sim steps. Resuming from an early checkpoint in a dir that already holds later ones collides too. | Call `save_pair` twice with the same destination. Fix: preflight the directory (refuse if non-empty and not resuming), or write into a per-run subdirectory. |
| S2 ✅ fixed (oriented leading corner ≥ outer face 5.53 − 0.02, impact speed logged) | The fence probe asserts only centroid x > 4 + 1.47, which a brick half-way through the 0.06 m panel would pass. The observed run is physically fine: min x 5.8725 − half-x 0.34 = **5.5325 ≈ outer face 5.53**, so the brick reached the fence and stopped. | Assert leading face ≥ 5.53 − tol and log the impact speed, so the "true fence audit" claim can be checked. |
| S3 ✅ fixed (`RewardState(Ψ₀)` at reset) | `RewardState.best` starts at 0, so the first step pays `2·Ψ₀` with zero action (0.02 in a core repro; larger when the bucket starts near the pile). | Set `best = Ψ₀` at reset. |
| S4 | The potential's reach and captured terms include **deposited** bricks. After the novel-deposit reset of `Ψ_best`, Ψ is inflated by the brick just dropped next to the bucket, which starves the next cycle's shaping. This has no effect at `BB_GOAL_COUNT = 1`. | Pass the `~deposited` mask, as the observation already does, before raising the goal count. |
| S5 | If success, underground or no_reachable is revoked during the 60-step terminal hold, the episode resumes after 1 s of uncontrolled time that `step_count` does not count. | This is acceptable. Document it, or count the hold toward the time limit. |
| S6 | `supported()` compares against the support's AABB top, so a brick resting on a **tilted** brick is under-credited. This is conservative: it can miss real deposits but never pays for fake ones. | Document it. Revisit if the goal count rises. |
| S7 | `env max_wall_s = 180` is hard-wired for train `--resume/--predict-steps`. A 380-brick construction (≤ 800 settle steps) plus resets (≤ 4 × 210) may exceed it. | Expose it as a CLI argument. |
| S8 ✅ fixed (count check, seed notice) | `load_pair` does not check `n_bricks`, and the resumed metadata silently replaces the CLI `--seed`. | Check or warn. |
| S9 | With a goal count above 1, the bucket approaching the box revokes earlier deposits inside 1.1 m (−10, then +10 on withdrawal). The net is zero, but it is high-variance. | Note only. |

## Coder adaptations (assessed)
- **Support check** (ground, or a still chain of AABB-overlapping bricks, tolerance 3.5 cm): a sound extra guard
  against counting hovering or perched bricks; it is conservative (S6). It costs about 6 ms for 380 bricks per
  control step (core timing).
- **First-deposit anti-repeat** (`ever`/`novel`; `Ψ_best` resets only on a first-ever deposit): correct. The
  deposit term is a count delta, so remove-and-replace nets zero and cannot reopen the shaping budget. The
  core test covers it.
- **`initial_z` lift origin**: fixes a flaw in my design, where bricks high in the pile would have looked "lifted".
- **Adaptive reset settling** (`BB_EXTRA_*`, bounded; geometry, material and thresholds unchanged): fine. The
  recovery path now poses the arm before settling, which fixes the earlier gap where it settled at the USD default
  pose.

## Verified
- **Preservation**: 51 baseline hashes. Only `interface.py` differs, and only by additions (0 removed lines; the
  `CX_*` block is intact). `collect_boulder_demo.py`, `sim_sensors.py`, `_bootstrap.py`, `lidar.py` and the assets are
  unchanged against HEAD. Robot drive gains and the pinned base are as in the source.
- **Box**: `add_drop_zone(drop_x, drop_y, drop_radius, drop_wall_h)` is called with the original defaults. The
  smoke audits 48 static panels (transform, scale and orient), a pad with no collider, and that no `/World/Box` exists.
- **Metric**: corners within 1.45 m, centroid z < 0.8, min z ≥ −0.02, at rest, supported, bucket segment
  > 1.1 m, `over_wall` from the last outside sample, `initial_inside` excluded, 10-step streak, not latched. The task
  metric is `D_final` after the 60-step hold. Physical drop probe: still at control step 13, credited at 22, rest z
  0.09922 = half-height.
- **Flags**: terminated covers success, nonfinite, base drift, underground and no_reachable; truncated is only
  `t ≥ 600`. SB3 `DummyVecEnv` bootstraps the time limit through `TimeLimit.truncated`.
- **Actions and observations**: actions are clipped to [-1, 1] and scaled by `BB_RATE_MAX`. Bounds are intersected with
  the joint limits and `q_meas ± 0.15`, per substep, using measured q. They drive real PhysX with no numpy proxy
  (confirmed by the isolated probes below). The observation is 57-D and finite, deposited bricks are excluded from the nearest-8, and
  `privileged_obs=True` with `lidar_policy_input=False`. LiDAR is info-only and returned 24,199 points headless.
- **VecNormalize, checkpoints, guards**:
  - The smoke runs VecNormalize with `training=False` and asserts its stats are unchanged.
  - Checkpoints are written to a temporary directory and published atomically with a sha256 manifest and a
    compatibility check. Resume uses `reset_num_timesteps=False`.
  - `learn()` runs only with `--train` **and** `BB_ALLOW_TRAIN=1`, so the entrypoint stays executable for later use.
  - The smoke patches `learn`, `train`, `Adam.step` and `backward` to raise. The model hash is equal before and after,
    and `num_timesteps = 0`.
- **Core tests**: 51 passed (reviewer re-run, current code).

## Final artifact — `runs/brick_box_smoke_gui_final` (GUI, default 380 bricks, 20:19:24)
Every value below is read from `summary.json`, not projected from the source.
- **Status**: `status=passed`, `summary_passed=true`, no timeout, 107.9 s.
- **Fence and deposit probes**: 48 static panels at `/World/DropZone`, no new box. Drop rest z 0.099224 against
  half-height 0.099225. Still at control step 13, credited at 22. Initial-inside excluded, held-above-rim rejected.
  The outside probe stays outside (centroid 5.8725).
- **Isolated ±0.2 single-joint response** (8 rows; commanded action recorded in each row): measured/requested is
  boom 97 / 107 %, stick 102 / 103 %, bucket 100 / 100 %, cab 98 / 97 %. Final tracking error ≤ 0.0026 rad, effort
  read OK.
- **All four joints at +0.2**: `[0.0387, 0.0745, 0.1084, 0.0771]` rad.
- **Snapshot reset**: attempt 0, pre-zero max speed 0.279 m/s (disclosed), `static_equilibrium_claim=False`, max OBB
  penetration 1.93 mm, returned brick and joint velocities 0.
- **Base and policies**: max base drift 5.3e-6 m / 2.1e-5 rad. Zero, random and untrained predict ran 4 steps each
  with finite results and `D_final = 0` (no success claimed). The forced timeout and post-done reset paths ran.
- **No training**: model hash `acd27862…` is equal before and after, `num_timesteps = 0`, normalisation unchanged,
  `optimizer_steps = 0`. LiDAR returned 24,265 points with `lidar_error=None`.
- **Caveats**:
  - `summary.json` names `viewport.png`, but **the file does not exist**. Claim no screenshot.
  - The S1/S2/S3/S8 source edits (20:19:26) are 2 s **newer** than this artifact. The fixed fence assert and the
    initial-potential change are therefore not yet exercised in the simulator; they await the coder's small headless
    regression. They are low-risk and covered by core tests.
  - `docs/brick_box_ppo_validation.md` (20:11) is stale. It must be updated to the snapshot reset, this artifact,
    380 bricks, the isolated responses, and no image.

## Verdict
**Ready for the user's inference-only test** (end-to-end physical PPO environment, no training), on the evidence
of `runs/brick_box_smoke_gui_final`. The first pass's B1 is withdrawn (stale evidence) and B2 is resolved by the snapshot
contract.

Two conditions remain:
1. Update the validation doc as listed above.
2. Record a passing result for the pending post-edit headless regression.

S4–S7 and S9 are documented limitations, not blockers. No learned scooping, carrying or depositing is claimed.
