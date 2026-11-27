# excavator_sim2real

Shared **Isaac Sim 6.2.0** foundation for excavator research at SNU Civil & Environmental
Engineering (HRG Lab).

**The default machine is the lab's real scaled excavator**: a Fumotec PC-490 (Komatsu PC490LC, 1:14.5)
crawler RC model, boom 49 cm, 19 kg. Its model is `assets/urdf_real/excavator_real.urdf` (the file to hand to
Jetson / ROS / calibration tools), built from tape measurements. Start with:

```powershell
<ISAAC>\python.bat sim_isaac\teleop_real.py      # stands on its tracks, keyboard teleop, hydraulic valves (GUI)
<ISAAC>\python.bat sim_isaac\view_urdf.py        # just look at the model
```

The brick, soil (MPM), LiDAR and Isaac Lab scenes still run on the earlier **full-scale sim excavator**
(USD, boom 4.571 m). They have not been ported to the scaled model yet:

| Capability | What you get | Entry point |
|---|---|---|
| **Real scaled machine (default)** | Tracks standing on the ground (lift/tilt/slide reported), self-collision stops, PC490LC-11 look and real-time pacing. Valve response follows the **hydraulic model measured on the Jetson** (`excavator_core/hydraulics.py`): delay, first-order lag, deadzone, per-direction gain, the bucket's encoder-space link ratio, and boom+stick flow sharing. Swing is enabled by default (U/O); use `--no-swing` to lock it. The bucket limits (−32…119°) and joint speed limits are measured. Boom/stick limits and torques are still estimates from the old sim. | `sim_isaac/teleop_real.py` |
| **Earthwork sites on simple soil (real machine)** | `--site cut`: the machine stands on soil with a 14 cm, 7.4 L cone-shaped pile in front to cut (8.8 L once loosened: about 6 full buckets, fits in one dump box). On both sites all ground within about 1 m of the machine is soil you can dig down to 20 cm (only the pad under the machine and the dump box spot are hard). `--site trench`: flat ground; the target is the yellow outline, 12 cm deep. A dump-truck-style box (open rectangular bed, 44 × 20 × 11 cm = 9.7 L, enough for all the loosened target soil) stands 45° to the left: raise the boom over its wall and open the bucket to dump; soil heaps up inside and spills over a full wall. The cut site has the same box at the same place; `T` swaps the truck (empties the box and counts trucks and shipped volume), for repeated runs or a larger pile. The soil is a 1 cm height map drawn as a mesh, not particles: the bucket carves it and carries ≈ 1.5 L struck plus a heap above the mouth at the angle of repose (≈ 1.7 L heaped); the heap slides off when the mouth tilts or the bucket accelerates (swing start/stop), so soil can be dropped on the way, cutting resistance follows the McKyes wedge equation (equals Rankine passive pressure for a smooth vertical wall), loose soil slumps to its angle of repose, undisturbed walls stand below the cohesive stand-up height, and cut soil bulks by the swell factor. The soil torque slows the hydraulic valves, so deep cuts stall. | `sim_isaac/teleop_real.py --site`, `excavator_core/soil_height.py` |
| **Machine guidance monitor (real machine)** | A side window left of the viewport, like the grade monitor next to a real operator's seat: target surface vs current soil and bucket tip. A big readout (tip above / on / below the target, in cm), a light bar, a section through the arm plane (soil, target line, soil still to cut in red, overdig in blue, the machine), a plan view coloured by soil − target, plus left/right blade-edge heights, reach, bucket angle and swing. Target: trench = −12 cm inside the yellow outline (digging on to the −20 cm floor shows as overdig), cut = original ground z 0; heightmap / no soil fall back to the current ground. `--no-monitor` turns it off; `P` also saves the monitor image. | `teleop_real.py`, `excavator_core/guidance.py` |
| **Brick (boulder) interaction** | Keyboard teleop: scoop from a brick pile → swing → dump into a fenced drop zone. Episodes are saved as demonstrations. Brick size/mass/friction distributions are configurable. | `sim_isaac/collect_boulder_demo.py` |
| **3D LiDAR pile detection** | Simulated Ouster OS1 128-channel RTX LiDAR on a fixed tripod facing the machine (or cab-mounted). Self-filtering of the machine, an accumulated height map, and pile detection compared against ground truth. | `collect_boulder_demo.py --lidar` |
| **Joint-angle sensing** | Joint angles read from the simulator into a hardware-style sensor contract (`JointState`). Kept at an *emulation* level on purpose — model your own encoder on top. | `excavator_core/sensors.py`, `sim_isaac/sim_sensors.py` |

> **Step-by-step installation guide: [`SETUP.md`](SETUP.md)** (Korean, with screenshots).
> Follow it from Step 0; every step ends with a ✅ check.

---

## Requirements

| Item | Requirement |
|---|---|
| OS | Windows 11 (Windows 10 is not supported by Isaac Sim 6.2.0) |
| GPU | NVIDIA RTX with **16 GB+ VRAM** (GPUs without RT cores, e.g. A100/H100, are not supported) |
| Driver | **595.97** exactly (the version Isaac Sim 6.2.0 was tested on) |
| RAM / Disk | 32 GB+ / 50 GB+ free on SSD |
| Network | Required — Isaac default assets and the Ouster sensor profile are fetched online |
| Software | Isaac Sim **6.2.0** standalone zip, Git, Miniconda |

Different GPUs are fine as long as they meet the above. Tested on an RTX 4070 Ti SUPER.

## Quick start

`<ISAAC>` is the folder you unzipped Isaac Sim into (e.g. `C:\isaacsim` or `C:\isaacsim-6.2.0`).

```powershell
# 1. Clone
git clone https://github.com/gshs18/excavator_sim2real.git
cd excavator_sim2real

# 2. Core tests — no Isaac needed
conda create -n exc_core python=3.12 numpy pytest -y
conda activate exc_core
python -m pytest tests -q                 # expect: 141 passed, 1 skipped
python tools\analyze_demo.py              # expect: FK residual mean 2.71e-06 m

# 3. Default machine: real scaled model (GUI; bundled Python — never pip-install isaacsim)
$env:PYTHONIOENCODING = "utf-8"           # avoid garbled Korean console output
<ISAAC>\python.bat sim_isaac\teleop_real.py
<ISAAC>\python.bat sim_isaac\teleop_real.py --stance pinned --view side   # base pinned, side camera
<ISAAC>\python.bat sim_isaac\teleop_real.py --site cut       # cut: soil cone (14 cm, 7.4 L) in front of the machine
<ISAAC>\python.bat sim_isaac\teleop_real.py --site trench    # trench: dig the yellow outline 12 cm deep, dump into the box 45° left
<ISAAC>\python.bat sim_isaac\teleop_real.py --heightmap assets\terrain\soilbox_20261120.npz --material default  # calibrated soilbox terrain

# 3b. Full-scale sim checks
<ISAAC>\python.bat sim_isaac\probe_excavator.py
<ISAAC>\python.bat sim_isaac\probe_sensors.py
<ISAAC>\python.bat sim_isaac\view_demo.py --slow 2 --loops 3
<ISAAC>\python.bat sim_isaac\scene_bringup.py

# 4. Brick demo collection (GUI)
<ISAAC>\python.bat sim_isaac\collect_boulder_demo.py
<ISAAC>\python.bat sim_isaac\collect_boulder_demo.py --randomize

# 5. LiDAR point cloud + pile detection
<ISAAC>\python.bat sim_isaac\collect_boulder_demo.py --headless --lidar   # numbers only, ~2-3 min
<ISAAC>\python.bat sim_isaac\collect_boulder_demo.py --lidar              # GUI
```

Expected values for each step are listed in `SETUP.md` (Steps 5–7-L, default machine = Step 6-R).

### Teleop keys (`teleop_real.py` and `collect_boulder_demo.py`)

Click the viewport once so the Isaac window has keyboard focus. Both scripts share the arm keys. In
`teleop_real.py`, `B` resets the pose and base and `P` saves a screenshot to `runs/teleop_real/`. `R` / `X` / `L` and
the brick-pile reset below apply only to `collect_boulder_demo.py`. With `--site cut|trench` (earthwork sites on simple
height-map soil), `R` resets the soil, `T` swaps the dump truck (empties the dump box) and `1` / `2` / `3` switch the soil to dry / default / moist. `teleop_real.py` keeps sim time equal to
wall time by default. It skips rendering frames when the GPU cannot keep up; `--no-realtime` turns this off.
To slow time down for hand-driven demonstrations, start with `--speed 0.5` (sim seconds per wall second) or press
`[` / `]` while running to step through 0.1 · 0.25 · 0.5 · 0.75 · 1×. Physics still steps in sim time, so the motion and
recorded data are unchanged; only the wall-clock pace changes.

| Key | Action |
|---|---|
| `Q` / `E` | boom down / up |
| `W` / `S` | stick + / − |
| `D` / `A` | bucket curl / open |
| `U` / `O` | cab swing left / right |
| `SPACE` | hold to freeze the arm |
| `TAB` | (`teleop_real.py`, flat ground) switch between work mode and **drive mode**. In drive mode `W`/`S` drive forward/back, `A`/`D` turn left/right, hold `SHIFT` for high speed. The arm holds its pose and the camera follows the machine |
| `R` | press **once** to start recording, once again to stop and save (`demos/boulder_<time>.npz`) |
| `B` | reset the brick pile (new episode; ignored while recording) |
| `X` | delete the last saved file |
| `L` | (with `--lidar`) save a LiDAR snapshot (`runs/lidar_<time>.npz`) |

The same commands are available as buttons in the **Excavator Teleop** panel, which also shows
the recording state and the live LiDAR detection result.

### LiDAR options

| Option | Meaning | Default |
|---|---|---|
| `--lidar-res 512\|1024\|2048`, `--lidar-hz 10\|20` | Scan density = a real OS1 operating mode (512/1024/2048 × 10 Hz, 512/1024 × 20 Hz). Points per scan ≈ 128 × resolution. | 512 × 10 Hz (~24k points) |
| `--lidar-show N` | Maximum points drawn in the GUI. **Display only** — detection always uses every point. `0` = draw all. | 8000 (within 25 m) |
| `--lidar-mount front\|cab` | Fixed tripod facing the machine / mounted on the cab (rotates with it) | `front` |
| `--lidar-front X Y H` | Tripod position: X, Y relative to the cab rotation axis (m); H = height above ground | `12 0 3` |
| `--lidar-pitch DEG` | Downward tilt | front 10°, cab 40° |

In the GUI, **magenta** = terrain points used for detection and **gray** = points removed as
machine body/arm/bucket.

---

## Repository layout

```
excavator_sim2real/
├── README.md                  this file
├── SETUP.md                   installation → run, step by step (Korean, screenshots)
├── CLAUDE.md                  project rules + verified facts (read automatically by Claude Code)
├── pyproject.toml             makes excavator_core installable (numpy only)
│
├── excavator_core/            PURE Python + numpy. Shared by simulation and real hardware.
│   ├── interface.py           the single place for every constant (tagged [URDF]/[SPEC]/[SIM]/[FIT]/[TODO])
│   ├── kinematics.py          URDF forward/inverse kinematics, link chain, scene geometry (geom_real = scaled model)
│   ├── urdf.py                URDF writers (full-scale sim + real scaled model)
│   ├── real_shape.py          scaled model collision shapes, masses, interference scan, track contact points
│   ├── real_design.py         scaled model visual design (PC490LC-11 look, visual only)
│   ├── hydraulics.py          scaled model valve response measured on the Jetson (command u → joint velocity)
│   ├── sensors.py             sensor contracts: JointState, ImuReading, RgbdFrame, LidarScan, SensorFrame
│   ├── gridmap.py             point cloud / depth → height grid → pile detection
│   └── lidar.py               LiDAR pose, range clip, machine self-filter, accumulated LidarMap, pile detection
│
├── sim_isaac/                 Isaac Sim 6.2.0 only. Scenes, sensors, physics.
│   ├── teleop_real.py         ★ default: real scaled model on its tracks, keyboard + hydraulic valves
│   ├── view_urdf.py           view a URDF in Isaac (--model real|sim, --physics, --still)
│   ├── real_visuals.py        moving cylinders/linkage/hoses and material finish for the scaled model
│   ├── export_urdf.py         writes assets/urdf (full-scale sim URDF)
│   ├── _bootstrap.py          API loading across Isaac versions, drive gains (rad↔deg), base pinning, lights
│   ├── sim_sensors.py         simulated joint/IMU/RGB-D readers and OusterSim (RTX LiDAR)
│   ├── probe_excavator.py     prints DOF order, joint limits, drive values from USD
│   ├── probe_sensors.py       joint + IMU read check
│   ├── view_demo.py           replays demos/ep_0044.npz, reports tracking error vs FK
│   ├── scene_bringup.py       loads the robot with joint/IMU/RGB-D sensors
│   └── collect_boulder_demo.py  brick pile + drop zone + keyboard teleop + recording (+ --lidar)
│
├── tools/
│   ├── analyze_demo.py        analyses the reference demo and re-verifies FK (no Isaac)
│   ├── export_real_urdf.py    writes assets/urdf_real (scaled model URDF + meshes) from interface.REAL_*
│   └── fit_bucket_linkage.py  fits the bucket 4-bar link dimensions to the measured encoder calibration
├── tests/                     141 passed, 1 skipped; must pass WITHOUT Isaac
│
├── assets/                    robot model (see below)
├── demos/
│   └── ep_0044.npz            reference demonstration (56 steps @ 10 Hz): acts (56,4), obs (56,22)
└── docs/img/                  screenshots used by SETUP.md
```

Generated at run time and **not** committed (`.gitignore`): `demos/boulder_*.npz` (your
recorded episodes), `runs/` (LiDAR snapshots), logs.

### What is in `assets/`

Everything needed to load the excavator is in the repository. No Nucleus server or external
files are required.

| File | Role | Used by the code? |
|---|---|---|
| `excavator/excavator.usd` (10.8 MB) | **The robot.** Self-contained: 11 meshes, 146 prims, default prim `/lunar_excavator`, articulation with 8 DOF. Its only external dependency is Isaac's built-in `OmniPBR.mdl` material. | **Yes** — `_bootstrap.USD_PATH` |
| `excavator/configuration/*.usd` | By-products of the URDF→USD converter (base / physics / sensor layers). `excavator.usd` does not reference them. | No |
| `excavator/config.yaml` | Converter settings at conversion time (2026-05). Paths inside point to the original machine. Kept for provenance. | No |
| `urdf/excavator.urdf` + `urdf/meshes/*.stl` | **The URDF to hand to ROS / Jetson / calibration tools.** Generated by `sim_isaac/export_urdf.py` from `interface.py` (kinematics, the sim joint limits, per-joint actuator limits, `bucket_tip` frame) and the USD (visual meshes in link frames, the `spec` mass model, 13.5 t). Cab is `continuous`. No collision geometry. `tests/test_urdf.py` checks it against the core FK. | For export |
| `urdf_real/excavator_real.urdf` + `urdf_real/meshes/*.stl` | **The default machine: the real scaled model** (Fumotec PC-490 = Komatsu PC490LC 1:14.5 crawler model). Kinematics come from tape-measured pin distances (boom 49, stick 23.5, bucket pin→tip 16.5 cm). Collision shape = Komatsu PC490LC-11 spec-sheet dimensions / 14.5 plus side profiles traced from video. Visual design meshes are in `meshes/visual/`. Mass is 19 kg in total, split by spec component ratios. Bucket limits (−32…119°) and joint speed limits are measured on the Jetson (2026-11-19). Boom/stick limits and torques are estimates from the old sim, to be recalibrated. Generated by `tools/export_real_urdf.py` from `interface.REAL_*`. It is *not* the sim asset scaled down; the link proportions differ. | **Yes** — `teleop_real.py`, `view_urdf.py` |
| `excavator_with_meshes.urdf` | Source of the kinematic constants in `interface.py` (`[URDF]` tags). It references `meshes/*.stl`, which are **not** included, and has the old Unity joint limits — use it as a kinematics reference, not for loading. | Reference only |
| `excavator.urdf` | Older Unity conversion with primitive geometry. **Its cab, stick and bucket origins differ from the USD** (e.g. stick 0.52 m instead of 3.16 m) — do not use. | No |

**Default machine structure** (`urdf_real`): `base_link` (the point where the swing axis meets the ground) ─ cab (z)
─ boom (y) ─ stick (y) ─ bucket (y). The tracks are fixed to `base_link`. Joint angle 0 = links in a straight line with the
boom horizontal. The encoder offsets are to be calibrated.

**Full-scale sim robot structure** (identical in USD and URDF):

```
base_link ─┬─ wheel_fl / wheel_fr / wheel_bl / wheel_br   (continuous)
           └─ cab ──(z)── boom ──(y)── stick ──(y)── bucket   (revolute)

Joint limits in the asset files [rad]: cab ±π, boom [-0.6981, 0.5091], stick [-0.7131, 1.2217], bucket [-0.1000, 2.7800]
Joint limits used by the sim [rad]:    cab continuous (±10 turns), boom [-0.6981, 1.1345], stick [-1.0297, 0.7679], bucket [-0.5236, 2.7800]
Link lengths: boom 4.571 m, stick 3.158 m, bucket 1.455 m   (full scale)
```

The asset's joint limits come from the original Unity game controller, not from a real machine (the stick passed
through the boom at +70°, digging depth was 3.1 m). Since 2026-11-10 the sim overrides them at load time with
`interface.JOINT_LIMITS` (matched to a 14 t class wheeled excavator's working range and to mesh interference), and
uses per-joint actuator torque/speed limits (`interface.ACTUATOR_MODEL`). The asset files themselves are unchanged.
See `CLAUDE.md` for the evidence.

The DOF order in the articulation is **not** the natural order: `[cab, wheel×4, boom, stick,
bucket]`. Always look joints up **by name** at run time.

---

## Architecture rules

```
excavator_core/   pure Python + numpy. Never imports isaacsim / omni / pxr / carb / torch.
sim_isaac/        depends on Isaac Sim only. Fills the sensor contracts, applies commands.
tests/            must pass without Isaac Sim.
```

1. `excavator_core` never imports Isaac. The same code must run on the real robot's computer.
   `test_no_isaac_imports` enforces this.
2. All constants live in `excavator_core/interface.py`, each tagged with its source.
   `[TODO]` marks values that must be confirmed on real hardware — do not treat them as final.
3. Decisions and geometry (FK/IK, grids, detection) belong in the core. The simulation is a
   thin shell that produces sensor data.
4. Keep the `exc_core` conda environment numpy-only. Create a separate environment for plotting or learning.

## Verified facts (Isaac Sim 6.2.0, 2026-10)

| Check | Result |
|---|---|
| Kinematics | URDF FK matches the recorded tip of `ep_0044` with a **mean residual of 2.7e-6 m** |
| Replay (`view_demo.py`) | FK vs sim max 0.0005 m. Joint tracking error mean 0.046 / max 0.14 rad with the realistic mass model (cab hits the 200 kN·m drive limit on the demo's sharp swing starts); 0.0082 / 0.0197 rad with `--mass-model usd` |
| Brick demo | 380 bricks, drop zone, teleop and recording verified in the GUI |
| LiDAR | Front tripod (512 × 10 Hz): ~24k points/scan, pile-centre error **0.39 m**. The fixed sensor sees only the near face of the pile. Cab mount (1024 res, 4 s swing, 60 scans): 0.27 m |

Pitfalls already solved (details in `CLAUDE.md`):
- Revolute drive attributes in USD are in **degrees**. `set_arm_drive_gains()` converts them
  from radians and must be called **before** `world.reset()`.
- The original USD drive gains are too soft, so the boom sags under gravity. The code sets
  stiffness 1.6e7 / damping 2.5e4.
- The base is a free body on wheels. Demo and replay scripts pin it with `pin_base_to_world()`.
- Isaac's built-in `draw-point-cloud` writer applies the sensor pose a second time to
  world-frame points. The project draws its own points with `debug_draw` instead.
- Several Isaac APIs moved to `extsDeprecated/` in 6.2.0. They still load. Replacements are
  `isaacsim.core.experimental.*` and `isaacsim.sensors.experimental.rtx`.

## Open items (`[TODO]` in `interface.py`)

- Ouster **OS1 SR** specific specs (max range) — the public OS1 Rev7 datasheet values are used for now.
- LiDAR placement (tripod position/height, tilt) — set to match the real test site.
- Machine body boxes for self-filtering — measure on the real machine.

## Working on top of this

- Start your own branch: `git checkout -b <name>/<topic>`.
- If you get stuck, paste the full console output into Claude Code. It reads `CLAUDE.md`
  automatically and knows the project context.
- The full earlier research history (soil surrogate, BC dataset, autonomous dig cycle,
  research log) is preserved in git tag **`archive-v2-6.0.1`**. Code comments that say
  `RESEARCH_LOG [n]` refer to documents in that tag.
