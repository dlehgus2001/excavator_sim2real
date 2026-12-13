"""Exercise independent PC490s and soil in a single headless PhysX scene.

Run with Isaac Sim python.bat. A fixed valve trace supplies drive targets,
never poses, during the timed passes. No viewport or per-step host readback.
"""
import argparse
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np
import warp as wp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from excavator_core import hydraulics as H, interface as I, kinematics as K, real_shape as RS  # noqa: E402

HZ = int(I.PHYSICS_HZ)
DT = 1. / HZ
STAGGER = 31
SPACING = 22.  # Each worksite has a 20 m rigid apron.
wp.set_module_options({"enable_backward": False})


def target_trace(kind, initial, order):
    """Reach, dig, curl, lift, swing and unload. Generate once before timing."""
    dig = (2.5, 1., 2.63, 1.5, 1.64) if kind == "cut" else (1.5, 2.36, .83, 1.4, 2.1)
    durations = (*dig, .3, .66, 1.3, 2.6, 2.)
    # Signed one-based valve axes (S, Q, W, D, E, pause, U, pause, A, pause).
    actions = (-2, 1, 2, 3, -1, 0, 4, 0, -3, 0)
    valves = H.WorksiteValves(initial, dt=DT, swing=True)
    geom = K.geom_real()
    path = []
    for command, duration in zip(actions, durations):
        lever = np.zeros(4)
        if command:
            lever[abs(command) - 1] = np.sign(command)
        for _ in range(round(duration * HZ)):
            q = valves.target.copy()
            target = valves.step(lever, q)
            v = (K.forward(q + DT * valves.intent, geom)[0] - K.forward(q, geom)[0]) / DT
            path.append(np.r_[target[order], valves.velocity[order], v])
    return np.asarray(path, dtype=np.float32)


@wp.kernel
def _targets(age: wp.array(dtype=int), path: wp.array2d(dtype=float), position: wp.array2d(dtype=float),
             velocity: wp.array2d(dtype=float), intent: wp.array(dtype=wp.vec3)):
    e = wp.tid()
    t = age[e] - HZ - e % STAGGER
    if t < 0:
        intent[e] = wp.vec3()
        return
    t = wp.min(t, path.shape[0] - 1)
    for j in range(4):
        position[e, j] = path[t, j]
        velocity[e, j] = path[t, j + 4]
    intent[e] = wp.vec3(path[t, 8], path[t, 9], path[t, 10])


def make_world(app, tmp, kind, n):
    import carb
    import omni.usd
    from isaacsim.core.cloner import Cloner
    from isaacsim.core.simulation_manager import SimulationManager
    from pxr import Usd, UsdGeom, UsdPhysics, PhysxSchema
    from _bootstrap import import_urdf_stage, load_api, set_arm_joint_limits
    from soil_height_scene import HeightSoilScene
    from soil_grid.solver import make_site
    from teleop_real import set_worksite_drives

    asset, usd = import_urdf_stage(app, ROOT / "assets/urdf_real/excavator_real.urdf", tmp, "batch_pc490",
                                   fix_base=False, self_collision=True)
    path = asset.GetDefaultPrim().GetPath()
    context = omni.usd.get_context()
    context.new_stage()
    for _ in range(6):
        app.update()
    stage = context.get_stage()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
    world = load_api(verbose=False)["World"](
        stage_units_in_meters=1., physics_dt=DT, rendering_dt=DT, backend="warp", device="cuda:0",
        sim_params=dict(use_gpu_pipeline=True, enable_scene_query_support=False))
    # Headless physics only. All pose I/O is via the PhysX tensor view.
    # Turning Fabric off alone would re-enable per-frame USD writes.
    SimulationManager.enable_fabric(False)
    settings = carb.settings.get_settings()
    for name in ("updateToUsd", "updateVelocitiesToUsd", "updateParticlesToUsd", "updateForceSensorsToUsd"):
        settings.set_bool("/physics/" + name, False)
    scene = next(p for p in stage.Traverse() if p.IsA(UsdPhysics.Scene))
    phys = PhysxSchema.PhysxSceneAPI.Apply(scene)
    phys.CreateSolverTypeAttr("PGS")
    phys.CreateEnableGPUDynamicsAttr(True)
    phys.CreateBroadphaseTypeAttr("GPU")
    phys.CreateGpuFoundLostAggregatePairsCapacityAttr(max(4096, 16 * n))
    phys.CreateGpuTotalAggregatePairsCapacityAttr(max(4096, 16 * n))

    prefix = "/World/sites"
    cloner = Cloner()
    cloner.define_base_env(prefix)
    paths = cloner.generate_paths(prefix + "/site", n)
    source = paths[0]
    UsdGeom.Xform.Define(stage, source)
    robot = stage.DefinePrim(source + "/Machine", "Xform")
    robot.GetReferences().AddReference(str(usd), path)
    variants = robot.GetVariantSets()
    if "Physics" in variants.GetNames():
        variants.GetVariantSet("Physics").SetVariantSelection("physx")
    art = next(p for p in Usd.PrimRange(robot, Usd.TraverseInstanceProxies())
               if p.HasAPI(UsdPhysics.ArticulationRootAPI))
    suffix = art.GetPath().pathString[len(source):]
    set_worksite_drives(stage)
    set_arm_joint_limits(stage, I.REAL_JOINT_LIMITS, verbose=False)
    HeightSoilScene(stage, make_site(kind), root=source + "/Soil")
    width = int(np.ceil(np.sqrt(n)))
    indices = np.arange(n)
    positions = np.c_[indices % width - width // 2, indices // width - width // 2, np.zeros(n)]
    cloner.clone(source_prim_path=source, prim_paths=paths, positions=(positions * SPACING).astype("f"),
                 replicate_physics=True, base_env_path=prefix, root_path=prefix + "/site_", copy_from_source=False)
    world.reset()
    view = world.physics_sim_view.create_articulation_view(prefix + "/site_*" + suffix)
    if view.count != n or tuple(view.shared_metatype.link_names) != RS.LINKS:
        raise RuntimeError("unexpected PhysX articulation count or link order")
    return world, view


def benchmark(world, view, kind, material, repeats):
    from soil_grid import kernels as k
    from soil_grid.solver import SoilBatch
    from soil_grid.coupling import WorksiteContact
    from teleop_real import Q0
    device = wp.get_device("cuda:0")
    n = view.count
    # PhysX may enumerate clones in a different order to USD.
    root = view.get_root_transforms().numpy().copy()
    origins = np.rint(root[:, :3] / SPACING) * SPACING
    if len(np.unique(origins, axis=0)) != n:
        raise RuntimeError("expected distinct site origins")
    root[:, :3] = origins + [0., 0., .002]
    root[:, 3:] = [0., 0., 0., 1.]
    order = [I.JOINT_NAMES.index(name.removesuffix("_joint")) for name in view.shared_metatype.dof_names]
    path = wp.array(target_trace(kind, Q0, order), dtype=float, device=device)
    ids = wp.array(np.arange(n), dtype=wp.uint32, device=device)
    pose = wp.array(root, dtype=float, device=device)
    q0 = wp.array(np.tile(Q0[order], (n, 1)), dtype=float, device=device)
    rest = wp.zeros((n, 6), dtype=float, device=device)
    target = wp.empty_like(q0)
    rate = wp.zeros_like(q0)
    b = SoilBatch(n, site=kind, material=material, device=device)
    contact = WorksiteContact(b, wp.array(origins, dtype=wp.vec3, device=device))
    links = view.get_link_transforms()

    def compute():
        wp.launch(_targets, n, inputs=[b.s.age, path, target, rate, b.intent], device=device)
        contact.step(links)

    compute()
    wp.synchronize_device(device)
    with wp.ScopedCapture(device=device) as graph:
        compute()

    times = []
    frames = len(path) + STAGGER - 1
    for _ in range(repeats):
        b.reset()
        wp.copy(target, q0)
        rate.zero_()
        view.set_root_transforms(pose, ids)
        view.set_root_velocities(rest, ids)
        view.set_dof_positions(q0, ids)
        view.set_dof_velocities(rate, ids)
        world.physics_sim_view.update_articulations_kinematic()
        for i in range(HZ + frames):
            if i == HZ:
                wp.synchronize_device(device)
                start = time.perf_counter()
            actual = view.get_link_transforms()
            if actual.ptr != links.ptr:
                wp.copy(links, actual)
            wp.capture_launch(graph.graph)
            view.set_dof_position_targets(target, ids)
            view.set_dof_velocity_targets(rate, ids)
            view.apply_forces_and_torques_at_position(contact.forces, contact.torques, contact.points, ids, True)
            world.step(render=False)
        wp.synchronize_device(device)
        times.append((time.perf_counter() - start) * 1000 / frames)
        ledger = b.s.ledger.numpy()
        loaded = ledger[:, k.TAKEN] > 0.
        delivered = ledger[:, k.BOXED] > 0.
        if (not np.isfinite(ledger).all() or not np.isfinite(view.get_link_transforms().numpy()).all()
                or not np.all(b.s.age.numpy() == HZ + frames) or not loaded.all() or not delivered.all()):
            raise RuntimeError(f"invalid pass, loaded {loaded.sum()}/{n}, delivered {delivered.sum()}/{n}")
        print(f"PhysX {kind}  {n} sites  {frames} frames  {times[-1]:.3f} ms/batch step  "
              f"delivered {delivered.sum()}/{n}  median {np.median(ledger[:, k.BOXED]) * 1e3:.3f} L", flush=True)
    ms = np.median(times)
    print(f"{device.name}  {kind}  {n} sites  median {ms:.3f} ms/batch step  "
          f"{n * 1000 / ms:,.0f} site steps/s", flush=True)


def main():
    from _bootstrap import default_urdf_tmp, use_ascii_tempdir
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site", choices=("cut", "trench"), default="trench")
    parser.add_argument("--count", type=int, default=512)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--material", choices=tuple(I.REAL_SOIL_MATERIALS), default="default")
    parser.add_argument("--tmp", type=Path, default=default_urdf_tmp() / "worksite_benchmark")
    args = parser.parse_args()
    if min(args.count, args.repeats) < 1:
        parser.error("count and repeats must be positive")
    tmp = use_ascii_tempdir(args.tmp)
    from isaacsim import SimulationApp
    app = SimulationApp({"headless": True, "hide_ui": True})
    try:
        world, view = make_world(app, tmp, args.site, args.count)
        benchmark(world, view, args.site, args.material, args.repeats)
    except Exception:
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
