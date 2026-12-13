"""USD checks for the cut/trench artwork. Run with Isaac Python or usd-core."""
import numpy as np
import pytest

from excavator_core import interface as I, real_shape as RS
from sim_isaac.real_visuals import apply_pc490_appearance

pytest.importorskip("pxr.Usd")
from pxr import Usd, UsdGeom, UsdPhysics


def test_pc490_replaces_only_visuals(tmp_path):
    stage = Usd.Stage.CreateInMemory()
    bodies = []
    for link in RS.LINKS:
        body = UsdGeom.Xform.Define(stage, "/" + link).GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(body)
        UsdGeom.Xform.Define(stage, f"/{link}/{link}_visual_0")
        collider = UsdGeom.Cube.Define(stage, f"/{link}/{link}").GetPrim()
        UsdPhysics.CollisionAPI.Apply(collider)
        bodies.append(body)

    path = apply_pc490_appearance(stage, tmp_path, bodies)
    for body in bodies:
        link = body.GetName()
        assert body.HasAPI(UsdPhysics.RigidBodyAPI)
        assert not UsdGeom.Xformable(body).GetOrderedXformOps()
        collider = body.GetChild(link)
        assert collider.HasAPI(UsdPhysics.CollisionAPI)
        assert UsdGeom.Imageable(collider).ComputeVisibility() == "inherited"
        old = body.GetChild(link + "_visual_0")
        assert UsdGeom.Imageable(old).ComputeVisibility() == "invisible"
        skin = body.GetChild("PC490")
        assert UsdGeom.Imageable(skin).ComputeVisibility() == "inherited"
        assert any(p.IsA(UsdGeom.Mesh) for p in skin.GetChildren())

    asset = Usd.Stage.Open(path)
    for prim in asset.Traverse():
        assert prim.GetTypeName() in {"Scope", "Xform", "Mesh", "Shader", "Material"}
        assert not any("physics" in api.lower() for api in prim.GetAppliedSchemas())
        if prim.IsA(UsdGeom.Xformable):
            assert not UsdGeom.Xformable(prim).GetOrderedXformOps()
        if prim.GetAttribute("inputs:file"):
            assert prim.GetAttribute("inputs:file").Get().resolvedPath

    def vertices(prim):
        return np.vstack([np.asarray(UsdGeom.Mesh(p).GetPointsAttr().Get(), float)
                          for p in prim.GetChildren() if p.IsA(UsdGeom.Mesh)])

    for link, pivot in (("boom", I.REAL_P_STICK), ("stick", I.REAL_P_BUCKET)):
        shaft = UsdGeom.Mesh.Get(stage, f"/{link}/PC490/rod")
        points = np.asarray(shaft.GetPointsAttr().Get(), float)
        pin = points[np.abs(points[:, 0] - pivot[0]) < 0.010]
        np.testing.assert_allclose(pin.mean(axis=0), pivot, atol=1e-7)

    # The monitor tracks the centre of the bevelled ends of the five teeth.
    points = vertices(stage.GetPrimAtPath("/bucket/PC490"))
    tips = points[points[:, 0] > I.REAL_P_TIP[0] - 0.003]
    assert len(tips) == 4 * I.REAL_BUCKET_TEETH
    np.testing.assert_allclose(tips.mean(axis=0), I.REAL_P_TIP, atol=1e-7)
    z = vertices(asset.GetPrimAtPath("/PC490/jacket"))[:, 2]
    assert (z.min(), z.max()) == pytest.approx((-0.5, 0.5))


def test_belts_turn_independently_without_moving_the_track_frame(tmp_path):
    from sim_isaac.crawler_visuals import CrawlerVisuals

    stage = Usd.Stage.CreateInMemory()
    base = UsdGeom.Xform.Define(stage, "/base_link").GetPrim()
    apply_pc490_appearance(stage, tmp_path, [base])
    crawler = CrawlerVisuals(base)
    lap = crawler.along[-1]
    for side in (0, 1):
        velocity = np.zeros(2)
        velocity[side] = .2
        crawler.advance(velocity, .05)
        crawler.update()
        for mesh, start, normals, tag, face_tag in crawler.layers:
            pts = np.asarray(mesh.GetPointsAttr().Get())
            nrm = np.asarray(mesh.GetNormalsAttr().Get())
            moving = tag // crawler.steps == side
            moving |= (tag - 2 * crawler.steps) // 2 == side
            assert moving.any() and not moving.all()
            np.testing.assert_allclose(pts[~moving], start[~moving], atol=1.e-7)
            np.testing.assert_allclose(pts[:, 1], start[:, 1])
            assert np.linalg.norm(pts[moving] - start[moving], axis=1).mean() > .005
            np.testing.assert_allclose(np.linalg.norm(nrm, axis=-1),
                                       np.linalg.norm(normals, axis=-1), atol=2.e-6)
            # The bottom run travels toward the rear.
            bottom = moving & (start[:, 2] < .005) & (abs(start[:, 0] - I.REAL_TRACK_CENTER_X_M) < .075)
            if bottom.any():
                np.testing.assert_allclose(pts[bottom, 0] - start[bottom, 0], -.01, atol=2.e-6)

        # A complete lap returns the shoes. Wheel angle stays continuous.
        crawler.advance(velocity, (lap - .010001) / .2)
        crawler.update()
        mesh, start, _, tag, _ = crawler.layers[0]
        wheel = tag == 2 * crawler.steps + 2 * side
        a = np.asarray(mesh.GetPointsAttr().Get())[wheel].copy()
        crawler.advance(velocity, .000002 / .2)
        crawler.update()
        b = np.asarray(mesh.GetPointsAttr().Get())[wheel]
        np.testing.assert_allclose(a, b, atol=.000005)
        crawler.distance.fill(0.)
        crawler.update()
        for mesh, start, *_ in crawler.layers:
            np.testing.assert_allclose(mesh.GetPointsAttr().Get(), start, atol=1.e-7)
    assert not UsdGeom.Xformable(base).GetOrderedXformOps()
    assert not any(prim.HasAPI(UsdPhysics.CollisionAPI) for prim in stage.Traverse())


def test_instanced_cylinder_ends_follow_the_original_pins(tmp_path):
    from excavator_core import real_design, urdf
    from sim_isaac.real_visuals import HydCylinders

    stage = Usd.Stage.CreateInMemory()
    path = apply_pc490_appearance(stage, tmp_path, [])
    cyl = HydCylinders(stage, jacket=path)
    text = urdf.build_real_urdf()
    for q in ([-.75, 1.6, .9, 0.], [-.52, 1.2, -.4, -.7], [-.45, .96, 1.8, .85]):
        poses = {name: urdf.link_pose(text, np.asarray(q), name) for name in RS.LINKS[1:]}
        cyl.update(poses)
        np.testing.assert_allclose(cyl.hose_points(poses), real_design.joint_hoses(poses), atol=5.e-8, rtol=0.)
        pos, ori, size = (v.Get() for v in (cyl.parts.positions, cyl.parts.orientations, cyl.parts.scales))
        for parts, (_, a, b, _, _) in zip(cyl.cyl, RS.hyd_cylinder_segments(poses)):
            for kind, pin in (("barrel", a), ("rod", b)):
                i = parts[kind].i
                direction = np.array(ori[i].GetNormalized().Transform((0., 0., 1.)), dtype=float)
                # USD PointInstancer uses half-precision quaternions.
                np.testing.assert_allclose(np.asarray(pos[i]) - .5 * direction * size[i][2], pin, atol=.00025)
    for prim in stage.Traverse():
        assert not prim.HasAPI(UsdPhysics.RigidBodyAPI)
        assert not prim.HasAPI(UsdPhysics.CollisionAPI)


def test_retained_soil_does_not_lag_a_swing_or_pass_through_the_cheeks():
    from pxr import Gf
    from excavator_core import guidance, soil_height
    from sim_isaac.soil_height_scene import BucketLoadVisual
    from sim_isaac.soil_render import BucketFill

    stage = Usd.Stage.CreateInMemory()
    link = UsdGeom.Xform.Define(stage, "/World/Machine/bucket")
    pose = link.AddTransformOp()
    bucket = soil_height.BucketGeom.real()
    fill = BucketFill(stage, bucket, link.GetPrim())
    legacy = BucketLoadVisual(stage, bucket, link.GetPrim())
    for ratio in (.12, .54, 1., 1.14):
        R, _ = guidance.link_frames(np.array([-.62, 1.24, 2.06, 0.]))["bucket"]
        for visual in (fill, legacy):
            visual.update(R, ratio * bucket.capacity)
        # Move only the physical link, including a reversal and skipped
        # visual updates. Even a single stale frame produces a visible gap.
        parts = (fill.root, fill.grains.cloud, legacy.xf, legacy.mxf)
        for yaw in (.4, .6, -.7, -1.55):
            r, p = guidance.link_frames(np.array([-.62, 1.24, 2.06, yaw]))["bucket"]
            matrix = np.eye(4)
            matrix[:3, :3], matrix[:3, 3] = r, p
            pose.Set(Gf.Matrix4d(*matrix.T.ravel()))
            cache = UsdGeom.XformCache()
            for part in parts:
                world = np.asarray(cache.GetLocalToWorldTransform(part.GetPrim())).T
                local = np.asarray(UsdGeom.Xformable(part.GetPrim()).GetLocalTransformation()).T
                np.testing.assert_allclose(world, matrix @ local, atol=1.e-9)
        # Check the outside of each actual grain prototype, not its centre.
        cloud = fill.grains.cloud
        radii = [np.abs(np.asarray(UsdGeom.Mesh.Get(stage, path).GetPointsAttr().Get())[:, 1]).max()
                 for path in cloud.GetPrototypesRel().GetTargets()]
        y = np.asarray(cloud.GetPositionsAttr().Get())[:, 1]
        scales = np.asarray(cloud.GetScalesAttr().Get())[:, 1]
        extent = np.abs(y) + scales * np.array(radii)[np.asarray(cloud.GetProtoIndicesAttr().Get())]
        assert np.max(extent) < bucket.inner_width / 2
        assert np.max(np.abs(fill.points[:, 1])) < bucket.inner_width / 2
    for visual in (fill, legacy):
        visual.update(R, 0.)
    assert not (fill.shown or legacy.shown or legacy.mshown)
    for prim in stage.Traverse():
        assert not prim.HasAPI(UsdPhysics.RigidBodyAPI)
        assert not prim.HasAPI(UsdPhysics.CollisionAPI)
