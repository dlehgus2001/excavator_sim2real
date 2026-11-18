"""시뮬 굴착기 → URDF + 링크별 STL 메시 (Jetson·ROS·보정 도구용). SimulationApp 없이 USD 만 연다.

    C:\\isaacsim\\python.bat sim_isaac\\export_urdf.py                      # → assets/urdf/
    C:\\isaacsim\\python.bat sim_isaac\\export_urdf.py --mesh-prefix package://excavator_description/meshes/

- 운동학·관절 한계·작동기 한계 = `excavator_core/interface.py` (`excavator_core.urdf.build_urdf`).
- 메시 = USD 의 **보이는 메시**를 링크 좌표 그대로 이진 STL 로(콜라이더 아님). 바퀴는 원기둥.
- 질량 = 시뮬이 쓰는 질량 모델(`--mass-model`, 기본 I.MASS_MODEL)을 메모리 위 USD 에 적용한 뒤 읽는다
  (`_bootstrap.apply_machine_mass` + 바퀴 `set_wheel_mass`) — USD 파일은 안 바꾼다.
- 충돌 형상은 넣지 않는다(보정·시각화엔 필요 없고, USD 콜라이더는 링크마다 상자 하나라 모양이 다르다).
- 운동학을 USD 관절 원점과 대조하고, 다르면 멈춘다.
"""
import argparse
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "sim_isaac"))
from excavator_core import interface as I, urdf as U  # noqa: E402

LINKS = ("base_link", "cab", "boom", "stick_cyl", "stick", "bucket_cyl", "bucket", *I.WHEEL_LINKS)


def write_stl(path, verts, tris):
    """이진 STL (법선은 면에서 계산)."""
    v = np.asarray(verts, np.float32)[np.asarray(tris)]
    n = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    rec = np.zeros(len(v), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    rec["n"], rec["v"] = n, v
    with open(path, "wb") as f:
        f.write(b"excavator_sim2real export_urdf".ljust(80, b" "))
        f.write(np.uint32(len(rec)).tobytes())
        f.write(rec.tobytes())


def check_kinematics(stage, robot):
    from pxr import UsdPhysics
    want = {n: np.asarray(xyz, float) for n, _, _, _, xyz, _ in U.ARM_JOINTS if n != "bucket_tip_joint"}  # 날끝은 USD 에 없다
    want.update({f"{w}_joint": np.asarray(xyz, float) for w, xyz in U.WHEEL_ORIGINS.items()})
    for prim in stage.Traverse():
        if not prim.IsA(UsdPhysics.Joint) or prim.GetName() not in want:
            continue
        j = UsdPhysics.Joint(prim)
        p0, p1 = np.array(j.GetLocalPos0Attr().Get(), float), np.array(j.GetLocalPos1Attr().Get(), float)
        r0, r1 = j.GetLocalRot0Attr().Get(), j.GetLocalRot1Attr().Get()
        err = np.abs(p0 - want[prim.GetName()]).max()
        if err > 1e-4 or np.abs(p1).max() > 1e-6 or abs(r0.GetReal()) < 1 - 1e-6 or abs(r1.GetReal()) < 1 - 1e-6:
            raise SystemExit(f"USD 관절 {prim.GetName()} 이 interface 와 다르다: pos0 {p0} (기대 {want[prim.GetName()]})")
        want.pop(prim.GetName())
    if want:
        raise SystemExit(f"USD 에 없는 관절: {sorted(want)}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--usd", default=str(ROOT / "assets/excavator/excavator.usd"))
    p.add_argument("--out", default=str(ROOT / "assets/urdf"))
    p.add_argument("--name", default="excavator")
    p.add_argument("--mesh-prefix", default="meshes/", help="URDF 의 메시 경로 앞부분 (ROS: package://<pkg>/meshes/)")
    p.add_argument("--mass-model", choices=I.MASS_MODELS, default=I.MASS_MODEL)
    p.add_argument("--actuator", choices=I.ACTUATOR_MODELS, default=I.ACTUATOR_MODEL)
    p.add_argument("--limits", choices=("sim", "usd"), default="sim",
                   help="sim = I.JOINT_LIMITS (시뮬이 쓰는 값), usd = 에셋 원본 I.JOINT_LIMITS_USD")
    p.add_argument("--scale", type=float, default=1.0, help="길이 배율 (토크·속도 한계는 그대로 — urdf.build_urdf)")
    args = p.parse_args(argv)

    from pxr import Usd
    import _bootstrap as B
    stage = Usd.Stage.Open(str(Path(args.usd).resolve()))
    robot = stage.GetDefaultPrim().GetPath().pathString
    check_kinematics(stage, robot)
    if args.mass_model != "usd":
        B.apply_machine_mass(stage, robot, model=args.mass_model)
        B.set_wheel_mass(stage, robot)
    out = Path(args.out)
    (out / "meshes").mkdir(parents=True, exist_ok=True)
    inertials, meshes = {}, {}
    for nm in LINKS:
        prim = stage.GetPrimAtPath(f"{robot}/{nm}")
        inertials[nm] = B._read_mass(prim)
        mesh = B._link_visual_mesh(stage, prim)
        if mesh is not None:
            write_stl(out / "meshes" / f"{nm}.stl", *mesh)
            meshes[nm] = f"{nm}.stl"
            print(f"  {nm}: {len(mesh[1])} 삼각형")
    total = sum(m for m, _, _ in inertials.values())
    note = f"mass_model={args.mass_model} limits={args.limits} total_mass={total:.0f}kg"
    text = U.build_urdf(scale=args.scale, inertials=inertials, meshes=meshes, mesh_prefix=args.mesh_prefix,
                        limits=I.JOINT_LIMITS if args.limits == "sim" else I.JOINT_LIMITS_USD,
                        actuator=args.actuator, name=args.name, note=note)
    path = out / f"{args.name}.urdf"
    path.write_text(text, encoding="utf-8", newline="\n")
    # 검산: 만든 URDF 의 FK = core FK
    from excavator_core import kinematics as K
    rng = np.random.default_rng(0)
    qs = rng.uniform(I.JLIM_LO_NOMINAL, I.JLIM_HI_NOMINAL, (200, 4))
    geom = K.geom_from_scene((0, 0, 0), scale=args.scale)
    err = max(np.abs(U.link_pose(text, q)[1] - K.forward(q, geom)[0]).max() for q in qs)
    print(f"{path}  ({note}, 메시 {len(meshes)} 개, URDF FK − core FK 최대 {err:.1e} m)")
    sys.stdout.flush()
    os._exit(0 if err < 1e-6 * max(1.0, args.scale) else 1)


if __name__ == "__main__":
    main()
