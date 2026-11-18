"""실기(Fumotec PC-490 1:14.5) URDF + 형상 메시를 interface.REAL_* 로 만든다. Isaac 불필요 — Jetson 에서도 돈다.

    python tools/export_real_urdf.py                     # → assets/urdf_real/excavator_real.urdf + meshes/*.stl
    python tools/export_real_urdf.py --mesh-prefix package://excavator_description/meshes/

운동학 = 줄자 실측. 형상 = Komatsu PC490LC-11 사양서 ÷ 14.5 + 영상 옆모습(보기용), 질량 = 사양서 ÷ 14.5³ (모형 무게 아님).
값과 출처는 interface.py 의 '실기 링크 기하'·'실기 형상' 절.
"""
import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from excavator_core import interface as I, kinematics as K, real_shape as RS, urdf as U  # noqa: E402


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default=str(ROOT / "assets/urdf_real/excavator_real.urdf"))
    p.add_argument("--name", default="excavator_real")
    p.add_argument("--mesh-prefix", default="meshes/", help="URDF 의 메시 경로 앞부분 (ROS: package://<pkg>/meshes/)")
    args = p.parse_args(argv)
    text = U.build_real_urdf(args.name, args.mesh_prefix)
    qs = np.random.default_rng(0).uniform(-np.pi / 2, np.pi / 2, (200, 4))
    err = max(np.abs(U.link_pose(text, q)[1] - K.forward(q, K.geom_real())[0]).max() for q in qs)
    if err > 1e-9:
        raise SystemExit(f"URDF FK 가 core FK 와 다르다: {err:.2e} m")
    out = Path(args.out)
    mdir = out.parent / "meshes"
    (mdir / "visual").mkdir(parents=True, exist_ok=True)
    for old in list(mdir.glob("*.stl")) + list((mdir / "visual").glob("*.stl")):
        old.unlink()                                     # 없어진 부품 파일이 남지 않게
    for k, (V, T) in RS.real_link_meshes().items():     # 충돌·질량 메시
        RS.write_stl(mdir / f"{k}.stl", V, T)
        print(f"  {k}: {len(T)} 삼각형, 부피 {RS.signed_volume(V, T) * 1e6:.0f} cm³, 질량 {I.REAL_MASS_KG[k]:.2f} kg")
    n_vis = n_tri = 0
    for link, groups in RS.real_visual_groups().items():   # 보이는 메시 (디자인) — 링크·색마다 하나
        for cname, (V, T), _rgba in groups:
            RS.write_stl(mdir / U.real_visual_file(link, cname), V, T)
            n_vis, n_tri = n_vis + 1, n_tri + len(T)
    print(f"  보이는 메시 {n_vis} 개 ({n_tri} 삼각형) → {mdir / 'visual'}")
    out.write_text(text, encoding="utf-8", newline="\n")
    tip0 = K.forward(np.zeros(4), K.geom_real())[0]
    print(f"{out}  (URDF FK − core FK 최대 {err:.1e} m, 관절각 0 의 날끝 {np.round(tip0, 3)} m, "
          f"총질량 {sum(I.REAL_MASS_KG.values()):.1f} kg)")


if __name__ == "__main__":
    main()
