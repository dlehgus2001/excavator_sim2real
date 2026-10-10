"""
probe_camera.py — Isaac Sim 6.0.1 의 Camera(RGB+Depth) API 를 실측한다.

찾는 것: (1) Camera 클래스 위치, (2) 생성·해상도·FOV(focal/aperture)·클리핑 설정법,
(3) RGB·Depth 를 어떤 메서드/키로 읽는지, (4) headless 에서 프레임이 실제로 채워지는지.
D435if 사양(depth FOV 87°×58°, RGB 69°×42°, 0.3~3 m)을 넣기 전 토대.

실행:
    C:\\isaacsim\\python.bat sim_isaac\\probe_camera.py
"""

from __future__ import annotations

import sys

from isaacsim import SimulationApp                                    # noqa: E402

simulation_app = SimulationApp({"headless": True})                   # headless 라도 카메라 렌더는 됨

import numpy as np                                                    # noqa: E402

from _bootstrap import (USD_PATH, add_dome_light, banner,            # noqa: E402
                        get_stage, load_api)

from excavator_core import interface as I                             # noqa: E402


def find_camera():
    for mod, cls in [("isaacsim.sensors.camera", "Camera"),
                     ("isaacsim.core.experimental.objects", "Camera"),
                     ("omni.isaac.sensor", "Camera")]:
        try:
            m = __import__(mod, fromlist=[cls])
            return getattr(m, cls), f"{mod}.{cls}"
        except (ImportError, AttributeError):
            continue
    return None, None


def main() -> int:
    banner("카메라 프로브 — RGB + Depth API")

    api = load_api()
    world = api["World"](stage_units_in_meters=1.0)
    world.scene.add_default_ground_plane()
    add_dome_light(get_stage())
    pp = "/World/excavator"
    api["add_reference_to_stage"](usd_path=str(USD_PATH), prim_path=pp)

    CamCls, where = find_camera()
    print(f"\n  Camera 클래스: {where}")
    if CamCls is None:
        print("  Camera 클래스 못 찾음 — 후보 모듈 전부 실패")
        return 1

    cam = None
    try:
        cam = CamCls(prim_path="/World/probe_cam",
                     position=np.array([8.0, 0.0, 4.0]),      # 굴착기 앞쪽 위에서 내려봄
                     frequency=20, resolution=(320, 240))
        print("  Camera 생성 성공 (320x240)")
    except Exception as ex:
        print(f"  Camera 생성 실패: {type(ex).__name__}: {ex}")
        return 1

    world.reset()
    try:
        cam.initialize()
        print("  initialize() 성공")
    except Exception as ex:
        print(f"  initialize() 실패: {type(ex).__name__}: {ex}")

    # depth 프레임 요청 (있으면)
    for meth in ["add_distance_to_image_plane_to_frame",
                 "add_distance_to_camera_to_frame"]:
        if hasattr(cam, meth):
            try:
                getattr(cam, meth)()
                print(f"  depth 활성화: {meth}()")
            except Exception as ex:
                print(f"  {meth} 실패: {ex}")

    # 카메라는 렌더가 몇 프레임 돌아야 채워진다
    for _ in range(30):
        world.step(render=True)

    banner("설정 메서드 (FOV/aperture/클리핑/해상도)")
    for m in sorted(dir(cam)):
        if any(k in m for k in ("focal", "aperture", "clipping", "resolution",
                                "horizontal", "vertical", "projection", "fov")):
            print(f"    {m}")

    banner("RGB / Depth 읽기")
    # RGB
    for meth in ["get_rgba", "get_rgb"]:
        if hasattr(cam, meth):
            try:
                img = np.asarray(getattr(cam, meth)())
                print(f"  {meth}() -> shape={img.shape} dtype={img.dtype} "
                      f"min={img.min()} max={img.max()}")
            except Exception as ex:
                print(f"  {meth}() 실패: {ex}")
    # current_frame 키
    if hasattr(cam, "get_current_frame"):
        try:
            f = cam.get_current_frame()
            print(f"  get_current_frame() 키: {list(f.keys()) if isinstance(f, dict) else type(f)}")
            if isinstance(f, dict):
                for k, v in f.items():
                    a = np.asarray(v)
                    if a.dtype != object and a.size > 1:
                        finite = a[np.isfinite(a)] if a.dtype.kind == "f" else a
                        rng = (f"min={finite.min():.3f} max={finite.max():.3f}"
                               if finite.size else "empty")
                        print(f"    [{k}] shape={a.shape} {a.dtype}  {rng}")
        except Exception as ex:
            print(f"  get_current_frame() 실패: {ex}")
    # 직접 depth 메서드
    for meth in ["get_depth", "get_distance_to_image_plane"]:
        if hasattr(cam, meth):
            try:
                d = np.asarray(getattr(cam, meth)())
                fin = d[np.isfinite(d)]
                print(f"  {meth}() -> shape={d.shape} {d.dtype}  "
                      f"depth range {fin.min():.3f}~{fin.max():.3f} m" if fin.size
                      else f"  {meth}() -> empty")
            except Exception as ex:
                print(f"  {meth}() 실패: {ex}")
    return 0


if __name__ == "__main__":
    code = main()
    simulation_app.close()
    sys.exit(code)
