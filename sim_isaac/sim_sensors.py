"""
sim_sensors.py — Isaac Sim 6.0.1 센서 → excavator_core 계약 변환 (sim 쪽 리더 층).

이게 sim 의 **센서 읽는 층**이다. 실물에선 hw_jetson 이 **같은 계약**(JointState,
ImuReading)을 실제 센서(AS5048A SPI, ICM-42688-P)로 채운다. 그 위의 모든 코드는
센서가 아니라 계약만 본다 → 파이프라인을 sim 에서 검증하고 실물에선 이 층만 교체.

Isaac 6.0.1 IMU (2026-07-21 실측):
  isaacsim.sensors.experimental.physics.{IMU, IMUSensor}
  IMU.create(path, translations=[[x,y,z]]) 로 프림 생성 → IMUSensor(imu) 로 래핑.
  sensor.get_data() → {linear_acceleration, angular_velocity, orientation(wxyz), time}
  ⚠️ get_data 는 **world.reset() 이후** 유효. 프림 생성은 reset **전에**.
"""

from __future__ import annotations

import numpy as np

from excavator_core import interface as I
from excavator_core.sensors import ImuReading, JointState, LidarScan, RgbdFrame


class BaseReader:
    """free base 차체 자세 판독기 (world.reset() 뒤 생성). PhysX 링크 자세를 직접 읽는다.

    read() → (base_xyz [3], R [3,3], wheel_centers [4,3] — I.WHEEL_LINKS 순).
    state() → excavator_core.base_state.BaseState (지지면 높이·기준 높이는 생성 때 받는다).
    reset() → 시작 자세로 차체를 되돌린다(속도 0) — 리셋 키용.
    """

    def __init__(self, robot, support_z: float, ref_z: float | None = None):
        from excavator_core import soil_mpm as S
        self._quat = S.quat_xyzw_to_matrix
        self.robot = robot
        view = robot._articulation_view
        self.pv = view._physics_view
        self.ib = view.get_body_index("base_link")
        self.iw = [view.get_body_index(n) for n in I.WHEEL_LINKS]
        self.support_z = float(support_z)
        p, _, _ = self.read()
        self.ref_z = float(p[2]) if ref_z is None else float(ref_z)
        self.pose0 = robot.get_world_pose()

    def read(self, wheel_rots: bool = False):
        tf = np.asarray(self.pv.get_link_transforms()).reshape(-1, self.pv.max_links, 7)[0]
        out = (tf[self.ib, :3].astype(float), self._quat(tf[self.ib, 3:]), tf[self.iw, :3].astype(float))
        if wheel_rots:
            out += (np.stack([self._quat(tf[i, 3:]) for i in self.iw]),)
        return out

    def state(self):
        """(base_xyz, R, BaseState). 들림은 바퀴 링크 실측 회전으로 접지면 상자 최저점을 잰다."""
        from excavator_core.base_state import base_state
        p, R, w, Rw = self.read(wheel_rots=True)
        return p, R, base_state(p, R, w, self.support_z, self.ref_z, wheel_rots=Rw)

    def reset(self):
        pos, quat = self.pose0
        self.robot.set_world_pose(position=pos, orientation=quat)
        self.robot.set_linear_velocity(np.zeros(3))
        self.robot.set_angular_velocity(np.zeros(3))


def read_joints(robot, arm_idx, t: float = 0.0) -> JointState:
    """Articulation → JointState (엔코더 대역). arm_idx 는 [boom,stick,bucket,cab] DOF 인덱스."""
    idx = list(arm_idx)
    q = np.asarray(robot.get_joint_positions()).ravel()[idx]
    qd = np.asarray(robot.get_joint_velocities()).ravel()[idx]
    return JointState(q=q, qd=qd, t=t)


class ImuSim:
    """Isaac IMU 센서를 계약(ImuReading)으로 읽어주는 래퍼.

    **world.reset() 전에** 생성해야 프림이 씬에 박힌다. read() 는 reset·step 후 호출.
    """

    def __init__(self, prim_path: str, translation=(0.0, 0.0, 0.0)):
        from isaacsim.sensors.experimental.physics import IMU, IMUSensor
        self.prim_path = prim_path
        self._sensor = IMUSensor(
            IMU.create(prim_path, translations=[list(map(float, translation))]))

    def read(self, t: float = 0.0) -> ImuReading:
        f = self._sensor.get_data(read_gravity=True)
        return ImuReading(
            lin_accel=np.asarray(f["linear_acceleration"], dtype=np.float64),
            ang_vel=np.asarray(f["angular_velocity"], dtype=np.float64),
            quat=np.asarray(f["orientation"], dtype=np.float64),
            t=float(f.get("time", t)))


class D435ifSim:
    """Isaac Camera 를 D435if 사양(FOV·거리)으로 세워 RgbdFrame 으로 읽는다.

    - hFOV 는 depth 이미저 기준(interface.CAM_DEPTH_FOV_DEG). focal length 로 맞춘다.
    - full_scale=True: v1 USD 는 실물 크기라 유효거리를 ×14.5 환산해 클리핑(각도는 스케일 무관).
    - **prim_path 를 링크 하위**로 주면 그 링크에 리지드 부착(팔 따라 움직임).
    생성은 world.reset() 전, 첫 read 는 reset + 렌더 몇 프레임 후.
    """

    def __init__(self, prim_path, position=None, orientation=None,
                 resolution=None, full_scale=True):
        from isaacsim.sensors.camera import Camera
        self.prim_path = prim_path
        res = tuple(resolution or I.CAM_RESOLUTION)
        self.res = res
        self.hfov, self.vfov = I.CAM_DEPTH_FOV_DEG
        near, far = I.CAM_RANGE_FULLSCALE_M if full_scale else I.CAM_RANGE_M
        self._near, self._far = near, far
        self.cam = Camera(prim_path=prim_path, position=position,
                          orientation=orientation, frequency=20, resolution=res)

    def initialize(self):
        self.cam.initialize()
        self.cam.add_distance_to_image_plane_to_frame()   # 수직 depth (image plane)
        # hFOV → focal length (현재 horizontal aperture 유지)
        ap = self.cam.get_horizontal_aperture()
        focal = ap / (2.0 * np.tan(np.radians(self.hfov) / 2.0))
        self.cam.set_focal_length(float(focal))
        # **렌더는 전부** 그린다(near 를 아주 작게): 가까운 팔이 뒤를 가려야 occlusion 이
        # 물리적으로 맞다. 유효거리(4.35~43.5) 밖은 read() 에서 depth 마스킹으로 처리한다.
        # near 를 4.35 로 두면 가까운 구조가 클리핑돼 사라져 가림을 과소평가한다.
        self.cam.set_clipping_range(0.05, max(1000.0, self._far * 2.0))
        return self

    def actual_fov_deg(self):
        """(hFOV, vFOV) 도. **vFOV 는 종횡비로 계산**(정사각 픽셀). Isaac 의
        get_vertical_fov 는 정사각 픽셀 강제 후에도 조정 전 aperture 로 vFOV 를
        오보고한다(실측 ~49° vs 실제 ~56.5°) → deproject 의 fy 가 틀려 재구성이
        반경으로 당겨졌다(RESEARCH_LOG [31]). hFOV 는 정확하므로 그걸로 파생한다."""
        hf = float(np.degrees(self.cam.get_horizontal_fov()))
        W, H = self.res
        vf = float(np.degrees(2.0 * np.arctan((H / W) * np.tan(np.radians(hf) / 2.0))))
        return hf, vf

    def read(self, t: float = 0.0) -> RgbdFrame:
        rgb = np.asarray(self.cam.get_rgb())
        depth = np.asarray(self.cam.get_depth(), dtype=np.float32)
        # 유효거리 밖은 nan (실물 D435if 도 범위 밖은 무효)
        depth = np.where((depth >= self._near) & (depth <= self._far), depth, np.nan)
        h, v = self.actual_fov_deg()
        return RgbdFrame(rgb=rgb, depth=depth, hfov_deg=h, vfov_deg=v, t=t)


def _rot_to_quat_wxyz(R):
    """회전행렬 → 단위 쿼터니언 (w, x, y, z). 가장 큰 성분으로 나눠 180° 회전에도 안정."""
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0:
        s = 2.0 * np.sqrt(1.0 + tr)
        q = (s / 4, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s)
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        q = ((R[2, 1] - R[1, 2]) / s, s / 4, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s)
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        q = ((R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, s / 4, (R[1, 2] + R[2, 1]) / s)
    else:
        s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        q = ((R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, s / 4)
    return tuple(float(v) for v in q)


class OusterSim:
    """Ouster OS1 128ch RTX LiDAR 를 달아 LidarScan(world 점군)으로 읽는다.

    Isaac 6.2.0 (2026-10-20 실측):
      isaacsim.sensors.experimental.rtx.{Lidar, LidarSensor, parse_generic_model_output_data}
      Lidar.create(path, config="OS1", variant=I.lidar_isaac_variant(res, hz)) — OS1 SR 전용
      프로파일은 없어 128ch 프로파일을 쓰고 거리는 core(lidar.clip_range)에서 LIDAR_RANGE_M
      으로 자른다. 출력은 CARTESIAN·WORLD 로 받아 world 점군 그대로 쓴다. 센서 에셋은 Isaac
      온라인 에셋 서버에서 받는다(인터넷 필요).
    - translation·rot 는 **부모 프림 기준** 위치 (3,)·회전행렬 (3,3). 부모가 cab 링크면 cab 과
      같이 돌고, /World 아래면 고정 센서다. 생성은 world.reset() 전.
    - draw=True 면 show() 로 뷰포트에 점군을 그린다(GUI).
    - ⚠️ 내장 `draw-point-cloud` writer 는 쓰지 않는다. `doTransform=True` 로 등록돼 점에 센서
      자세를 곱하는데, WORLD 출력 점에 또 곱해져 지면이 기울어진 벽처럼 그려졌다(10-20 GUI).
      대신 검출이 실제로 쓰는 world 점을 debug_draw 로 직접 그린다 — 보이는 것 = 계산하는 것.
    """

    def __init__(self, prim_path, translation, rot, variant=I.LIDAR_ISAAC_VARIANT,
                 draw=False, point_size=3.0):
        from isaacsim.core.experimental.utils.app import enable_extension
        enable_extension("isaacsim.sensors.rtx.nodes")         # GMO annotator 노드
        from isaacsim.sensors.experimental.rtx import (Lidar, LidarSensor,
                                                       parse_generic_model_output_data)
        self._parse = parse_generic_model_output_data
        self.prim_path = prim_path
        self.variant = variant
        self.point_size = float(point_size)                    # 픽셀
        self._draw = None
        self.lidar = Lidar.create(
            prim_path, config="OS1", variant=variant,
            translations=np.array([list(map(float, translation))]),
            attributes={"omni:sensor:Core:elementsCoordsType": "CARTESIAN",
                        "omni:sensor:Core:outputFrameOfReference": "WORLD"})
        self._set_local_rot(prim_path, rot)
        self.sensor = LidarSensor(self.lidar, annotators=["generic-model-output"])
        if draw:
            try:
                enable_extension("isaacsim.util.debug_draw")
                from isaacsim.util.debug_draw import _debug_draw
                self._draw = _debug_draw.acquire_debug_draw_interface()
            except Exception as ex:                          # 표시 실패해도 검출은 돈다
                print(f"  점군 표시 실패(무시): {type(ex).__name__}: {ex}")

    def show(self, kept, removed=None, sensor_pos=None, max_points=I.LIDAR_SHOW_MAX_POINTS,
             max_range_m=I.LIDAR_SHOW_RANGE_M):
        """world 점군을 뷰포트에 다시 그린다. kept=검출에 쓰는 점(자홍), removed=몸·팔로
        걸러낸 점(회색). **표시만 줄인다**: sensor_pos 에서 max_range_m 밖은 안 그리고, 둘을
        합쳐 max_points 가 넘으면 같은 비율로 솎는다. draw=False 면 아무것도 안 한다."""
        if self._draw is None:
            return
        sets = [np.empty((0, 3)) if p is None else np.asarray(p, dtype=np.float64)
                for p in (kept, removed)]
        if sensor_pos is not None and max_range_m:
            sp = np.asarray(sensor_pos, dtype=np.float64)
            sets = [p[np.linalg.norm(p - sp, axis=1) <= max_range_m] for p in sets]
        total = sum(len(p) for p in sets)
        step = max(1, int(np.ceil(total / max_points))) if max_points else 1
        self._draw.clear_points()
        for pts, color in zip(sets, [(1.0, 0.1, 0.9, 1.0), (0.55, 0.55, 0.6, 1.0)]):
            pts = pts[::step]
            if len(pts):
                n = len(pts)
                self._draw.draw_points([tuple(p) for p in pts.tolist()],
                                       [color] * n, [self.point_size] * n)

    @staticmethod
    def _set_local_rot(prim_path, rot):
        """에셋 루트(prim_path)의 로컬 회전을 회전행렬 rot (열 = 센서 x/y/z 축) 로."""
        import omni.usd
        from pxr import Gf, UsdGeom
        prim = omni.usd.get_context().get_stage().GetPrimAtPath(prim_path)
        q = _rot_to_quat_wxyz(np.asarray(rot, dtype=np.float64))
        for op in UsdGeom.Xformable(prim).GetOrderedXformOps():
            if op.GetOpType() == UsdGeom.XformOp.TypeOrient:
                qt = Gf.Quatd if op.GetPrecision() == UsdGeom.XformOp.PrecisionDouble else Gf.Quatf
                op.Set(qt(q[0], q[1], q[2], q[3]))
                return
        UsdGeom.Xformable(prim).AddOrientOp().Set(Gf.Quatf(*q))

    def read(self, sensor_pos, t: float = 0.0) -> LidarScan | None:
        """최근 한 회전 점군. 아직 데이터가 없으면 None. sensor_pos 는 FK(lidar.lidar_pose)."""
        data, _ = self.sensor.get_data("generic-model-output")
        if data is None or getattr(data, "shape", (1,))[0] == 0:
            return None
        g = self._parse(data)
        if g.numElements == 0:
            return None
        pts = np.column_stack((np.asarray(g.x), np.asarray(g.y), np.asarray(g.z)))
        inten = getattr(g, "scalar", None)
        inten = np.asarray(inten, dtype=np.float64) if inten is not None else None
        if inten is not None and len(inten) != len(pts):
            inten = None
        return LidarScan(points=pts, sensor_pos=sensor_pos, t=t, intensity=inten)
