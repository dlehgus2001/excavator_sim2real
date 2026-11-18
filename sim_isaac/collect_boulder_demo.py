"""
collect_boulder_demo.py — **키보드로 파일에서 brick 을 퍼서 드롭존에 붓는 데모를 수집한다.**

지금까지 데모는 v1 이 남긴 ep_0044(연속체 흙) 하나뿐이었다. 이 스크립트는 사람이
직접 조종해 **새 pick-and-place 데모를 여러 개 모으는** 도구다. 태스크는 v1
(lunarsurface_excavator, Isaac 4.5)의 것을 계승: **파일에서 퍼서 → cab 스윙 → 드롭존에
붓기.** 목표(성과) = 드롭존 배달 수. v1 이 obs 에 넣던 `drop_rel`(=드롭존−tip)을 그대로
채운다 → 우리 `interface.DEMO_OBS_LAYOUT` 와 1:1.

**돌더미는 v1(lunarsurface_excavator)의 것을 계승한다** — v1 'Brick' 직육면체 5종(박스,
치수 layout_scale×(2,1,0.6) 등, 3 kg)을 v1 의 HCP 산더미 레이아웃(`make_pile`)으로 쌓는다.
박스 콜라이더는 analytic 이라 convex-hull 메시보다 GPU 부담이 훨씬 작아 600개도 가볍다.
스폰은 **raw USD**(Cube+RigidBody+Collision+Mass) — v1 은 Isaac Lab 이었으나 v2 는 안 쓴다.

sim 껍데기만 여기 있고(씬·강체·키보드·물리), 판단·기하는 전부 `excavator_core`.
base 는 고정한다(재생·검증과 같은 지그). 저장 포맷은 **ep_0044 와 동일**이라
`view_demo.py`·`analyze_demo.py` 가 그대로 읽는다.

조작
  팔:   Q/E boom↓↑   W/S stick+-   A/D bucket-+   U/O cab+-   SPACE 팔정지
  R: 녹화 시작 → 다시 R: 정지 **+ 자동 저장**(demos/boulder_<시각>.npz) + 담긴 돌 수 보고
  B: 돌더미 원위치로 리셋(다음 에피소드)      X: 마지막 저장 파일 삭제(실수 취소)
  R·B·X 는 한 번만 톡 누른다(연타하면 시작·정지가 번갈아 걸린다). 같은 버튼과 녹화 상태
  (● 녹화 중 / ○ 대기)가 GUI 의 'Excavator Teleop' 패널에도 있다.
  키가 안 먹으면 뷰포트를 한 번 클릭해 Isaac 창에 포커스를 준다.

LiDAR (`--lidar`)
  Ouster OS1 128ch RTX LiDAR 를 기본으로 **기체 정면 고정 삼각대**(파일·드롭존 대칭축 위, 두
  구역보다 멀리 — interface.LIDAR_MOUNT_FRONT)에 세워 기체를 마주 보게 한다.
  `--lidar-mount cab` 이면 운전실 위(LIDAR_MOUNT_CAB, 앞숙임 LIDAR_PITCH_DEG)에 달아 같이 돈다.
  점군을 그린다(자홍=검출에 쓰는 지형 점, 회색=몸·팔로 뺀 점). 표시는 LIDAR_SHOW_MAX_POINTS·
  LIDAR_SHOW_RANGE_M 으로 솎는다(검출엔 전체 점). 스캔 밀도는 OS1 모드(`--lidar-res`·`--lidar-hz`).
  1 초마다 scan 을 core(`excavator_core.lidar`)로 self-filter 해 누적 지도(LidarMap)에 넣고
  파일을 검출, 정답(드롭존 밖 brick 중심)과의 오차를 콘솔·패널에 낸다. 지도는 셀마다 최신
  관측으로 덮어써 팔이 가렸던 곳은 팔이 비키면 다시 채워진다.
  L: 점군·지도·검출 스냅샷 → runs/lidar_<시각>.npz. B 리셋 시 지도도 초기화.
  `--headless --lidar` 는 cab 을 4 초간 돌리며 scan 을 모아 검출·저장하고 종료(검증용).

저장 포맷 (ep_0044 호환)
  acts (T,4)  명령 관절각 [boom,stick,bucket,cab] @10Hz
  obs  (T,22) v1 레이아웃(interface.DEMO_OBS_LAYOUT): joint_pos/vel·tip_world·pile_rel·
              is_loaded(돌이 버킷에 담김)·prev_action. drop_rel 은 0(하역 목표 없음).
  + boulder_init/final (N,3)·captured_final·captured_max·meta

인계 주제(건설관리학회): **작업물체 분포에 따른 작업전략 변화.** `--randomize` 로 벽돌
크기·질량을, `--pile-spread`·`--friction` 등으로 더미 형상·물성을 바꿔 서로 다른 '분포'를
만들고, 각 분포에서 데모를 모아 전략(궤적) 차이를 본다. 분포 파라미터는 데모 npz `dist`
필드에 기록된다 → 분포↔전략 분석이 가능.

실행
    C:\\isaacsim\\python.bat sim_isaac\\collect_boulder_demo.py
    C:\\isaacsim\\python.bat sim_isaac\\collect_boulder_demo.py --n 200            # 더 가볍게
    C:\\isaacsim\\python.bat sim_isaac\\collect_boulder_demo.py --pile-spread 5    # 더 봉긋한 더미
    C:\\isaacsim\\python.bat sim_isaac\\collect_boulder_demo.py --randomize        # 4배 크기·질량 랜덤
    C:\\isaacsim\\python.bat sim_isaac\\collect_boulder_demo.py --randomize --size-min 0.1 --size-max 0.4
    C:\\isaacsim\\python.bat sim_isaac\\collect_boulder_demo.py --randomize --friction 0.4 --seed 3
    C:\\isaacsim\\python.bat sim_isaac\\collect_boulder_demo.py --lidar            # Ouster 점군 + pile 검출
    C:\\isaacsim\\python.bat sim_isaac\\collect_boulder_demo.py --stance pad       # 0.6 m 지지대 위 (base 1.435 m)
    C:\\isaacsim\\python.bat sim_isaac\\collect_boulder_demo.py --stance pinned    # base 고정 (들림 없음)

서는 방식 (`--stance`, interface.BASE_STANCES)
  기본 ground: 고정하지 않고 지면에 바퀴로 세운다(base 0.835 m, 실기처럼). pad 는 0.6 m 지지대 위(base 1.435 m),
  pinned 는 base 를 월드에 고정(바퀴가 0.6 m 떠 보인다 — 옛 기본). `--free-base` 는 pad 의 옛 이름.
  버킷으로 땅을 세게 누르거나 멀리 뻗어 무거운 걸 들면 차체가 들리고 기운다. 매 step base 자세를 읽어
  FK·담김 판정·LiDAR self-filter 에 넣고, 패널·콘솔에 들린 바퀴와 기울기를 낸다. B 리셋은 차체 자세도
  처음으로 되돌린다. 데모 npz 에 base_pose (T,12) = [xyz, R 행 우선 9]·free_base·stance·base_z 가 더 기록된다.
"""

from __future__ import annotations

import argparse
import colorsys
import json
import math
import sys
from datetime import datetime

parser = argparse.ArgumentParser()
parser.add_argument("--n", type=int, default=380, help="boulder 개수 (무거우면 더 낮춰라)")
parser.add_argument("--pile-x", type=float, default=4.0, help="돌더미 중심 world x (m, v1=4.0)")
parser.add_argument("--pile-y", type=float, default=-3.0, help="돌더미 중심 world y (m, v1=-3.0)")
parser.add_argument("--layout-scale", type=float, default=0.189,
                    help="HCP 더미 레이아웃 스케일(간격, v1=0.189)")
parser.add_argument("--pile-spread", type=float, default=11.0,
                    help="기저 반경 배수(작을수록 봉긋. v1=12=넓게퍼짐, 기본 11. "
                         "380개는 11에서 꽉 참. 너무 작으면 원뿔이 못담아 스파이크가 된다)")
parser.add_argument("--pile-taper", type=float, default=0.06,
                    help="층당 반경 감소율(클수록 뾰족한 원뿔)")
parser.add_argument("--brick-mult", type=float, default=1.5,
                    help="[균일모드] 벽돌 크기 배수. 기본 1.5(v1×1.5)")
# ── 랜덤 환경 (인계 주제: 작업물체 분포에 따른 작업전략 변화) ──────────────
parser.add_argument("--randomize", action="store_true",
                    help="벽돌 최장변을 construction 입도분포에서 샘플, 질량=밀도×부피. 분포는 데모에 기록")
# 크기 분포: 건설/발파 파쇄물의 표준은 Rosin-Rammler(Weibull) — Kuz-Ram 파쇄 모델의 입도곡선.
parser.add_argument("--size-dist", choices=["normal", "rosin_rammler", "loguniform"],
                    default="normal",
                    help="[randomize] 최장변 분포. normal=정렬골재(좁은편차, 기본), "
                         "rosin_rammler=발파/muck 넓은입도, loguniform=비교용")
parser.add_argument("--rr-xc", type=float, default=0.50,
                    help="[rosin_rammler] 특성크기 x63.2(63.2%%가 이 이하). 기본 0.50 m")
parser.add_argument("--rr-n", type=float, default=1.4,
                    help="[rosin_rammler] 균등지수(클수록 고르게. 발파암 통상 0.8~1.5). 기본 1.4")
parser.add_argument("--size-min", type=float, default=0.42,
                    help="[randomize] 최장변 하한(m). 기본 0.42 — 편차 줄이려 하한 올림")
parser.add_argument("--size-max", type=float, default=0.60,
                    help="[randomize] 최장변 상한(m). 기본 0.60 — 편차 줄이려 상한 낮춤")
parser.add_argument("--pack", type=float, default=1.1,
                    help="더미 촘촘함(간격=평균크기×pack). 낮추면 뭉침(0.9). 튕기면 높여라(1.4)")
parser.add_argument("--brick-density", type=float, default=700.0,
                    help="[randomize] 벽돌 밀도(kg/m^3). 질량=밀도×부피. 낮추면 가벼워 밀기 쉽다")
parser.add_argument("--friction", type=float, default=0.7,
                    help="벽돌 정지마찰(에피소드 물성). 낮추면 미끄러워 담기 어렵다")
# ── drop zone (v1 계승: 파일에서 퍼서 → 스윙 → 드롭존에 붓기) ──────────────
parser.add_argument("--drop-x", type=float, default=4.0, help="드롭존 중심 world x (v1=4.0)")
parser.add_argument("--drop-y", type=float, default=3.0, help="드롭존 중심 world y (v1=3.0, 파일 반대편)")
parser.add_argument("--drop-radius", type=float, default=1.5, help="드롭존 반경(m, v1=1.5)")
parser.add_argument("--drop-wall-h", type=float, default=0.8,
                    help="드롭존 울타리 높이(m). 미끄러져오는 brick 을 막아 부은 것만 모은다")
parser.add_argument("--start-clear-margin", type=float, default=10.0,
                    help="시작 시 cab 을 파일 각폭 + 이 여유(도)만큼 드롭존 반대로 더 돌려 "
                         "버킷을 더미 옆 빈 땅에 둔다(브릭 안 들어간 채 시작)")
parser.add_argument("--cap-radius", type=float, default=1.4,
                    help="버킷 캐비티 중심 기준 '담김' 판정 반경(m). 휴리스틱 — 보고용")
parser.add_argument("--seed", type=int, default=42, help="더미 배치 난수 시드(v1=42)")
parser.add_argument("--rec-hz", type=float, default=10.0, help="녹화 프레임율(=CONTROL_HZ)")
parser.add_argument("--light", type=float, default=2000.0)
parser.add_argument("--headless", action="store_true", help="(디버그용) 화면 없이 — 수집엔 부적합")
parser.add_argument("--lidar", action="store_true",
                    help="Ouster OS1 128ch LiDAR 점군 표시 + pile 검출 (L: 스냅샷 저장)")
parser.add_argument("--lidar-mount", choices=["front", "cab"], default=None,
                    help="front=기체 정면 고정 삼각대(기본), cab=운전실 위(같이 돈다). "
                         "기본 interface.LIDAR_MOUNT")
parser.add_argument("--lidar-front", type=float, nargs=3, default=None, metavar=("X", "Y", "Z"),
                    help="[front] 위치 — cab 회전축 기준 (m). 기본 interface.LIDAR_MOUNT_FRONT")
parser.add_argument("--lidar-res", type=int, choices=[512, 1024, 2048], default=None,
                    help="수평 해상도(점/회전/채널). OS1 모드: 512·1024·2048×10Hz, 512·1024×20Hz. "
                         "기본 interface.LIDAR_H_RES")
parser.add_argument("--lidar-hz", type=int, choices=[10, 20], default=None,
                    help="회전 Hz. 기본 interface.LIDAR_HZ")
parser.add_argument("--lidar-show", type=int, default=None,
                    help="GUI 에 그릴 최대 점 수(표시만, 검출엔 무관). 0=전부. "
                         "기본 interface.LIDAR_SHOW_MAX_POINTS")
parser.add_argument("--lidar-every", type=float, default=1.0, help="pile 검출 주기(s)")
parser.add_argument("--lidar-pitch", type=float, default=None,
                    help="LiDAR 숙임 각(도). 기본 front=LIDAR_FRONT_PITCH_DEG, cab=LIDAR_PITCH_DEG")
from _bootstrap import add_stance_arg, stance_from_args             # noqa: E402  (Isaac 없이 불러도 된다)
from excavator_core import interface as I                            # noqa: E402  (_bootstrap 이 ROOT 를 sys.path 에)
add_stance_arg(parser, I.BASE_STANCE_GUI)
args = parser.parse_args()
args.stance = stance_from_args(args)
args.free_base, args.base_z = I.stance_base(args.stance)

from isaacsim import SimulationApp                                    # noqa: E402

from _bootstrap import korean_font_args                               # noqa: E402  (스크립트 폴더는 sys.path 에 있다)

simulation_app = SimulationApp({"headless": args.headless,
                                "extra_args": [] if args.headless else korean_font_args()})

import numpy as np                                                    # noqa: E402

from _bootstrap import (ROOT, USD_PATH, _try, add_dome_light,        # noqa: E402
                        align_base_z, banner, get_stage, load_api,
                        mount_base, set_arm_drive_gains)

from excavator_core import interface as I                            # noqa: E402
from excavator_core import kinematics as K                           # noqa: E402
from excavator_core import lidar as LD                               # noqa: E402

# 시작 팔 자세 — 팔은 뻗고 버킷만 적당히 말린 '작업 대기' 자세(FK 검증: tip r≈3.3·z≈1.75).
# 기본 heap(spread 10) near flank r≈2.70 이라 tip 이 앞비탈 안쪽 ~1.3m 위에 떠 있다 →
# 내리면 바로 파진다. cab 은 더미를 향하므로 스윙 불필요. 접힌 자세와 달리 펴기 쉽다.
START_ARM = np.array([-0.50, 0.25, 0.90])            # boom, stick, bucket (뻗은 작업대기 자세)
DEMO_DIR = ROOT / "demos"
RUNS_DIR = ROOT / "runs"                             # LiDAR 스냅샷 (git 제외)
N_TYPES = 5
# v1 collect_demos.py 의 'Brick' 박스 치수(직육면체, 전체변). layout_scale 배수.
# 박스 콜라이더는 analytic 이라 convex-hull 메시보다 GPU 부담이 훨씬 작다 → 600개 OK.
BRICK_FACTORS = ((2.0, 1.0, 0.60), (1.8, 0.9, 0.55), (2.2, 1.1, 0.65),
                 (1.6, 0.8, 0.50), (2.4, 1.2, 0.70))
BRICK_MASS = 3.0                                     # kg — v1 값(버킷이 쉽게 미는 질량)


# ─────────────────────────────────────────────────────────────────────
#  v1 계승: HCP 산더미 레이아웃 + 랜덤 회전 (collect_demos.py 에서 이식)
# ─────────────────────────────────────────────────────────────────────
def make_pile(n, cx, cy, scale, seed=42, base_r_factor=7.0, taper=0.06, z_step=1.1):
    """HCP(육각 최밀 쌓기): 층내 hex grid + 층간 XY 오프셋(A/B 교대)으로 더미.
    base_r=scale*base_r_factor(작을수록 봉긋), taper/층 감소 → 원뿔. z간격=scale*z_step
    (작을수록 층이 붙어 촘촘). scale(=간격/2.6)이 대표 벽돌크기에 맞춰지면 서로 뭉친다."""
    rng = np.random.default_rng(seed)
    s = scale * 2.6                        # 수평 hex 간격
    hx = s * math.sqrt(3) / 2              # 행 간격
    positions, layer = [], 0
    while len(positions) < n:
        z = scale + layer * scale * z_step
        max_r = scale * base_r_factor * max(0.10, 1.0 - layer * taper)
        lx = (layer % 2) * (s * 0.5)
        ly = (layer % 2) * (hx * 0.5)
        layer_pts = []
        for row in range(-40, 41):
            y_row = row * hx + ly
            if abs(y_row) > max_r + s:
                continue
            x_shift = (row % 2) * (s * 0.5)
            for col in range(-40, 41):
                x_col = col * s + x_shift + lx
                if math.hypot(x_col, y_row) <= max_r:
                    jx = rng.uniform(-scale * 0.03, scale * 0.03)
                    jy = rng.uniform(-scale * 0.03, scale * 0.03)
                    jz = rng.uniform(0.0, scale * 0.08)
                    layer_pts.append((cx + x_col + jx, cy + y_row + jy, z + jz))
        if not layer_pts:
            break
        rng.shuffle(layer_pts)
        positions.extend(layer_pts)
        layer += 1
    return np.array(positions[:n])


def random_quats(n, seed=1234):
    """균일 랜덤 쿼터니언 (n,4) wxyz."""
    rng = np.random.default_rng(seed)
    out = np.empty((n, 4))
    for i in range(n):
        u = rng.uniform(0, 1, 3)
        s1, s2 = math.sqrt(1 - u[0]), math.sqrt(u[0])
        out[i] = (s1 * math.sin(2 * math.pi * u[1]), s1 * math.cos(2 * math.pi * u[1]),
                  s2 * math.sin(2 * math.pi * u[2]), s2 * math.cos(2 * math.pi * u[2]))
    return out


def make_brick_material(stage, static_friction=0.7, path="/World/brickPhysMat"):
    """돌-돌/돌-버킷 마찰. 없으면 미끄러워 퍼 담기 어렵다. (에피소드 물성)"""
    from pxr import UsdPhysics, UsdShade
    mat = UsdShade.Material.Define(stage, path)
    api = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    api.CreateStaticFrictionAttr(float(static_friction))
    api.CreateDynamicFrictionAttr(float(max(0.05, static_friction - 0.1)))
    api.CreateRestitutionAttr(0.03)
    return mat


def add_drop_zone(stage, x, y, radius, wall_h=0.8, n_seg=48, path="/World/DropZone"):
    """드롭존 = 바닥 마커(반투명 초록, 물리없음) + **속 빈 실린더 울타리**(정적 콜라이더 벽).
    벽이 지면으로 미끄러져 오는 brick 을 막아, 버킷으로 위에서 부은 것만 안에 모인다."""
    from pxr import Gf, Sdf, UsdGeom, UsdPhysics
    # 바닥 마커
    cyl = UsdGeom.Cylinder.Define(stage, Sdf.Path(path + "/pad"))
    cyl.CreateRadiusAttr(float(radius))
    cyl.CreateHeightAttr(0.04)
    cyl.CreateAxisAttr("Z")
    cyl.CreateDisplayColorAttr([Gf.Vec3f(0.15, 0.75, 0.35)])
    cyl.CreateDisplayOpacityAttr([0.4])
    xfp = UsdGeom.Xformable(cyl.GetPrim())
    xfp.ClearXformOpOrder()
    xfp.AddTranslateOp().Set(Gf.Vec3d(float(x), float(y), 0.02))
    # 울타리: 박스 패널을 원주에 링으로 둘러 속 빈 실린더 벽(각 패널 정적 콜라이더)
    chord = 2 * math.pi * radius / n_seg
    for k in range(n_seg):
        ang = 2 * math.pi * k / n_seg
        cx, cy = x + radius * math.cos(ang), y + radius * math.sin(ang)
        panel = UsdGeom.Cube.Define(stage, Sdf.Path(path + f"/wall_{k:02d}"))
        panel.CreateSizeAttr(2.0)
        panel.CreateDisplayColorAttr([Gf.Vec3f(0.20, 0.45, 0.28)])
        xf = UsdGeom.Xformable(panel.GetPrim())
        xf.ClearXformOpOrder()
        xf.AddTranslateOp().Set(Gf.Vec3d(cx, cy, float(wall_h) / 2))
        yaw = ang + math.pi / 2                       # 패널 긴변을 접선 방향으로
        xf.AddOrientOp().Set(Gf.Quatf(math.cos(yaw / 2), Gf.Vec3f(0, 0, math.sin(yaw / 2))))
        xf.AddScaleOp().Set(Gf.Vec3f(chord * 0.6, 0.03, float(wall_h) / 2))  # 접선길이·두께·높이
        UsdPhysics.CollisionAPI.Apply(panel.GetPrim())   # RigidBody 없음 = 정적 벽


def add_lidar_stand(sensor_pos, radius=0.06, path="/World/LidarStand"):
    """고정 LiDAR 아래 삼각대 기둥(보이기만 — 콜라이더 없음). 센서 바로 아래라 수직 FOV
    (±22.5°+숙임)에 거의 안 걸리고, 걸려도 최소거리 0.5 m 안이라 잘린다."""
    from pxr import Gf, Sdf, UsdGeom
    h = float(sensor_pos[2]) - 0.12                     # 센서 몸체 아래까지
    cyl = UsdGeom.Cylinder.Define(get_stage(), Sdf.Path(path))
    cyl.CreateRadiusAttr(float(radius))
    cyl.CreateHeightAttr(h)
    cyl.CreateAxisAttr("Z")
    cyl.CreateDisplayColorAttr([Gf.Vec3f(0.25, 0.25, 0.28)])
    xf = UsdGeom.Xformable(cyl.GetPrim())
    xf.ClearXformOpOrder()
    xf.AddTranslateOp().Set(Gf.Vec3d(float(sensor_pos[0]), float(sensor_pos[1]), h / 2))


def make_panel(pending, lidar=False):
    """GUI 조작 패널: 키 안내 + 녹화 상태 + 버튼. 버튼은 키와 같은 명령을 pending 에 넣는다.
    콘솔을 안 봐도 녹화 중인지 알 수 있게 하려는 것. 실패하면 None (콘솔 HUD 만 쓴다).
    반환값 update(status, detail) 로 표시를 갱신한다."""
    try:
        import omni.ui as ui
    except Exception as ex:
        print(f"  조작 패널 생성 실패(무시): {type(ex).__name__}: {ex}")
        return None
    win = ui.Window("Excavator Teleop", width=340, height=540 if lidar else 450)
    try:                                                 # 뷰포트를 가리지 않게 Property 칸에 붙인다
        win.deferred_dock_in("Property", ui.DockPolicy.CURRENT_WINDOW_IS_ACTIVE)
    except Exception:
        pass
    labels = {}
    with win.frame:
        with ui.VStack(spacing=6):
            labels["status"] = ui.Label("○ 대기 (R = 녹화 시작)", height=28,
                                        style={"font_size": 20})
            labels["detail"] = ui.Label("", height=80, word_wrap=True)
            ui.Button("R  녹화 시작 / 정지+저장", height=34, clicked_fn=lambda: pending.append("R"))
            ui.Button("B  돌더미 리셋 (새 에피소드)", height=30, clicked_fn=lambda: pending.append("B"))
            ui.Button("X  마지막 저장 삭제", height=30, clicked_fn=lambda: pending.append("X"))
            if lidar:
                ui.Button("L  LiDAR 점군 스냅샷 저장", height=30,
                          clicked_fn=lambda: pending.append("L"))
                labels["lidar"] = ui.Label("LiDAR: 대기", height=40, word_wrap=True)
            ui.Label("키를 누르고 있는 동안 관절이 움직인다\n"
                     "(키가 안 먹으면 뷰포트를 한 번 클릭)\n\n"
                     "Q / E   boom 내림 / 올림\n"
                     "W / S   stick + / -\n"
                     "D / A   bucket 말기 / 펴기\n"
                     "U / O   cab 좌 / 우 선회\n"
                     "SPACE   누르는 동안 팔 정지", word_wrap=True)

    def update(status, detail, lidar_text=None):
        labels["status"].text = status
        labels["detail"].text = detail
        if lidar_text is not None and "lidar" in labels:
            labels["lidar"].text = lidar_text
    return update


def set_start_view(pile_xy, drop_xy, axis_xy, back=7.5, up=9.5):
    """GUI 뷰 카메라를 기체 뒤에서 작업방향(파일·드롭 중앙)을 보게 놓는다.
    두 존이 y=0 기준 대칭이라 뒤에서 +x 를 보면 파일·드롭이 한 화면에 들어온다."""
    target = np.array([(pile_xy[0] + drop_xy[0]) / 2, (pile_xy[1] + drop_xy[1]) / 2, 0.4])
    facing = target[:2] - np.asarray(axis_xy)
    facing = facing / (np.linalg.norm(facing) + 1e-9)      # 기체가 향하는 작업방향
    eye_xy = np.asarray(axis_xy) - facing * back           # 그 반대(뒤)로 물러나 위에서
    eye = np.array([eye_xy[0], eye_xy[1], up])
    try:
        sc, _ = _try([("isaacsim.core.utils.viewports", "set_camera_view"),
                      ("omni.isaac.core.utils.viewports", "set_camera_view")])
        sc(eye=eye, target=target)
        print(f"  뷰 카메라: eye={np.round(eye,1)} → target={np.round(target,1)} (파일+드롭 동시)")
    except Exception as ex:
        print(f"  뷰 카메라 설정 실패(무시): {type(ex).__name__}: {ex}")


def sample_sizes(n, rnd):
    """벽돌 최장변 L (n,) 을 크기 분포에서 샘플, [size_min,size_max] 클램프."""
    rng = np.random.default_rng(rnd["seed"])
    smin, smax = rnd["size_min"], rnd["size_max"]
    if rnd["dist"] == "normal":
        # 정렬/스크리닝된 골재: 중앙에 몰린 좁은 편차. mean=중앙, σ=폭/4(±2σ가 범위).
        mean, sig = 0.5 * (smin + smax), (smax - smin) / 4.0
        L = rng.normal(mean, sig, n)
    elif rnd["dist"] == "rosin_rammler":
        # 통과율 P=1-exp(-(x/xc)^n) 의 역함수. Kuz-Ram 파쇄 입도곡선(발파암·rock fill·넓은입도).
        U = rng.uniform(1e-6, 1 - 1e-6, n)
        L = rnd["rr_xc"] * (-np.log(1 - U)) ** (1.0 / rnd["rr_n"])
    else:                                            # loguniform (비교용)
        L = np.exp(rng.uniform(math.log(smin), math.log(smax), n))
    return np.clip(L, smin, smax)


def size_color(t):
    """크기 정보를 색으로: 작을수록 채도 높은 갈색, 클수록 저채도 회색 (t=0작음~1큼)."""
    t = float(np.clip(t, 0.0, 1.0))
    hue = 0.06                                       # 따뜻한 갈색 계열(고정)
    sat = 0.78 * (1 - t) + 0.05 * t                  # 작을수록 채도↑(갈색)→클수록 회색
    val = 0.40 * (1 - t) + 0.56 * t                  # 클수록 약간 밝은 회색
    return colorsys.hsv_to_rgb(hue, sat, val)


def spawn_bricks(stage, positions, quats, scale, size_mult, phys_mat, rnd=None, sizes=None):
    """직육면체(Cube+scale) 벽돌 N개를 더미 위치마다 심는다. 박스 콜라이더=저비용.
    rnd=None: 결정적(5종 고정치수·질량 3kg). rnd 지정 시 크기(입도분포)·질량(부피×밀도).
    sizes: 미리 뽑은 최장변(간격 계산과 일치시키려 main 이 넘긴다). 없으면 내부 샘플.
    색은 두 모드 모두 **최장변에 따라** 부여(작을수록 갈색·고채도) → 크기가 한눈에."""
    from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade
    n = len(positions)
    trng = np.random.default_rng(99)
    types = trng.integers(0, N_TYPES, n)
    L_all = sizes if sizes is not None else (sample_sizes(n, rnd) if rnd is not None else None)
    # 전 벽돌의 치수·질량·최장변을 먼저 계산(색 정규화에 min/max 필요).
    dims_all, mass_all, longest = [], [], []
    for i in range(n):
        if rnd is not None:
            aspect = np.array(BRICK_FACTORS[int(types[i])])
            aspect = aspect / aspect.max()           # 최장변=1 로 정규화(형상만)
            dims = L_all[i] * aspect                  # 최장변=L
            mass = float(np.clip(rnd["density"] * dims[0] * dims[1] * dims[2], 0.3, 200.0))
        else:
            dims = scale * size_mult * np.array(BRICK_FACTORS[int(types[i])])
            mass = BRICK_MASS
        dims_all.append(dims); mass_all.append(mass); longest.append(float(dims.max()))
    longest = np.array(longest)
    lo, hi = float(longest.min()), float(longest.max())
    span = max(hi - lo, 1e-6)
    paths = []
    for i, (pos, quat) in enumerate(zip(positions, quats)):
        p = f"/World/Boulders/b{i:03d}"
        dims = dims_all[i]; mass = mass_all[i]
        half = 0.5 * dims
        cr, cg, cb = size_color((longest[i] - lo) / span)
        cube = UsdGeom.Cube.Define(stage, Sdf.Path(p))
        cube.CreateSizeAttr(2.0)                      # -1..1 → scale=half-extent
        cube.CreateDisplayColorAttr([Gf.Vec3f(cr, cg, cb)])
        x = UsdGeom.Xformable(cube)
        x.ClearXformOpOrder()
        x.AddTranslateOp().Set(Gf.Vec3d(float(pos[0]), float(pos[1]), float(pos[2])))
        w, xi, yi, zi = (float(v) for v in quat)
        x.AddOrientOp().Set(Gf.Quatf(w, Gf.Vec3f(xi, yi, zi)))
        x.AddScaleOp().Set(Gf.Vec3f(float(half[0]), float(half[1]), float(half[2])))
        prim = cube.GetPrim()
        UsdPhysics.CollisionAPI.Apply(prim)
        UsdPhysics.RigidBodyAPI.Apply(prim)
        UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(mass)
        # 초기 겹침을 PhysX 가 밀어내며 튕기는 것(=날아다님)을 억제 + 감쇠로 빨리 안정.
        try:
            from pxr import PhysxSchema
            px = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
            px.CreateMaxDepenetrationVelocityAttr(1.0)    # 겹침 해소를 부드럽게(큰 벽돌 튕김 억제)
            px.CreateLinearDampingAttr(0.05)
            px.CreateAngularDampingAttr(1.5)              # v1 boulder 값
            px.CreateSleepThresholdAttr(0.01)
            px.CreateStabilizationThresholdAttr(0.01)
            px.CreateSolverPositionIterationCountAttr(12)  # 겹침 많은 촘촘배치 → 반복↑
            px.CreateSolverVelocityIterationCountAttr(2)
        except Exception:
            pass
        try:
            UsdShade.MaterialBindingAPI(prim).Bind(
                phys_mat, bindingStrength=UsdShade.Tokens.weakerThanDescendants,
                materialPurpose="physics")
        except Exception:
            pass
        paths.append(p)
    return paths


# ─────────────────────────────────────────────────────────────────────
#  boulder 위치 읽기/리셋 — 배치 뷰 우선, 실패 시 개별 (방어적)
# ─────────────────────────────────────────────────────────────────────
class BoulderIO:
    """600개를 매 프레임 읽으므로 배치 RigidPrim 뷰를 먼저 쓴다.
    버전차로 배치가 안 되면 개별 SingleRigidPrim 으로 폴백. 전부 실패해도
    크래시하지 않고 위치 None(담김 0)으로 저하 — 궤적 녹화는 계속된다."""

    def __init__(self, paths):
        self.n = len(paths)
        self.view = None
        self.singles = None
        RP, _ = _try([("isaacsim.core.prims", "RigidPrim"),
                      ("omni.isaac.core.prims", "RigidPrim")])
        # 배치 뷰 시도 (정규식 경로)
        try:
            v = RP("/World/Boulders/b.*")
            v.initialize()
            cnt = getattr(v, "count", None)
            if cnt is None:
                cnt = len(getattr(v, "prim_paths", []) or [])
            if cnt and cnt >= self.n and hasattr(v, "get_world_poses"):
                self.view = v
                print(f"  boulder 읽기: 배치 뷰 (count={cnt})")
        except Exception as ex:
            print(f"  배치 뷰 실패({type(ex).__name__}) — 개별 폴백")
        # 개별 폴백
        if self.view is None:
            SRP, _ = _try([("isaacsim.core.prims", "SingleRigidPrim"),
                           ("isaacsim.core.prims", "RigidPrim"),
                           ("omni.isaac.core.prims", "RigidPrim")])
            self.singles = []
            for p in paths:
                try:
                    rp = SRP(p); rp.initialize(); self.singles.append(rp)
                except Exception:
                    self.singles.append(None)
            print(f"  boulder 읽기: 개별 {sum(s is not None for s in self.singles)}/{self.n}")

    def positions(self):
        out = np.full((self.n, 3), np.nan)
        if self.view is not None:
            try:
                pos, _ = self.view.get_world_poses()
                return np.asarray(pos).reshape(-1, 3)[:self.n]
            except Exception:
                return out
        for i, rp in enumerate(self.singles or []):
            if rp is None:
                continue
            try:
                pos, _ = rp.get_world_pose()
                out[i] = np.asarray(pos).ravel()[:3]
            except Exception:
                pass
        return out

    def reset(self, positions, quats):
        """돌을 원위치로 되돌리고 속도 0."""
        if self.view is not None:
            try:
                self.view.set_world_poses(positions=np.asarray(positions, np.float32),
                                          orientations=np.asarray(quats, np.float32))
                z = np.zeros((self.n, 3), np.float32)
                if hasattr(self.view, "set_velocities"):
                    self.view.set_velocities(np.zeros((self.n, 6), np.float32))
                else:
                    self.view.set_linear_velocities(z)
                    self.view.set_angular_velocities(z)
                return True
            except Exception:
                return False
        ok = False
        for i, rp in enumerate(self.singles or []):
            if rp is None:
                continue
            try:
                rp.set_world_pose(position=np.asarray(positions[i], np.float32),
                                  orientation=np.asarray(quats[i], np.float32))
                rp.set_linear_velocity(np.zeros(3, np.float32))
                rp.set_angular_velocity(np.zeros(3, np.float32))
                ok = True
            except Exception:
                pass
        return ok


# ─────────────────────────────────────────────────────────────────────
def main() -> int:
    banner(f"collect_boulder_demo — v1 brick 더미 {args.n}개 퍼올리기 데모 수집")
    if args.headless:
        print("  ⚠️ headless 는 조작 불가 — 수집은 GUI 로 실행할 것.")
    DEMO_DIR.mkdir(parents=True, exist_ok=True)

    api = load_api()
    world = api["World"](stage_units_in_meters=1.0,
                         physics_dt=1.0 / I.PHYSICS_HZ, rendering_dt=1.0 / I.PHYSICS_HZ)
    world.scene.add_default_ground_plane()
    try:                                                 # 중력 명시(느린 낙하=슬로모션 방지 확인용)
        world.get_physics_context().set_gravity(-abs(I.G_ACCEL))
    except Exception:
        pass
    stage = get_stage()
    add_dome_light(stage, intensity=args.light)

    pp = "/World/excavator"
    api["add_reference_to_stage"](usd_path=str(USD_PATH), prim_path=pp)
    align_base_z(stage, pp, f"{pp}/base_link", args.base_z)
    support_z = mount_base(stage, pp, args.free_base, args.base_z)
    set_arm_drive_gains(stage, I.DRIVE_STIFFNESS, I.DRIVE_DAMPING,
                        I.arm_max_torque(), I.arm_max_velocity())

    base = np.array([0.0, 0.0, args.base_z])
    geom = geom0 = K.geom_from_scene(base)              # free base 면 geom 은 매 step 실측 자세로 바뀐다
    axis_xy = geom.cab_origin[:2]                       # cab 회전축 xy
    pile_xy = np.array([args.pile_x, args.pile_y])
    dvec = pile_xy - axis_xy
    pile_az = math.atan2(dvec[1], dvec[0])              # cab 를 더미 쪽으로
    pile_r = float(np.linalg.norm(dvec))

    # 산더미(직육면체 brick). 먼저 크기를 뽑고 → **대표(평균)크기에 hex 간격을 맞춰** 촘촘히.
    # (간격을 최대크기에 맞추면 큰 gap 이 생겨 흩어져 보인다. 큰 벽돌은 살짝 겹치고 물리가 처리.)
    rnd = None
    sizes = None
    if args.randomize:
        rnd = dict(dist=args.size_dist, rr_xc=args.rr_xc, rr_n=args.rr_n,
                   size_min=args.size_min, size_max=args.size_max,
                   density=args.brick_density, seed=args.seed)
        sizes = sample_sizes(args.n, rnd)
        rep = float(np.mean(sizes))                          # 대표 벽돌 크기(평균 최장변)
    else:
        rep = float(args.layout_scale * 2.4 * args.brick_mult)   # 균일모드 최장변
    pile_scale = max(0.05, rep * args.pack / 2.6)            # 간격=rep*pack, scale=간격/2.6
    init_pos = make_pile(args.n, args.pile_x, args.pile_y, pile_scale, args.seed,
                         base_r_factor=args.pile_spread, taper=args.pile_taper, z_step=1.5)
    quats = random_quats(len(init_pos))
    brick_mat = make_brick_material(stage, static_friction=args.friction)
    spawn_bricks(stage, init_pos, quats, args.layout_scale, args.brick_mult, brick_mat, rnd,
                 sizes[:len(init_pos)] if sizes is not None else None)
    # 데모에 기록할 작업물체 분포(인계 주제: 분포→전략). 결정적이면 고정치.
    dist = {"n": len(init_pos), "layout_scale": args.layout_scale, "pile_scale": pile_scale,
            "pile_spread": args.pile_spread, "pile_taper": args.pile_taper, "pack": args.pack,
            "brick_mult": args.brick_mult, "friction": args.friction,
            "randomize": bool(args.randomize),
            "size_dist": args.size_dist if args.randomize else "fixed_5type",
            "rr_xc": args.rr_xc, "rr_n": args.rr_n,
            "size_min": args.size_min if args.randomize else float(args.layout_scale * 2.4),
            "size_max": args.size_max if args.randomize else float(args.layout_scale * 2.4),
            "size_ratio": (args.size_max / args.size_min) if args.randomize else 1.0,
            "density": args.brick_density if args.randomize else None,
            "mass_fixed": None if args.randomize else BRICK_MASS, "seed": args.seed}
    print(f"  brick 더미 중심 world=({args.pile_x},{args.pile_y})  cab기준 r={pile_r:.2f}m "
          f"az={math.degrees(pile_az):+.0f}°  {len(init_pos)}개 직육면체  "
          f"{'RANDOM(크기 %.2f~%.2fm=%.1f배)' % (args.size_min, args.size_max, args.size_max/args.size_min) if args.randomize else '균일'}  "
          f"(spread={args.pile_spread})")

    # 드롭존(v1 계승) — 파일에서 퍼서 스윙해 여기 붓는 게 목표. 울타리로 미끄럼 유입 차단.
    add_drop_zone(stage, args.drop_x, args.drop_y, args.drop_radius, wall_h=args.drop_wall_h)
    drop_center = np.array([args.drop_x, args.drop_y, 0.0])
    drop_az = math.atan2(args.drop_y - axis_xy[1], args.drop_x - axis_xy[0])
    print(f"  드롭존 world=({args.drop_x},{args.drop_y}) r={args.drop_radius}  "
          f"cab기준 az={math.degrees(drop_az):+.0f}°  (파일→드롭 스윙 {math.degrees(abs(drop_az-pile_az)):.0f}°)")

    # GUI 뷰: 기체 뒤에서 작업방향을 봐 파일·드롭이 한 화면에.
    if not args.headless:
        set_start_view(pile_xy, drop_center[:2], axis_xy)

    ouster = None
    mount = args.lidar_mount or I.LIDAR_MOUNT
    front = tuple(args.lidar_front) if args.lidar_front else I.LIDAR_MOUNT_FRONT
    pitch = args.lidar_pitch if args.lidar_pitch is not None else (
        I.LIDAR_FRONT_PITCH_DEG if mount == "front" else I.LIDAR_PITCH_DEG)
    variant = I.lidar_isaac_variant(args.lidar_res or I.LIDAR_H_RES, args.lidar_hz or I.LIDAR_HZ)
    show_max = I.LIDAR_SHOW_MAX_POINTS if args.lidar_show is None else args.lidar_show

    def sensor_pose(q_cab):
        """센서 world 위치·자세 (FK). front 는 고정, cab 은 cab 과 같이 돈다."""
        if mount == "front":                            # 삼각대는 땅에 서 있다 → 시작 기하
            return LD.lidar_pose_fixed(geom0, mount=front, pitch_deg=pitch)
        return LD.lidar_pose(q_cab, geom, pitch_deg=pitch)

    if args.lidar:                                       # 프림 생성은 reset 전
        from sim_sensors import OusterSim
        if mount == "front":
            sp0, R0 = sensor_pose(0.0)
            ouster = OusterSim("/World/os1_front", translation=sp0, rot=R0, variant=variant,
                               draw=not args.headless)
            add_lidar_stand(sp0)
            where = f"기체 정면 world({sp0[0]:.1f},{sp0[1]:.1f},{sp0[2]:.1f}) 기체를 마주 봄"
        else:
            ouster = OusterSim(f"{pp}/cab/os1", translation=I.LIDAR_MOUNT_CAB,
                               rot=LD._ry(math.radians(pitch)), variant=variant,
                               draw=not args.headless)
            where = f"cab{I.LIDAR_MOUNT_CAB}"
        print(f"  LiDAR: Ouster OS1 {variant} @ {where}, 숙임 {pitch:.0f}°  "
              f"(점군: 자홍=검출에 쓰는 점, 회색=몸·팔로 뺀 점, 표시 최대 {show_max or '전부'}점)")

    robot = world.scene.add(api["Articulation"](prim_path=pp, name="excavator"))
    world.reset()
    bio = BoulderIO([f"/World/Boulders/b{i:03d}" for i in range(len(init_pos))])

    names = list(robot.dof_names)
    arm = [next(i for i, n in enumerate(names) if n.startswith(w)) for w in I.JOINT_NAMES]
    AA = api["ArticulationAction"]
    q_full = np.asarray(robot.get_joint_positions()).ravel().copy()
    # 시작 cab: 파일 정면이면 버킷이 더미에 걸쳐 브릭이 들어간 채 시작한다. 파일 각폭 +
    # 여유만큼 드롭존 반대로 더 돌려 버킷을 더미 옆 빈 땅에 둔다. 조작 시 파일로 스윙해 편다.
    base_r = pile_scale * args.pile_spread
    half_w = math.atan2(base_r, pile_r)                  # 파일이 cab 에서 차지하는 각 반폭
    away = -1.0 if pile_az < drop_az else 1.0            # 드롭존 반대 방향
    start_cab = float(np.clip(pile_az + away * (half_w + math.radians(args.start_clear_margin)),
                              I.JLIM_LO[3], I.JLIM_HI[3]))
    print(f"  시작 cab az={math.degrees(start_cab):+.0f}° (파일 {math.degrees(pile_az):+.0f}° "
          f"각폭±{math.degrees(half_w):.0f}° → 브릭 밖). 조작: 파일로 스윙→퍼기→드롭존 스윙→붓기")
    arm_tgt = np.array([*START_ARM, start_cab])
    if abs(args.base_z - I.BASE_Z_V1) > 1e-6:
        # 시작 자세는 base 1.435 m 기준이다. 지면에 서면(0.835 m) 버킷도 0.6 m 내려가 brick 더미 가장자리에 걸린 채
        # 시작했다(GUI 11-03) → tip world 위치·버킷 피치를 1.435 m 때와 같게 IK 로 다시 푼다.
        tip0 = K.forward(arm_tgt, K.geom_from_scene([0.0, 0.0, I.BASE_Z_V1]))[0]
        q_ik, ik_err = K.inverse(tip0, q0=arm_tgt, target_pitch=float(K.bucket_pitch(arm_tgt)[0]),
                                 geom=geom0, iters=400)
        if ik_err < 1e-3 and np.all(q_ik >= I.JLIM_LO) and np.all(q_ik <= I.JLIM_HI):
            arm_tgt = q_ik
        print(f"  시작 자세(base {args.base_z:.3f} m): {np.round(arm_tgt, 3).tolist()}  tip z {tip0[2]:.2f} m")
    q_full[arm] = arm_tgt
    robot.set_joint_positions(q_full)
    breader = None
    if args.free_base:
        from sim_sensors import BaseReader
        breader = BaseReader(robot, support_z=support_z, ref_z=args.base_z)
    from excavator_core.base_state import LiftTracker
    base_info = {"state": None, "lifts": LiftTracker(), "t": 0.0}

    def update_base():
        """free base: 실측 base 자세로 geom 을 바꾸고 들림 상태를 기록한다. 들림이 시작·끝날 때(최대값과 함께) 알린다."""
        nonlocal geom
        if breader is None:
            return
        p, R, st = breader.state()
        geom = geom0.with_base_pose(p, R)
        base_info["state"] = st
        base_info["t"] += 1.0 / I.PHYSICS_HZ
        msg = base_info["lifts"].update(st, base_info["t"])
        if msg:
            print("\n  " + msg)

    def bucket_cavity(q):
        """버킷 캐비티 중심 ≈ 버킷피벗과 tip 의 중점 (담김 판정 기준점)."""
        chain = K.arm_joint_positions(q, geom)          # (5,3): …[3]=버킷피벗 [4]=tip
        return 0.5 * (chain[3] + chain[4])

    def count_captured(q, pos):
        """캐비티 반경 안 + 지면 위로 들린 돌 수 (휴리스틱 — 보고용)."""
        if pos is None:
            return 0
        cav = bucket_cavity(q)
        d = np.linalg.norm(pos - cav[None, :], axis=1)
        lifted = pos[:, 2] > 0.25
        return int(np.sum((d < args.cap_radius) & lifted & np.isfinite(d)))

    def in_zone(pos):
        """드롭존 울타리 안(반경·벽 높이+여유 아래)에 있는 돌 마스크. 버킷에 실려 통과 중인 건 제외."""
        dxy = np.linalg.norm(pos[:, :2] - drop_center[None, :2], axis=1)
        inside = pos[:, 2] < (args.drop_wall_h + 0.4)
        return (dxy < args.drop_radius) & inside & np.isfinite(dxy)

    def count_delivered(pos, base=None):
        """배달량 = 울타리 안 돌 수. 울타리가 미끄럼 유입을 막으므로 반경 안 = 부어 넣은 것.
        base(녹화 시작 시 위치)를 주면 **그때 이미 안에 있던 돌은 뺀다** — 안정화 중 튀어
        들어간 돌이나 이전 에피소드의 잔여가 배달로 잡히던 버그(2026-10-20) 방지."""
        if pos is None:
            return 0
        m = in_zone(pos)
        if base is not None:
            m &= ~in_zone(np.asarray(base))
        return int(np.sum(m))

    # 돌더미를 물리로 안정시킨다(자리잡기). 범위가 좁아 겹침이 작아 200스텝이면 충분.
    banner("돌더미 안정화 중…")
    for _ in range(200):
        robot.apply_action(AA(joint_positions=q_full))
        world.step(render=not args.headless)
    update_base()
    n_pre = count_delivered(bio.positions())
    if n_pre:
        print(f"  ⚠ 안정화 직후 드롭존 안에 이미 돌 {n_pre}개 — 배달 수에서는 빠진다")

    # ── 키보드 ──────────────────────────────────────────────────────
    import carb.input
    import omni.appwindow
    appwin = omni.appwindow.get_default_app_window()
    kbd = appwin.get_keyboard()
    inp = carb.input.acquire_input_interface()

    def down(name):
        return inp.get_keyboard_value(kbd, getattr(carb.input.KeyboardInput, name)) > 0.5

    # R/B/X 는 '한 번 누름' 이벤트로 받는다. 매 스텝 폴링하면 brick 이 많아 sim 이 느릴 때
    # 짧게 톡 친 키를 놓친다. 이벤트 구독이 안 되면 폴링 엣지 검출로 물러난다.
    pending = []                                        # 처리 대기 명령: "R" | "B" | "X"

    def _on_key(e, *_):
        if e.type == carb.input.KeyboardEventType.KEY_PRESS:
            for n in ("R", "B", "X", "L"):
                if e.input == getattr(carb.input.KeyboardInput, n):
                    pending.append(n)
        return True

    kbd_sub = None
    try:
        kbd_sub = inp.subscribe_to_keyboard_events(kbd, _on_key)
    except Exception as ex:
        print(f"  키 이벤트 구독 실패 → 폴링으로 대체: {type(ex).__name__}: {ex}")

    panel = make_panel(pending, lidar=ouster is not None) if not args.headless else None

    # ── LiDAR pile 검출 (core 파이프라인) ───────────────────────────
    # scan 마다 self-filter 후 world 높이격자(LidarMap)에 누적 → 누적 지도에서 파일 검출.
    # 앞으로 숙인 센서는 cab 이 향한 부채꼴만 가까이 보므로 cab 을 돌려 훑을수록 지도가 찬다.
    lmap = LD.LidarMap.for_machine(geom) if ouster is not None else None
    lid = {"scan": None, "pts": None, "q": None, "pile": None, "stats": None, "text": None}

    def rows_not_in(a, b):
        """a 의 행 중 b 에 없는 것 (filter 는 점을 고르기만 하므로 값이 정확히 같다)."""
        if len(b) == 0:
            return a
        v = lambda x: np.ascontiguousarray(x, dtype=np.float64).view([("", np.float64)] * 3).ravel()
        return a[~np.isin(v(a), v(b))]

    def pile_truth(pos):
        """정답 = 드롭존 밖 brick 들의 중심 xy (퍼낸 뒤에도 남은 더미 기준)."""
        if pos is None:
            return None
        ok = np.isfinite(pos).all(1) & ~in_zone(pos)
        return pos[ok, :2].mean(0) if ok.any() else None

    def lidar_update(q_now, pos, t=0.0, verbose=True):
        sp, _ = sensor_pose(q_now[3])
        scan = ouster.read(sp, t=t)
        if scan is None:
            lid["text"] = "LiDAR: 아직 데이터 없음"
            return None
        pts, st = lmap.add(scan, q_now, geom)
        if not args.headless:                            # 자홍=검출에 쓰는 점, 회색=몸·팔로 뺀 점
            ouster.show(pts, rows_not_in(LD.clip_range(scan.points, scan.sensor_pos), pts),
                        sensor_pos=scan.sensor_pos, max_points=show_max)
        pile = lmap.detect(geom)
        lid.update(scan=scan, pts=pts, q=q_now.copy(), pile=pile, stats=st)
        truth = pile_truth(pos)
        cov = f"지도 {st['cells_total']}칸·{lmap.n_scans}scan"
        if pile is None:
            lid["text"] = f"LiDAR {st['raw']}점 ({cov}) → 파일 못 찾음"
        else:
            err = (f"  오차 {np.linalg.norm(pile.centroid_xy - truth):.2f} m"
                   if truth is not None else "")
            lid["text"] = (f"LiDAR {st['raw']}점 (몸·팔 제거 후 {st['no_arm']}, {cov})\n"
                           f"파일 ({pile.centroid_xy[0]:.2f},{pile.centroid_xy[1]:.2f}) "
                           f"h {pile.height:.2f} m  r {pile.r:.2f} θ {np.degrees(pile.theta):+.0f}°{err}")
        if verbose:
            tail = (f"  [정답 brick 중심 ({truth[0]:.2f},{truth[1]:.2f})]"
                    if truth is not None else "")
            print("  " + lid["text"].replace("\n", " | ") + tail)
        return pile

    def save_lidar_snapshot():
        if lid["scan"] is None:
            print("\n  LiDAR 데이터가 아직 없다 — 잠시 후 다시 L")
            return None
        RUNS_DIR.mkdir(parents=True, exist_ok=True)
        scan, p = lid["scan"], lid["pile"]
        truth = pile_truth(bio.positions())
        path = RUNS_DIR / f"lidar_{datetime.now().strftime('%Y%m%d_%H%M%S')}.npz"
        np.savez_compressed(
            path, points_raw=scan.points.astype(np.float32),
            points_filtered=lid["pts"].astype(np.float32), sensor_pos=scan.sensor_pos,
            q=lid["q"], joint_order=np.array(I.JOINT_NAMES), base_xyz=geom.base_xyz,
            map_grid=lmap.grid.astype(np.float32), grid_origin_xy=lmap.spec.origin_xy,
            grid_res_m=lmap.spec.res_m, map_scans=lmap.n_scans,
            pile_centroid_xy=p.centroid_xy if p else np.full(2, np.nan),
            pile_peak_xyz=p.peak_xyz if p else np.full(3, np.nan),
            pile_truth_xy=truth if truth is not None else np.full(2, np.nan),
            stats=np.array(json.dumps(lid["stats"])), variant=np.array(variant),
            mount=np.array(mount), mount_xyz=np.array(front if mount == "front" else I.LIDAR_MOUNT_CAB),
            pitch_deg=pitch)
        print(f"\n  ◆ LiDAR 스냅샷 {path.name}  (이번 scan {len(scan)}점 · 지도 {lmap.n_scans}scan)")
        return path

    if ouster is not None and args.headless:
        # headless 검증 = survey: cab 을 파일 방위 너머까지 돌리며 scan 을 지도에 누적.
        q_now = np.asarray(robot.get_joint_positions()).ravel()[arm]
        sweep_to = pile_az + math.radians(60)                # 파일 방위 +60° 까지
        n_steps = int(4.0 * I.PHYSICS_HZ)                     # 4 초 동안
        cab0 = float(arm_tgt[3])
        for k in range(n_steps + 120):
            arm_tgt[3] = cab0 + (sweep_to - cab0) * min(1.0, k / n_steps)
            q_full[arm] = arm_tgt
            robot.apply_action(AA(joint_positions=q_full))
            world.step(render=True)
            update_base()
            if k % 6 == 0:                                    # 10 Hz = 회전 1번
                q_now = np.asarray(robot.get_joint_positions()).ravel()[arm]
                lidar_update(q_now, bio.positions(), t=k / I.PHYSICS_HZ,
                             verbose=(k % 60 == 0))
        lidar_update(q_now, bio.positions())
        save_lidar_snapshot()
        return 0

    banner("데모 수집 — 파일에서 퍼서 → 스윙(cab) → 초록 드롭존에 붓기")
    print("  팔:   Q/E boom↓↑   W/S stick+-   A/D bucket-+   U/O cab+-   SPACE 팔정지")
    print("  R: 녹화 시작 → R: 정지+저장    B: 돌더미 리셋    X: 마지막 저장 삭제")
    if ouster is not None:
        print(f"  L: LiDAR 점군 스냅샷 → runs/lidar_<시각>.npz   (검출은 {args.lidar_every:.1f}s 마다)")
    print(f"  목표: 초록 드롭존(초록 원반)에 벽돌을 최대한 많이 배달. 배달 수가 성과 지표.")
    print(f"  녹화 {args.rec_hz:.0f}Hz, 저장 → {DEMO_DIR}\\boulder_<시각>.npz  (ep_0044 포맷)\n")

    rate = np.array([0.008, 0.012, 0.020, 0.010])       # 관절별 증분 속도(rad/step)
    rec_every = max(1, int(round(I.PHYSICS_HZ / max(1e-6, args.rec_hz))))
    hud_every = int(I.PHYSICS_HZ // 2)
    step = 0
    prev = {n: False for n in ("R", "B", "X", "L")}
    last_saved = {"path": None}
    prev_q = arm_tgt.copy()
    rec = {"on": False, "acts": [], "obs": [], "base": [], "cap_max": 0, "init": None, "last": 0}

    def start_rec():
        rec.update(on=True, acts=[], obs=[], base=[], cap_max=0, init=bio.positions(), last=step)
        print("\n  ● 녹화 시작")

    def stop_and_save(q_now):
        rec["on"] = False
        acts = np.asarray(rec["acts"], dtype=np.float64)
        obs = np.asarray(rec["obs"], dtype=np.float64)
        if len(acts) < 3:
            print("  녹화가 너무 짧다 — 저장 안 함.")
            return
        final_pos = bio.positions()
        cap_final = count_captured(q_now, final_pos)
        delivered = count_delivered(final_pos, base=rec["init"])
        moved = 0
        if rec["init"] is not None:
            init = np.asarray(rec["init"])
            v = np.isfinite(init).all(1) & np.isfinite(final_pos).all(1)
            moved = int(np.sum(np.linalg.norm(final_pos[v] - init[v], axis=1) > 0.2))
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = DEMO_DIR / f"boulder_{ts}.npz"
        np.savez(
            path, acts=acts, obs=obs,
            boulder_init=rec["init"], boulder_final=final_pos,
            captured_final=cap_final, captured_max=rec["cap_max"],
            delivered=delivered, moved=moved,
            pile_xy=pile_xy, drop_xy=drop_center[:2], drop_radius=args.drop_radius,
            cap_radius=args.cap_radius,
            control_hz=I.CONTROL_HZ, joint_order=np.array(I.JOINT_NAMES),
            dist=np.array(json.dumps(dist)),        # 작업물체 분포(분포→전략 분석용)
            free_base=bool(args.free_base), stance=np.array(args.stance), base_z=args.base_z,
            base_pose=np.asarray(rec["base"], dtype=np.float64).reshape(-1, 12),   # [xyz, R 행 우선]
            support_z=np.nan if support_z is None else support_z,
            note=np.array("boulder pick-place teleop; obs=v1 DEMO_OBS_LAYOUT(drop_rel filled)"))
        last_saved["path"] = path
        print(f"\n  ■ 저장 {path.name}  ({len(acts)} step, {len(acts)/I.CONTROL_HZ:.1f}s)  "
              f"배달 {delivered} · 담김 최대 {rec['cap_max']} · 이동 {moved}")

    def respawn():
        ok = bio.reset(init_pos, quats)
        if breader is not None:                          # 들리거나 밀린 차체도 처음 자리로
            breader.reset()
        for _ in range(150):
            robot.apply_action(AA(joint_positions=q_full)); world.step(render=not args.headless)
        print(f"\n  ↺ 돌더미 리셋 {'완료' if ok else '실패(API 시그니처 확인 필요)'}")
        if lmap is not None:                             # 지형이 바뀌었으니 지도도 새로
            lmap.grid[:] = np.nan
            lmap.n_scans = 0

    while simulation_app.is_running():
        if not world.is_playing():                       # GUI 정지(■)·창 닫는 중엔 물리 뷰가 없다 — 화면만 갱신
            simulation_app.update()
            continue
        # 팔 증분 조작
        if not down("SPACE"):
            d = np.zeros(4)
            d[0] = (down("Q") - down("E")) * rate[0]
            d[1] = (down("W") - down("S")) * rate[1]
            d[2] = (down("D") - down("A")) * rate[2]
            d[3] = (down("U") - down("O")) * rate[3]
            arm_tgt[:] = np.clip(arm_tgt + d, I.JLIM_LO, I.JLIM_HI)

        q_full[arm] = arm_tgt
        robot.apply_action(AA(joint_positions=q_full))
        world.step(render=not args.headless)
        if not simulation_app.is_running() or not world.is_playing():
            continue                                     # 창을 닫으면 물리 백엔드가 먼저 내려간다(11-03 종료 시 예외)
        step += 1
        update_base()

        q_now = np.asarray(robot.get_joint_positions()).ravel()[arm]

        # 단발 명령 수집: 이벤트(키·패널 버튼) 또는 폴링 엣지
        if kbd_sub is None:
            for n in ("R", "B", "X", "L"):
                now = down(n)
                if now and not prev[n]:
                    pending.append(n)
                prev[n] = now
        cmds, pending[:] = list(pending), []
        for c in cmds:
            if c == "R":                                  # 녹화 토글
                start_rec() if not rec["on"] else stop_and_save(q_now)
            elif c == "B":                                # 더미 리셋 (녹화 중엔 무시)
                if rec["on"]:
                    print("\n  녹화 중에는 리셋 안 함 — R 로 먼저 정지")
                else:
                    respawn()
            elif c == "L" and ouster is not None:          # LiDAR 스냅샷
                save_lidar_snapshot()
            elif c == "X" and last_saved["path"] is not None:   # 마지막 저장 삭제
                try:
                    last_saved["path"].unlink()
                    print(f"\n  🗑 삭제 {last_saved['path'].name}")
                    last_saved["path"] = None
                except Exception as ex:
                    print(f"  삭제 실패: {ex}")

        # 녹화 프레임(10Hz): acts + obs(v1 레이아웃) 채워 넣기
        if rec["on"] and (step - rec["last"]) >= rec_every:
            rec["last"] = step
            pos = bio.positions()
            cap = count_captured(q_now, pos)
            rec["cap_max"] = max(rec["cap_max"], cap)
            tip = K.forward(q_now[None], geom)[0]
            valid = np.isfinite(pos).all(axis=1)
            centroid = pos[valid].mean(axis=0) if valid.any() else tip
            qvel = (q_now - prev_q) / I.CONTROL_DT
            prev_act = rec["acts"][-1] if rec["acts"] else arm_tgt.copy()
            o = np.zeros(22)
            o[I.DEMO_OBS_LAYOUT["joint_pos"]] = q_now
            o[I.DEMO_OBS_LAYOUT["joint_vel"]] = qvel
            o[I.DEMO_OBS_LAYOUT["tip_world"]] = tip
            o[I.DEMO_OBS_LAYOUT["pile_rel"]] = centroid - tip
            o[I.DEMO_OBS_LAYOUT["drop_rel"]] = drop_center - tip
            o[I.DEMO_OBS_LAYOUT["is_loaded"]] = 1.0 if cap > 0 else 0.0
            o[I.DEMO_OBS_LAYOUT["prev_action"]] = prev_act
            rec["acts"].append(arm_tgt.copy())
            rec["obs"].append(o)
            rec["base"].append(np.r_[geom.base_xyz, geom.base_rot.ravel()])
            prev_q = q_now.copy()

        # LiDAR pile 검출 (주기)
        if ouster is not None and step % max(1, int(args.lidar_every * I.PHYSICS_HZ)) == 0:
            lidar_update(q_now, bio.positions(), t=step / I.PHYSICS_HZ,
                         verbose=(step % int(5 * I.PHYSICS_HZ) == 0))

        # HUD
        if step % hud_every == 0:
            pos_live = bio.positions()
            cap_live = count_captured(q_now, pos_live)
            deliv_live = count_delivered(pos_live, base=rec["init"] if rec["on"] else None)
            state = f"●REC {len(rec['acts'])}f" if rec["on"] else "정지"
            bst = base_info["state"]
            base_txt = "" if bst is None else "\n" + bst.summary() + "\n" + base_info["lifts"].panel_line()
            if panel is not None:
                saved = last_saved["path"].name if last_saved["path"] is not None else "-"
                panel(f"● 녹화 중  {len(rec['acts']) / I.CONTROL_HZ:5.1f} s" if rec["on"]
                      else "○ 대기 (R = 녹화 시작)",
                      f"담김 {cap_live}  ·  배달 {deliv_live}/{args.n}\n마지막 저장: {saved}{base_txt}",
                      lid["text"])
            print(f"  [{state}] boom{arm_tgt[0]:+.2f} stick{arm_tgt[1]:+.2f} "
                  f"bkt{arm_tgt[2]:+.2f} cab{np.degrees(arm_tgt[3]):+5.0f}°   "
                  f"담김 {cap_live} · 배달 {deliv_live}/{args.n}"
                  + ("" if bst is None else f"   기울기 {bst.tilt_deg:.1f}°"))

    return 0


if __name__ == "__main__":
    code = main()
    simulation_app.close()
    sys.exit(code)
