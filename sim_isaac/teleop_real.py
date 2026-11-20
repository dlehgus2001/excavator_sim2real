"""
teleop_real.py — **실기 모형(Fumotec PC-490 1:14.5)을 키보드로 조종** (Isaac Sim GUI). 기본은 흙 없음,
`--site cut|trench` 면 높이맵 흙(절토·터파기 작업장, 아래).

실기 URDF(`assets/urdf_real`)를 Isaac URDF importer 로 가져와, 예전 시뮬 굴착기처럼:
  - **궤도로 지면에 선다** (`--stance ground`, 기본): 하부를 고정하지 않는다. 궤도 바닥이 지면에 닿고 지면 마찰
    μ = I.BASE_PAD_FRICTION(예전 free base 와 같은 값), 반발 0. 궤도는 하부에 붙어 있다(브레이크 잠근 바퀴와 같다).
    버킷으로 땅을 누르거나 팔을 뻗어 흔들면 차체가 들리고·기울고·밀린다 — 패널·콘솔에 들림(궤도 모서리 간격)·기울기·밀림.
    `--stance pinned` = 하부 고정.
  - **유압 밸브 = Jetson 실측 모델** (excavator_core.hydraulics.MeasuredValves, 11-19): 키 → 송신기 스틱 끝까지 민 명령 u
    (붐 −0.60 ~ +0.55 · 암·버킷 ±0.60) → 지연(붐 40 · 암 35 ms) · 1 차 지연 · 데드존 · 방향별 이득 · 붐+암 동시 조작 시 암
    × 0.82, 버킷은 엔코더(링크) 공간에서 보정식으로 관절 속도. 그 뒤는 예전 TeleopValves 그대로 — 목표 앞섬 제한 · 실린더
    끝 쿠션 · 릴리프(드라이브가 한계에 닿으면 목표가 물러남) · 키를 놓으면 그 자리 유지. 정지 토크 = 실기 토크 한계 ×
    TELEOP_STALL_FRACTION. 흙이 없어 '흙 반력으로 느려지기'는 일어나지 않는다(땅을 누르면 릴리프가 받는다).
  - **선회 잠금**(실기 운용 조건 — 선회 안 씀). `--swing` 이면 U/O 로 예전 스풀 선회.
  - 버킷 한계 −32 ~ 119° · 관절 속도 한계 = 실측. 붐·암 한계와 토크·드라이브는 예전 시뮬 기반(보정 전).

흙 작업장 `--site` (core excavator_core.soil_height, 씬 sim_isaac/soil_height_scene.py, 11-20):
  흙 = 1 cm 높이맵을 메시로 덮은 것 + 경험식(McKyes 쐐기식 절삭 저항 · 안식각 · 원지반 자립고 · 토량환산계수 L).
  굴착기는 흙(단단한 바닥 상자, 보이지 않음) 위에 선다. 절삭 저항 + 담긴 흙 무게를 버킷 링크에 걸고, 그 관절 토크를
  유압 밸브의 압력-유량 특성(tau_soil)에 넣는다 — 깊게 파면 느려지고 정지 토크를 넘으면 멈춘다.
    cut     절토: 원지반 z = 0(더 못 판다) 위, 굴착기 앞 0.40 m 부터 높이 0.20 m 흙 더미(I.REAL_CUT_SITE).
    trench  터파기: 평지를 0.20 m 까지 팔 수 있다(그 아래·굴착기 밑 pad 는 단단). 노란 선 = 목표(폭 16 × 길이 37 cm,
            I.REAL_TRENCH_SITE). 선회가 잠겨 있으니 흙은 팔 평면 위(더 앞이나 가까이)에 쏟는다 — 옆에 쏟으려면 --swing.
  흙 재료 `--material dry|default|moist`(MPM 흙과 같은 이름·밀도·점착력) — 실행 중 1/2/3 키로 바꾼다(흙은 그대로).

조작 (예전 텔레옵과 같은 키)
  Q / E   boom 내림 / 올림           W / S   stick 접기 / 펴기
  D / A   bucket 말기 / 펴기          U / O   cab 좌 / 우 선회 (--swing 일 때만)
  SPACE   누르는 동안 팔 정지         B   자세·차체 리셋     P   화면 캡처 → runs/teleop_real/
  R       흙 처음대로 (--site)       1 / 2 / 3   흙 재료 건조 / 중간 / 축축 (--site)
  키가 안 먹으면 뷰포트를 한 번 클릭해 Isaac 창에 포커스를 준다.

    C:\\isaacsim\\python.bat sim_isaac\\teleop_real.py
    C:\\isaacsim\\python.bat sim_isaac\\teleop_real.py --stance pinned
    C:\\isaacsim\\python.bat sim_isaac\\teleop_real.py --site cut
    C:\\isaacsim\\python.bat sim_isaac\\teleop_real.py --site trench --material dry

GUI 는 기본으로 **실시간**(시뮬 시간 = 벽시계)이다: 물리는 늘 1/60 s 씩, 화면은 따라잡았을 때만 그린다(최소 4 step 에 한 번).
물리 매 step 그리던 때는 화면(≈ 28 fps)에 묶여 실시간의 0.46 배로 느렸다. `--no-realtime` = 예전 방식.

검증용: `--keys "Q:3,E:2"` 는 가상 키(이름[+이름]:누르는 초)를 차례로 넣고 `--max-s` 뒤 종료하며 `--out` 에
summary.json 을 쓴다. ⚠️ 사용자 이름이 한글이라 importer 용 임시 폴더를 영문 경로로 바꾼다(_bootstrap.use_ascii_tempdir).
"""
import argparse
import json
from pathlib import Path
import sys
import time
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'sim_isaac'))
from excavator_core import interface as I, soil_mpm as S  # noqa: E402

Q0 = np.array([-0.75, 1.6, 0.9, 0.0])             # 시작 자세: 붐 43° 올림 · 암 92° 접음 · 버킷 52° 말기 (실기 관절각)
MATERIAL_KEYS = {'KEY_1': 'dry', 'KEY_2': 'default', 'KEY_3': 'moist'}   # --site 흙 재료 (I.REAL_SOIL_MATERIALS)
MATERIAL_KO = {'dry': '건조 모래', 'default': '중간(약간 축축)', 'moist': '축축한 모래'}
SITE_KO = {'cut': '절토', 'trench': '터파기', 'heightmap': '실측 지형'}
CMD = ('B', 'P', 'R') + tuple(MATERIAL_KEYS)
VIEWS = {                                          # 카메라 (eye, target) world m — 실기 크기
    'iso': ((0.55, -1.25, 0.6), (0.25, 0.0, 0.18)),    # 오른쪽 앞 위
    'side': ((0.30, -1.30, 0.22), (0.30, 0.0, 0.20)),  # 오른쪽 옆 (팔 평면을 정면으로)
    'cab': ((0.45, 1.20, 0.50), (0.20, 0.0, 0.18)),    # 왼쪽 앞 위 (운전실 쪽)
    'rear': ((-0.9, -0.6, 0.6), (0.1, 0.0, 0.15)),     # 뒤 (카운터웨이트)
    'front': ((1.25, -0.45, 0.45), (0.15, 0.0, 0.18)), # 앞 (운전실 앞유리·붐 발)
    'bucket': ((0.85, -0.55, 0.45), (0.55, 0.0, 0.25)),  # 버킷·링크 장치 가까이
    'work': ((0.85, -1.30, 0.62), (0.40, 0.0, 0.14)),  # 작업장 (--site 기본): 굴착기와 앞 흙을 오른쪽 옆 위에서
}


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--stance', choices=('ground', 'pinned'), default='ground')
    p.add_argument('--view', choices=tuple(VIEWS), default=None,
                   help='시작 카메라: iso · side · cab(운전실 쪽) · rear · work (기본 iso, --site 면 work)')
    p.add_argument('--site', choices=('none', 'cut', 'trench', 'heightmap'), default='none',
                   help='흙 작업장: cut = 절토(앞에 흙 더미) · trench = 터파기(평지를 0.2 m 까지). none = 흙 없음')
    p.add_argument('--material', choices=tuple(I.REAL_SOIL_MATERIALS), default='default',
                   help='--site 흙 재료 (실행 중 1/2/3 키)')
    p.add_argument('--heightmap', type=Path, default=None,
                   help='복원한 지형 NPZ. 지정하면 실측 지형 작업장 사용 (굴착기 설정은 그대로)')
    p.add_argument('--swing', action='store_true',
                   help='선회(U/O) 풀기 — 실기 운용 조건(I.REAL_SWING_USED)은 선회를 안 써 기본 잠금')
    p.add_argument('--keys', default='', help='검증용 가상 키 순서 "이름:초,..."')
    p.add_argument('--max-s', type=float, default=0., help='검증용: sim 이 이 시간을 넘으면 종료 (0 = 무제한)')
    p.add_argument('--out', default=None, help='검증용: summary.json·스크린샷 폴더')
    p.add_argument('--headless', action='store_true', help='검증용 (키보드 없음 — --keys 로)')
    p.add_argument('--no-realtime', action='store_true',
                   help='GUI 에서 물리 매 step 마다 그린다(예전 방식 — 화면이 느리면 시뮬 시간도 그만큼 느리게 흐른다)')
    p.add_argument('--tmp', default=None, help='영문 임시 폴더 (기본 C:\\Users\\Public\\excavator_urdf_view)')
    return p


def make_panel(pending, site='none'):
    try:
        import omni.ui as ui
    except Exception as exc:
        print('  조작 패널 생성 실패(무시): ' + repr(exc))
        return None
    win = ui.Window('Real Excavator Teleop', width=360, height=760 if site != 'none' else 560)
    try:
        win.deferred_dock_in('Property', ui.DockPolicy.CURRENT_WINDOW_IS_ACTIVE)
    except Exception:
        pass
    labels = {}
    with win.frame:
        with ui.VStack(spacing=6):
            title = '실기 모형 (1:14.5) 수동 조종' + (f' — {SITE_KO[site]}' if site != 'none' else '')
            labels['mode'] = ui.Label(title, height=26, style={'font_size': 18})
            labels['stats'] = ui.Label('', height=400 if site != 'none' else 220, word_wrap=True)
            ui.Button('B  자세·차체 리셋', height=32, clicked_fn=lambda: pending.append('B'))
            if site != 'none':
                ui.Button('R  흙 처음대로', height=28, clicked_fn=lambda: pending.append('R'))
                with ui.HStack(height=28, spacing=4):
                    for key, name in MATERIAL_KEYS.items():
                        ui.Button(f'{key[-1]} {MATERIAL_KO[name]}', clicked_fn=lambda k=key: pending.append(k))
            ui.Button('P  화면 캡처', height=28, clicked_fn=lambda: pending.append('P'))
            ui.Label('키를 누르고 있는 동안 관절이 움직인다\n(키가 안 먹으면 뷰포트를 한 번 클릭)\n\n'
                     'Q / E   boom 내림 / 올림\nW / S   stick 접기 / 펴기\nD / A   bucket 말기 / 펴기\n'
                     'U / O   cab 좌 / 우 선회 (--swing)\nSPACE   누르는 동안 팔 정지', word_wrap=True)

    def update(stats):
        labels['stats'].text = stats
    return update, win


class Keys:
    """실제 키보드(carb.input) + 검증용 가상 키 스크립트 (teleop_soil_mpm.Keys 와 같은 형식)."""

    def __init__(self, script, pending, headless):
        self.pending, self.sub, self.inp = pending, None, None
        if not headless:
            import carb.input
            import omni.appwindow
            self.ci = carb.input
            self.kbd = omni.appwindow.get_default_app_window().get_keyboard()
            self.inp = carb.input.acquire_input_interface()
            try:
                self.sub = self.inp.subscribe_to_keyboard_events(self.kbd, self._on_key)
            except Exception as exc:
                print('  키 이벤트 구독 실패: ' + repr(exc))
        self.script, t = [], 0.
        for item in filter(None, (s.strip() for s in script.split(','))):
            name, dur = item.split(':')
            self.script.append((name.strip().upper(), t, t + float(dur)))
            t += float(dur)
        self.script_end = t
        self._fired = set()

    def _on_key(self, e, *_):
        if e.type == self.ci.KeyboardEventType.KEY_PRESS:
            for n in CMD:
                if e.input == getattr(self.ci.KeyboardInput, n):
                    self.pending.append(n)
        return True

    def down(self, name, t):
        if any(name in k.split('+') and a <= t < b for k, a, b in self.script):
            return True
        if self.inp is None:
            return False
        return self.inp.get_keyboard_value(self.kbd, getattr(self.ci.KeyboardInput, name)) > .5

    def poll_commands(self, t):
        for i, (k, a, _) in enumerate(self.script):
            if k in CMD and t >= a and i not in self._fired:
                self._fired.add(i)
                self.pending.append(k)


def run(args, app, report):
    from pxr import Gf, Usd, UsdGeom, UsdPhysics
    from _bootstrap import (_try, add_dome_light, import_urdf_stage, load_api, set_arm_drive_gains,
                            set_arm_joint_limits, set_ground_friction)
    from excavator_core import real_shape as RS
    from excavator_core.base_state import LiftTracker, track_state
    free = args.stance == 'ground'
    stage, usd = import_urdf_stage(app, ROOT / 'assets/urdf_real/excavator_real.urdf', report['_tmp'], 'real_teleop',
                                   fix_base=not free, self_collision=True)
    print(f'  가져온 USD: {usd}  (stance {args.stance})')
    root = stage.GetDefaultPrim()
    if free:                                            # 궤도 바닥이 지면에 막 닿게 (겹치면 튀어 오른다)
        UsdGeom.XformCommonAPI(root).SetTranslate(Gf.Vec3d(0, 0, 0.002))
    art = next(p for p in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies())
               if p.HasAPI(UsdPhysics.ArticulationRootAPI))
    tau_max = np.array([I.REAL_JOINT_MAX_TORQUE[n] for n in I.JOINT_NAMES])
    vel_max = np.array([I.REAL_JOINT_MAX_VELOCITY[n] for n in I.JOINT_NAMES])
    set_arm_drive_gains(stage, I.REAL_DRIVE_STIFFNESS, I.REAL_DRIVE_DAMPING, tau_max, vel_max, joint_limits=False)
    set_arm_joint_limits(stage, I.REAL_JOINT_LIMITS)
    api = load_api(verbose=False)
    world = api['World'](stage_units_in_meters=1.0, physics_dt=1 / I.PHYSICS_HZ, rendering_dt=1 / I.PHYSICS_HZ)
    soil_scene = site = None
    if args.site == 'none':
        world.scene.add_default_ground_plane()
        if free:
            n = set_ground_friction(stage, I.BASE_PAD_FRICTION)
            print(f'  지면 마찰 μ {I.BASE_PAD_FRICTION} (결합 max, 반발 0) — 콜라이더 {n} 개')
    else:                                               # 흙 작업장: 단단한 바닥 상자(보이지 않음) + 높이맵 흙 메시
        from excavator_core import soil_height as SH
        from soil_height_scene import HeightSoilScene
        site = SH.load_heightmap_site(args.heightmap) if args.site == 'heightmap' else SH.make_site(args.site)
        soil_scene = HeightSoilScene(stage, site, friction=I.BASE_PAD_FRICTION)
        print(f'  흙 작업장 {args.site}: 높이맵 {site.field.shape} × {site.field.res * 100:.0f} cm, 단단한 바닥 z '
              f'{site.rigid_floor_z:+.2f} m (pad {site.pad}), 마찰 μ {I.BASE_PAD_FRICTION} — 콜라이더 {soil_scene.n_colliders} 개')
    add_dome_light(stage, intensity=2000.0, verbose=False)
    robot = world.scene.add(api['Articulation'](prim_path=str(art.GetPath()), name='excavator_real'))
    world.reset()
    names = list(robot.dof_names)
    arm = [names.index(f'{n}_joint') for n in I.JOINT_NAMES]
    view = robot._articulation_view                     # 예전 BaseReader 처럼 PhysX 링크 자세를 직접 읽는다
    pv, ib = view._physics_view, view.get_body_index('base_link')
    if free:
        pose0 = robot.get_world_pose()
    from real_visuals import HydCylinders, link_poses_from_view, polish_materials
    read_links = link_poses_from_view(robot)
    cylinders = HydCylinders(stage)                     # 유압 실린더 · 버킷 링크 장치 그림 (보기용)
    print(f'  재질 손질: {polish_materials(stage)} 개 (거칠기·금속감)')
    if not args.headless:
        sc, _ = _try([('isaacsim.core.utils.viewports', 'set_camera_view')])
        eye, target = VIEWS[args.view or ('iso' if args.site == 'none' else 'work')]
        sc(eye=np.array(eye), target=np.array(target))
    Action = api['ArticulationAction']
    lo = np.array([I.REAL_JOINT_LIMITS[n][0] for n in I.JOINT_NAMES])
    hi = np.array([I.REAL_JOINT_LIMITS[n][1] for n in I.JOINT_NAMES])
    full = np.zeros(len(names))

    def set_pose(q):
        full[arm] = q
        if free:
            robot.set_world_pose(position=pose0[0], orientation=pose0[1])
            robot.set_linear_velocity(np.zeros(3))
            robot.set_angular_velocity(np.zeros(3))
        robot.set_joint_positions(full)
        robot.set_joint_velocities(np.zeros_like(full))
        robot.apply_action(Action(joint_positions=full.copy()))

    def base_pose():
        tf = np.asarray(pv.get_link_transforms()).reshape(-1, pv.max_links, 7)[0]
        return tf[ib, :3].astype(float), S.quat_xyzw_to_matrix(tf[ib, 3:])

    set_pose(Q0)
    for _ in range(int(I.PHYSICS_HZ)):                  # 1 s 가라앉히기
        world.step(render=not args.headless)
        cylinders.update(read_links())
    p0 = base_pose()[0] if free else None
    from excavator_core.hydraulics import MeasuredValves
    swing = args.swing or I.REAL_SWING_USED
    valves = MeasuredValves(Q0, swing=swing, stall_torque=I.TELEOP_STALL_FRACTION * tau_max, lo=lo, hi=hi,
                            stiffness=I.REAL_DRIVE_STIFFNESS)       # 실측 유압 모델 (지연·1차 지연·데드존·방향별 이득)
    soil = None
    if site is not None:                                # 버킷–흙: core 가 깎고·힘을 내고, 여기서 버킷 링크에 건다
        from excavator_core import kinematics as K
        from soil_height_scene import BucketLoadVisual, BucketWrench
        soil = SH.BucketSoil(site, SH.SoilParams.from_name(args.material))
        wrench = BucketWrench(robot)
        load_vis = BucketLoadVisual(stage, soil.b)
        geom0 = K.geom_real()
        soil_hud = dict(max_force_n=0., max_depth_m=0., max_load_kg=0., max_tau_frac=np.zeros(4), dumped_m3=0.)
        tau_soil = np.zeros(4)
        inv0 = soil.invariant()

        def soil_geom():
            p, R = base_pose()
            return geom0.with_base_pose(p, R)
        # 흙 저항의 방향·켜짐 = '레버가 여는' 날끝 속도: 밸브의 의도 유량(흙 반력으로 줄이기 전, valves.intent)을 실측 관절각
        # 에서 차체 좌표로 FK 차분해 실측 차체 회전으로 돌린다.
        #  - 실측 차체 자세로 FK 하면 차체 흔들림이 가짜 속도(옆 성분 포함)가 돼 3 cm 밀렸다(11-20 GUI).
        #  - 관절 목표 차분(흙 반력으로 줄인 유량)을 쓰면 정지 토크에서 명령 0 → 저항 0 → 다시 움직임 → 저항 최대로
        #    켜졌다 꺼지며 차체가 0 ↔ 28° 들썩이고 흙이 0.2 s 에 1.5 L 씩 '팍' 밀려 솟았다(11-20 누르기).
        def cmd_tip_velocity(q, g):
            dt = 1 / I.PHYSICS_HZ
            a = K.forward(q, geom0)[0]
            b = K.forward(q + valves.intent * dt, geom0)[0]
            return g.base_rot @ (b - a) / dt
    pending = []
    keys = Keys(args.keys, pending, args.headless)
    panel = None if args.headless else make_panel(pending, args.site)
    corners = RS.track_contact_points()
    lifts = LiftTracker()
    hud = dict(max_slide_m=0., max_effort_frac=np.zeros(4), max_track_err=np.zeros(4))
    trace, step, t_wall0 = [], 0, time.perf_counter()
    shot_dir = Path(args.out) if args.out else ROOT / 'runs/teleop_real'
    tgt = Q0.copy()
    print('\n  조작: Q/E boom  W/S stick  D/A bucket  U/O cab  SPACE 정지  B 리셋  P 캡처', flush=True)
    # 실시간 맞추기 (GUI 기본): 물리는 늘 1/60 s 씩, 그리기는 시뮬이 벽시계를 따라잡았을 때만(최소 RT_MAX_SKIP+1 step 에 한 번).
    # 물리 매 step 그리면 화면 속도(≈ 28 fps)에 묶여 시뮬 시간이 실시간의 0.46 배로 흘렀다(11-18 v6 실측). 앞서면 기다린다.
    realtime = not (args.headless or args.no_realtime)
    RT_MAX_SKIP = 3
    rt = dict(base=None, skipped=0, renders=0)
    while app.is_running():
        if not world.is_playing():
            app.update()
            rt['base'] = None                           # 멈췄다 다시 재생하면 벽시계 기준을 다시 잡는다
            continue
        t = step / I.PHYSICS_HZ
        keys.poll_commands(t)
        cmds, pending[:] = list(pending), []
        for c in cmds:
            if c == 'B':
                set_pose(Q0)
                tgt = valves.reset(Q0)
                print('\n  ↺ 자세·차체 리셋', flush=True)
            elif c == 'R' and soil is not None:
                soil.reset()
                inv0 = soil.invariant()
                soil_scene.update(force=True)
                print('\n  ↺ 흙 처음대로', flush=True)
            elif c in MATERIAL_KEYS and soil is not None:
                soil.set_params(SH.SoilParams.from_name(MATERIAL_KEYS[c]))
                print(f'\n  흙 재료 → {MATERIAL_KO[soil.p.name]} (자립고 {soil.p.stand_height:.2f} m, 안식각 '
                      f'{soil.p.repose_deg:.0f}°)', flush=True)
            elif c == 'P':
                shot_dir.mkdir(parents=True, exist_ok=True)
                path = shot_dir / f"teleop_real_{time.strftime('%Y%m%d_%H%M%S')}_{step}.png"
                try:
                    from omni.kit.viewport.utility import capture_viewport_to_file, get_active_viewport
                    capture_viewport_to_file(get_active_viewport(), str(path))
                    print(f'\n  📷 {path}', flush=True)
                except Exception as exc:
                    print('\n  스크린샷 실패: ' + repr(exc), flush=True)
        q_now = np.asarray(robot.get_joint_positions()).ravel()[arm]
        lever = np.zeros(4)
        if not keys.down('SPACE', t):
            lever = np.array([keys.down('Q', t) - keys.down('E', t), keys.down('W', t) - keys.down('S', t),
                              keys.down('D', t) - keys.down('A', t),
                              (keys.down('U', t) - keys.down('O', t)) if swing else 0], float)
        tgt = valves.step(lever, q_now, tau_soil if soil is not None else None)
        full[arm] = tgt
        robot.apply_action(Action(joint_positions=full.copy()))
        links = read_links()
        if soil is not None:                            # 흙: 실측 버킷 자세로 깎고, 명령한 날끝 속도로 저항 방향
            g = soil_geom()
            v_cmd = cmd_tip_velocity(q_now, g)
            Rb, pb = links['bucket']
            contact = soil.step(Rb, pb, v_cmd, 1 / I.PHYSICS_HZ)
            soil.relax()
            f_tot, _ = wrench.apply(pb, contact.wrenches())
            tau_soil = SH.joint_torques(q_now, g, contact.wrenches())
            soil_hud['max_force_n'] = max(soil_hud['max_force_n'], float(np.linalg.norm(contact.cut_force)))
            soil_hud['max_depth_m'] = max(soil_hud['max_depth_m'], contact.depth_m)
            soil_hud['max_load_kg'] = max(soil_hud['max_load_kg'], soil.load_mass)
            soil_hud['max_tau_frac'] = np.maximum(soil_hud['max_tau_frac'], np.abs(tau_soil) / tau_max)
        render = not args.headless
        if realtime:
            now = time.perf_counter()
            if rt['base'] is None:
                rt['base'] = now - step / I.PHYSICS_HZ
            lag = (now - rt['base']) - (step + 1) / I.PHYSICS_HZ   # > 0 = 시뮬이 벽시계보다 늦다
            if lag < 0:
                time.sleep(-lag)                       # 앞서면 기다린다 (실시간보다 빨라지지 않게)
            render = lag < 1 / I.PHYSICS_HZ or rt['skipped'] >= RT_MAX_SKIP
            if render and lag > 0.25:                   # 너무 뒤처지면(창 끌기 등) 따라잡지 않고 기준을 옮긴다
                rt['base'] += lag
            rt['skipped'] = 0 if render else rt['skipped'] + 1
            rt['renders'] += render
        if render:                                      # 실린더 그림·흙 메시는 그리는 step 에만 (USD 쓰기 줄이기)
            cylinders.update(links)
            if soil_scene is not None:
                soil_scene.update()
                load_vis.update(*links['bucket'], soil.load)
        world.step(render=render)
        step += 1
        eff = np.abs(np.asarray(robot.get_measured_joint_efforts()).ravel()[arm])
        hud['max_effort_frac'] = np.maximum(hud['max_effort_frac'], eff / tau_max)
        if step % I.ACTION_REPEAT == 0:                 # 10 Hz 지표
            st, slide = None, 0.
            if free:
                p, R = base_pose()
                st = track_state(p, R, corners, 0.0, p0[2], I.REAL_TRACK_LIFT_EPS_M, I.REAL_TRACK_SHOE_WIDTH_M)
                slide = float(np.linalg.norm(p[:2] - p0[:2]))
                hud['max_slide_m'] = max(hud['max_slide_m'], slide)
                msg = lifts.update(st, t)
                if msg:
                    print('\n  ' + msg, flush=True)
            soil_txt, soil_rec = '', {}
            if soil is not None:
                prog = site.progress()
                c = soil.last
                soil_rec = dict(soil_depth_m=c.depth_m, soil_force_n=np.round(c.cut_force, 2).tolist(),
                                soil_load_kg=soil.load_mass, soil_tau=np.round(tau_soil, 2).tolist(),
                                soil_pushed_m3=soil.totals['pushed_m3'], soil_hmax_m=float(site.field.h.max()),
                                **{k: v for k, v in prog.items() if k in ('mean_depth_m', 'done', 'pile_m3')})
                soil_txt = (f"\n\n흙 {MATERIAL_KO[soil.p.name]}  안식각 {soil.p.repose_deg:.0f}° · 자립고 "
                            f"{soil.p.stand_height:.2f} m · L {soil.p.swell:.2f}\n"
                            f"절삭 깊이 {c.depth_m * 100:.1f} cm  저항 {np.linalg.norm(c.cut_force):.0f} N"
                            f" (최대 {soil_hud['max_force_n']:.0f})\n"
                            f"흙 토크/한계  {np.array2string(np.abs(tau_soil[:3]) / tau_max[:3], precision=2)}\n"
                            f"버킷 {soil.load * 1e3:.2f} / {soil.b.capacity * 1e3:.2f} L  ({soil.load_mass:.2f} kg)\n"
                            f"깎음 {(soil.totals['cut_bank_m3'] + soil.totals['cut_loose_m3']) * 1e3:.1f} L · "
                            f"쏟음 {soil.totals['spilled_m3'] * 1e3:.1f} L · 밀림 {soil.totals['pushed_m3'] * 1e3:.1f} L\n"
                            + (f"터파기 평균 깊이 {prog['mean_depth_m'] * 100:.1f} / {site.target[2] * 100:.0f} cm  "
                               f"(최소 {prog['min_depth_m'] * 100:.1f}) · {prog['done'] * 100:.0f} %"
                               if site.kind == 'trench' else
                               f"더미 남은 부피 {prog['pile_m3'] * 1e3:.1f} / {prog['pile0_m3'] * 1e3:.1f} L"))
            if args.out:
                trace.append(dict(t=t, q=q_now.tolist(), tgt=tgt.tolist(), lever=lever.tolist(), u=valves.u.tolist(),
                                  effort_frac=(eff / tau_max).tolist(), **soil_rec,
                                  **({} if st is None else dict(tilt_deg=st.tilt_deg, pitch_deg=st.pitch_deg,
                                                                roll_deg=st.roll_deg, clearance_m=st.clearance_m.tolist(),
                                                                slide_m=slide))))
            if panel:
                panel[0](f"관절 (deg)  {np.array2string(np.degrees(q_now[:3]), precision=1)}\n"
                         f"밸브 u  {np.array2string(valves.u, precision=2)}  (선회 {'사용' if swing else '잠금'})\n"
                         f"토크/한계  {np.array2string(eff / tau_max, precision=2)}\n"
                         f"릴리프·정지  {'예' if valves.stalled.any() else '-'}\n\n"
                         + ('하부 고정' if st is None else
                            f"{st.summary()}\n{lifts.panel_line()}\n밀림 {slide * 100:.1f} cm "
                            f"(최대 {hud['max_slide_m'] * 100:.1f} cm)")
                         + soil_txt + f"\n\nsim {t:.0f} s")
            if step % int(2 * I.PHYSICS_HZ) == 0:
                print(f"  t={t:5.1f}s q {np.round(q_now, 2)}  토크/한계 {np.round(eff / tau_max, 2)}"
                      + ('' if st is None else f"  기울기 {st.tilt_deg:.1f}° 들림 {max(0., st.clearance_m.max()) * 1000:.1f} mm"
                                               f" 밀림 {slide * 1000:.1f} mm")
                      + ('' if soil is None else
                         f"  흙: 깊이 {soil.last.depth_m * 100:.1f} cm 저항 {np.linalg.norm(soil.last.cut_force):.0f} N"
                         f" 버킷 {soil.load * 1e3:.2f} L"
                         + (f" 터파기 {soil_rec['mean_depth_m'] * 100:.1f} cm ({soil_rec['done'] * 100:.0f} %)"
                            if site.kind == 'trench' else f" 더미 {soil_rec['pile_m3'] * 1e3:.1f} L")), flush=True)
        if args.max_s and t >= args.max_s and t >= keys.script_end:
            break
    wall = time.perf_counter() - t_wall0
    if realtime:
        print(f'  실시간 비 {step / I.PHYSICS_HZ / max(wall, 1e-9):.2f} (sim/wall) · 화면 {rt["renders"] / max(wall, 1e-9):.0f} fps',
              flush=True)
    report.update(realtime=realtime, render_fps=rt['renders'] / max(wall, 1e-9) if realtime else None)
    report.update(stance=args.stance, sim_s=step / I.PHYSICS_HZ, wall_s=wall, steps=step,
                  q_final=np.asarray(robot.get_joint_positions()).ravel()[arm].tolist(),
                  max_effort_frac=hud['max_effort_frac'].tolist(), max_slide_m=hud['max_slide_m'],
                  max_lift_m=lifts.max_lift_m, max_tilt_deg=lifts.max_tilt_deg, lift_events=lifts.events,
                  finite=bool(np.isfinite(robot.get_joint_positions()).all()))
    if soil is not None:
        report.update(site=args.site, material=soil.p.name, soil_progress=site.progress(),
                      soil_totals=dict(soil.totals), soil_load_m3=soil.load,
                      soil_ledger_drift_m3=soil.invariant() - inv0,
                      soil_max_force_n=soil_hud['max_force_n'], soil_max_depth_m=soil_hud['max_depth_m'],
                      soil_max_load_kg=soil_hud['max_load_kg'], soil_max_tau_frac=soil_hud['max_tau_frac'].tolist())
        if args.heightmap:
            report['heightmap'] = str(args.heightmap.resolve())
    if args.out:
        (Path(args.out) / 'trace.json').write_text(json.dumps(trace), encoding='utf-8')
    report['status'] = 'passed' if report['finite'] else 'failed'


def main(argv=None):
    args = parser().parse_args(argv)
    if args.heightmap is not None:
        args.site = 'heightmap'
        if not args.heightmap.is_file():
            parser().error(f'heightmap does not exist: {args.heightmap}')
    elif args.site == 'heightmap':
        parser().error('--site heightmap requires --heightmap PATH')
    report = dict(status='starting')
    if args.out:
        Path(args.out).mkdir(parents=True, exist_ok=True)
    from _bootstrap import default_urdf_tmp, korean_font_args, use_ascii_tempdir
    report['_tmp'] = use_ascii_tempdir(args.tmp or default_urdf_tmp())
    from isaacsim import SimulationApp
    app = SimulationApp({'headless': args.headless, 'extra_args': [] if args.headless else korean_font_args()})
    code = 1
    try:
        run(args, app, report)
        code = 0 if report['status'] == 'passed' else 1
    except Exception as exc:
        report.update(status='failed', error=repr(exc), traceback=traceback.format_exc())
        traceback.print_exc()
    finally:
        report.pop('_tmp', None)
        if args.out:
            (Path(args.out) / 'summary.json').write_text(json.dumps(report, indent=2, default=float), encoding='utf-8')
        print(json.dumps({k: v for k, v in report.items() if k != 'traceback'}, default=float), flush=True)
    import os
    sys.stdout.flush()
    os._exit(code)


if __name__ == '__main__':
    main()
