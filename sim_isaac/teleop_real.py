"""
teleop_real.py — **실기 모형(Fumotec PC-490 1:14.5)을 키보드로 조종** (Isaac Sim GUI). 기본은 흙 없음,
`--site cut|trench` 면 높이맵 흙(절토·터파기 작업장, 아래).

실기 URDF(`assets/urdf_real`)의 관절 위치, 링크 질량과 관성은 공통이다.
  - **지면 접촉** (`--stance ground`, 기본). 절토·터파기는 지금 흙의 높이와 경사에서 양쪽 궤도 반력을
    계산한다. 나머지 씬은 PhysX 접지면을 쓴다. 버킷으로 땅을 누르면 차체가 기울고 들릴 수 있다.
    `--stance pinned`로 하부를 고정하면 주행할 수 없다.
  - **유압 밸브 = Jetson 실측 모델** (excavator_core.hydraulics, 11-19): 키 → 송신기 스틱 끝까지 민 명령 u
    (붐 −0.60 ~ +0.55 · 암·버킷 ±0.60) → 지연(붐 40 · 암 35 ms) · 1 차 지연 · 데드존 · 방향별 이득 · 붐+암 동시 조작 시 암
    × 0.82, 버킷은 엔코더(링크) 공간에서 보정식으로 관절 속도. 흙과의 접촉은 버킷에 외력을 주고 밸브 부하로 전달된다.
  - 절토·터파기에서는 WorksiteValves 가 한 스텝 동안의 유량을 적분한다. 토압과 적재 하중을 반영하고
    실린더 끝에서 감속한다. 관절별 감쇠와 선회 모터의 가속·제동 토크는 모형용 시뮬레이션 추정값이다.
  - **선회 기본 허용**. U/O 로 선회, `--no-swing` 이면 선회 잠금.
  - 버킷 한계 −32 ~ 119° · 관절 속도 한계 = 실측. 붐·암 한계와 토크·드라이브는 예전 시뮬 기반(보정 전).
  - **이동 모드(Tab)**. 앞뒤는 하부(궤도) 기준이다. 모드를 바꾸면 밸브 유량을 비우고 팔·선회를 정지한다.
    누르고 있던 작업·주행 키는 놓은 뒤 다시 눌러야 한다. 카메라는 차체를 따라간다.
    절토·터파기에서 W/S = 왼쪽 궤도 전진/후진, I/K = 오른쪽 궤도 전진/후진.
    W+I 직진, S+K 후진, 한쪽만 누르면 회전, W+K 오른쪽 제자리 선회, S+I 왼쪽 제자리 선회.
    SHIFT 빠르게, SPACE 감속 정지. 접지 하중과 전단력에 따라 미끄러질 수 있다.
    흙 없는 평지(`--site none`)에서는 PhysX 접지판과 기존 W/S 앞뒤, A/D 좌우 선회를 사용한다.
    복원 지형(`--heightmap`)은 고정 작업점에서 굴착만 지원한다.

흙 작업장 --site cut|trench (soil_grid, 씬 sim_isaac/soil_height_scene.py):
  원지반·흐트러진 흙·궤도 자국을 구분하는 격자와 쏟아지는 흙의 비행을 함께 계산한다.
  절삭 저항과 담긴 흙 무게를 버킷 링크에 걸고, 그 관절 토크를
  유압 밸브의 압력-유량 특성(tau_soil)에 넣는다 — 깊게 파면 느려지고 정지 토크를 넘으면 멈춘다.
    cut     절토는 높이 0인 목표면 아래 0.20 m까지 파낼 수 있다. 굴착기 앞 0.28 m부터 높이 0.14 m,
            부피 7.4 L의 원뿔형 흙더미가 있다(I.REAL_CUT_SITE). 터파기와 같은 덤프 상자(9.7 L)가
            왼쪽 45°에 있다. T를 누르면 상자를 비우고 운반한 대수와 부피를 센다.
    trench  터파기: 평지를 0.20 m 까지 팔 수 있다(그 아래는 단단). 노란 선 = 목표(폭 16 × 길이 37 cm × 깊이 12 cm,
            I.REAL_TRENCH_SITE). **덤프 상자**(덤프트럭 적재함 모양, 안치수 44 × 20 × 11 cm = 9.7 L — 목표 흙이 다
            들어간다)가 터파기 방향에서 왼쪽 45°(U 로 선회)에 있다: 붐을 올려 벽 위로 가져가 버킷을 펴면(A) 상자에 쌓이고,
            가장자리가 벽보다 높아지면 벽 너머로 넘친다. 버킷은 상자 벽에 부딪힌다. `--no-swing` 이면 팔 평면 위에 쏟는다.
  흙 재료 `--material dry|default|moist`(MPM 흙과 같은 이름·밀도·점착력) — 실행 중 1/2/3 키로 바꾼다(흙은 그대로).

작업 모니터(머신 가이던스, 기본 켜짐 · `--no-monitor` 로 끔, core excavator_core.guidance): 실기 운전석 옆 모니터처럼 뷰포트
왼쪽 창에 목표면 vs 지금 흙·버킷 날끝 — 큰 글씨(날끝이 목표면 위/도달/아래 몇 cm), 라이트바, 옆모습(날끝을 지나는 팔 평면
단면: 흙·목표면·더 팔 흙·과굴착·기계), 평면도(칸마다 흙 − 목표면 색, 궤도·상부·팔·버킷 날·목표 범위), 날 좌우 끝·거리·
높이·버킷 각·선회각. 목표면: 터파기 = 노란 범위 안 −0.12 m · 밖 0, 절토 = 원지반 z 0. 실측 지형·흙 없음은 목표면이 없어
지금 흙(지면) 기준. P 캡처 때 모니터 그림도 `_monitor.png` 로, `--out` 이면 2 s 마다 `monitor_*.png`.

조작 (예전 텔레옵과 같은 키)
  Q / E   boom 내림 / 올림           W / S   stick 접기 / 펴기
  D / A   bucket 말기 / 펴기          U / O   cab 좌 / 우 선회 (기본 허용)
  SPACE   누르는 동안 팔 정지         B   자세·차체 리셋     P   화면 캡처 → runs/teleop_real/
  TAB     작업 ↔ 이동 모드            (절토·터파기) W/S 왼쪽 · I/K 오른쪽 · SHIFT 빠르게
  R       흙 처음대로 (--site)       1 / 2 / 3   흙 재료 건조 / 중간 / 축축 (--site)
  T       트럭 교대 (--site cut|trench: 덤프 상자를 비우고 실어 보낸 트럭 수·부피를 센다)
  [ / ]   시간 느리게 / 빠르게 (0.1 · 0.25 · 0.5 · 0.75 · 1 배, 시작 값 --speed)
  키가 안 먹으면 뷰포트를 한 번 클릭해 Isaac 창에 포커스를 준다.

    C:\\isaacsim\\python.bat sim_isaac\\teleop_real.py
    C:\\isaacsim\\python.bat sim_isaac\\teleop_real.py --stance pinned
    C:\\isaacsim\\python.bat sim_isaac\\teleop_real.py --site cut
    C:\\isaacsim\\python.bat sim_isaac\\teleop_real.py --site trench --material dry

GUI 는 기본으로 **실시간**(시뮬 시간 = 벽시계)이다: 물리는 늘 1/60 s 씩, 화면은 따라잡았을 때만 그린다(최소 4 step 에 한 번).
물리 매 step 그리던 때는 화면(≈ 28 fps)에 묶여 실시간의 0.46 배로 느렸다. `--no-realtime` = 예전 방식.
**느리게**: `--speed 0.5` 면 시뮬 시간이 벽시계의 절반으로 흐른다(실행 중 [ ] 키·패널 버튼으로 바꿈). 물리 step·밸브·궤도는
sim 시간 그대로라 동작·기록(sim 시각)은 같고 사람에게만 느리게 보인다 — 직접 조작해 시연을 모을 때.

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
CMD = ('B', 'P', 'R', 'T', 'TAB', 'LEFT_BRACKET', 'RIGHT_BRACKET') + tuple(MATERIAL_KEYS)
SHARED_KEYS = ('W', 'S', 'A', 'D', 'Q', 'E', 'U', 'O', 'I', 'K')   # 작업·이동 모드 키 (TAB 때 누르고 있으면 놓을 때까지 무시)
VIEWS = {                                          # 카메라 (eye, target) world m — 실기 크기
    'iso': ((0.55, -1.25, 0.6), (0.25, 0.0, 0.18)),    # 오른쪽 앞 위
    'side': ((0.30, -1.30, 0.22), (0.30, 0.0, 0.20)),  # 오른쪽 옆 (팔 평면을 정면으로)
    'cab': ((0.45, 1.20, 0.50), (0.20, 0.0, 0.18)),    # 왼쪽 앞 위 (운전실 쪽)
    'rear': ((-0.9, -0.6, 0.6), (0.1, 0.0, 0.15)),     # 뒤 (카운터웨이트)
    'front': ((1.25, -0.45, 0.45), (0.15, 0.0, 0.18)), # 앞 (운전실 앞유리·붐 발)
    'bucket': ((0.85, -0.55, 0.45), (0.55, 0.0, 0.25)),  # 버킷·링크 장치 가까이
    'work': ((1.05, -1.70, 0.79), (0.42, 0.0, 0.33)),  # 작업장 (--site 기본): 굴착기와 앞 흙을 오른쪽 옆 위에서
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
    p.add_argument('--swing', action=argparse.BooleanOptionalAction, default=I.REAL_SWING_USED,
                   help='선회(U/O) 허용 (기본 켜짐, --no-swing 으로 잠금)')
    p.add_argument('--monitor', action=argparse.BooleanOptionalAction, default=True,
                   help='작업 모니터(머신 가이던스) 창 — 뷰포트 왼쪽 (기본 켜짐)')
    p.add_argument('--keys', default='', help='검증용 가상 키 순서 "이름:초,..."')
    p.add_argument('--max-s', type=float, default=0., help='검증용: sim 이 이 시간을 넘으면 종료 (0 = 무제한)')
    p.add_argument('--out', default=None, help='검증용: summary.json·스크린샷 폴더')
    p.add_argument('--headless', action='store_true', help='검증용 (키보드 없음 — --keys 로)')
    p.add_argument('--no-realtime', action='store_true',
                   help='GUI 에서 물리 매 step 마다 그린다(예전 방식 — 화면이 느리면 시뮬 시간도 그만큼 느리게 흐른다)')
    p.add_argument('--speed', type=float, default=1.0,
                   help='GUI 시간 배율 sim 초 / 벽시계 초 (0 < 값 ≤ 1, 예: 0.5 = 절반 속도). 실행 중 [ ] 키로 '
                        + ' · '.join(f'{s:g}' for s in I.REAL_TELEOP_SPEEDS) + ' 사이를 바꾼다')
    p.add_argument('--tmp', default=None, help='영문 임시 폴더 (기본 C:\\Users\\Public\\excavator_urdf_view)')
    return p


def step_speed(cur, d):
    """시간 배율을 I.REAL_TELEOP_SPEEDS 의 다음 단계로 (d < 0 느리게, > 0 빠르게). 단계 사이 값이면 가까운 쪽 단계로."""
    steps = I.REAL_TELEOP_SPEEDS
    if d < 0:
        lower = [s for s in steps if s < cur - 1e-9]
        return lower[-1] if lower else steps[0]
    higher = [s for s in steps if s > cur + 1e-9]
    return higher[0] if higher else steps[-1]


def track_keys(held):
    """Two independent levers. Opposed keys on the same belt cancel."""
    return float(held('W') - held('S')), float(held('I') - held('K'))


def shoe_support(guide, p, R, corners):
    """Effective ground at the four shoe centres for the clearance display."""
    half = .5 * I.REAL_TRACK_SHOE_WIDTH_M
    side = np.linspace(-half, half, 5)
    # Project all probes into the same height datum as the centre of each
    # shoe. The outer edge can be supported while the centre spans a cut.
    xyz = (p + corners @ R.T)[:, None, :] + side[None, :, None] * R[:, 1]
    x, y = xyz[..., 0], xyz[..., 1]
    f = guide.f
    h = guide.surface_z(x, y)
    valid = ((x >= f.x0) & (x < f.x0 + f.shape[0] * f.res)
             & (y >= f.y0) & (y < f.y0 + f.shape[1] * f.res))
    return np.max(np.where(valid, h, 0.) - side * R[2, 1], axis=1)


def make_panel(pending, site='none', can_drive=True):
    try:
        import omni.ui as ui
    except Exception as exc:
        print('  조작 패널 생성 실패(무시): ' + repr(exc))
        return None
    win = ui.Window('Real Excavator Teleop', width=395, height=850 if site != 'none' else 680)
    try:
        win.deferred_dock_in('Property', ui.DockPolicy.CURRENT_WINDOW_IS_ACTIVE)
    except Exception:
        pass
    labels = {}
    with win.frame, ui.ScrollingFrame(horizontal_scrollbar_policy=ui.ScrollBarPolicy.SCROLLBAR_ALWAYS_OFF):
        with ui.VStack(spacing=5, height=0):
            title = '실기 모형 (1:14.5) 수동 조종' + (f' — {SITE_KO[site]}' if site != 'none' else '')
            labels['mode'] = ui.Label(title, height=26, style={'font_size': 18})
            if can_drive:
                ui.Button('TAB  작업 ↔ 이동 모드', height=30, clicked_fn=lambda: pending.append('TAB'))
                ui.Label('W / S   왼쪽 궤도 전진 / 후진     I / K   오른쪽 궤도 전진 / 후진\n'
                         'SHIFT   고속      SPACE   정지' if site in ('cut', 'trench') else
                         'W / S   앞 / 뒤     A / D   선회     SHIFT   고속', height=38, word_wrap=True)
            labels['stats'] = ui.Label('', height=0, word_wrap=True)
            ui.Button('B  자세·차체 리셋', height=32, clicked_fn=lambda: pending.append('B'))
            if site != 'none':
                ui.Button('R  흙 처음대로', height=28, clicked_fn=lambda: pending.append('R'))
                if site in ('cut', 'trench'):
                    ui.Button('T  트럭 교대 (덤프 상자 비우기)', height=28, clicked_fn=lambda: pending.append('T'))
                with ui.HStack(height=28, spacing=4):
                    for key, name in MATERIAL_KEYS.items():
                        ui.Button(f'{key[-1]} {MATERIAL_KO[name]}', clicked_fn=lambda k=key: pending.append(k))
            ui.Button('P  화면 캡처', height=28, clicked_fn=lambda: pending.append('P'))
            with ui.HStack(height=28, spacing=4):
                ui.Button('[  시간 느리게', clicked_fn=lambda: pending.append('LEFT_BRACKET'))
                ui.Button(']  시간 빠르게', clicked_fn=lambda: pending.append('RIGHT_BRACKET'))
            ui.Label('키를 누르고 있는 동안 관절이 움직인다\n(키가 안 먹으면 뷰포트를 한 번 클릭)\n\n'
                     'Q / E   boom 내림 / 올림\nW / S   stick 접기 / 펴기\nD / A   bucket 말기 / 펴기\n'
                     'U / O   cab 좌 / 우 선회\nSPACE   누르는 동안 팔 정지', height=0, word_wrap=True)

    def update(stats, mode=None):
        labels['stats'].text = stats
        if mode is not None and labels['mode'].text != mode:
            labels['mode'].text = mode
    return update, win


def _abgr(rgb):
    """omni.ui 색 (0xAABBGGRR)."""
    r, g, b = (int(c) & 0xFF for c in rgb)
    return 0xFF000000 | (b << 16) | (g << 8) | r


class MonitorWindow:
    """작업 모니터 창 (core guidance 의 그림 + 글). 실기 머신 가이던스 모니터처럼 운전석 옆 — 뷰포트 왼쪽에 붙인다.
    그림은 numpy RGBA → ui.ByteImageProvider (10 Hz)."""

    DOCK_RATIO = 0.40                                   # 뷰포트 자리에서 모니터가 차지하는 폭 (0.27 이면 옆모습이 잘렸다)

    def __init__(self, guide):
        import omni.ui as ui
        from excavator_core.guidance import image_sizes
        self.ui, self.guide, self.docked = ui, guide, False
        self.sizes = image_sizes()
        (tw, th), (_, qh) = self.sizes['top'], self.sizes['plan']
        self.win = ui.Window('Machine Guidance', width=tw + 30, height=th + qh + 300)
        self.prov = {k: ui.ByteImageProvider() for k in self.sizes}
        fit = ui.IwpFillPolicy.IWP_PRESERVE_ASPECT_FIT         # 창이 좁으면 비율 그대로 줄인다
        grey = {'font_size': 14, 'color': 0xFF9A9A9A}
        with self.win.frame:
            with ui.ScrollingFrame(horizontal_scrollbar_policy=ui.ScrollBarPolicy.SCROLLBAR_ALWAYS_OFF):
                with ui.VStack(spacing=4, height=0):
                    ui.Label('작업 모니터 — 목표면 vs 지금', height=20, style=grey)
                    self.head = ui.Label('', height=34, style={'font_size': 26})
                    self.hint = ui.Label('', height=20, style={'font_size': 15})
                    ui.ImageWithProvider(self.prov['top'], height=th, fill_policy=fit)
                    ui.Label('라이트바 · 옆모습(날끝 지나는 팔 평면) / 평면도(위 = 앞)', height=18, style=grey)
                    ui.ImageWithProvider(self.prov['plan'], height=qh, fill_policy=fit)
                    self.details = ui.Label('', word_wrap=True, height=0, style={'font_size': 15})
                    ui.Label(guide.legend(), word_wrap=True, height=0, style=grey)

    def dock(self):
        """뷰포트 왼쪽에 붙인다 (창이 한 번 그려진 뒤에 부른다). 실패하면 떠 있는 창으로 둔다."""
        self.docked = True
        try:
            vp = self.ui.Workspace.get_window('Viewport')
            if vp is not None:
                self.win.dock_in(vp, self.ui.DockPosition.LEFT, self.DOCK_RATIO)
        except Exception as exc:
            print('  작업 모니터 붙이기 실패(떠 있는 창): ' + repr(exc))

    def update(self, r, imgs=None):
        text, hint, col = self.guide.headline(r)
        self.head.text, self.hint.text = text, hint
        if col != getattr(self, '_col', None):          # 색이 바뀔 때만 (스타일을 다시 쓰면 다시 배치한다)
            self._col = col
            self.head.style = {'font_size': 26, 'color': _abgr(col)}
        self.details.text = self.guide.details(r)
        for k, img in (imgs or {}).items():
            self.prov[k].set_data_array(np.ascontiguousarray(img), list(self.sizes[k]))


def find_link_prim(stage, name):
    """가져온 articulation 의 링크(RigidBodyAPI) prim — 이름으로."""
    from pxr import Usd, UsdPhysics
    for p in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()):
        if p.GetName() == name and p.HasAPI(UsdPhysics.RigidBodyAPI):
            return p
    raise RuntimeError(f'링크 {name} 를 못 찾았다')


class TrackPads:
    """좌우 궤도 접지판(excavator_core.travel.track_pads) — 하부(base_link)에 고정 관절로 붙인 링크 둘(보이지 않음): 궤도
    바닥판 + 앞뒤 1/4 원 끝 조각(궤도 옆모습 아래 절반을 REAL_TRACK_PAD_DROP_M 만큼 키운 것)이라 차체가 숙거나 기울어도
    지면엔 접지판만 닿는다. 궤도마다 PhysX 표면 속도(PhysxSurfaceVelocityAPI, world 수평). **world.reset() 전에** 만든다.
    질량·1 차 모멘트·관성은 하부에서 빼 기계 전체를 그대로 둔다(travel.split_pad_mass). 값은 바뀔 때만 USD 에 쓴다."""

    def __init__(self, stage, link='base_link'):
        from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics
        from _bootstrap import _read_mass, _write_mass            # 주축 변환 = core mass_props.principal (Shepperd)
        from excavator_core.travel import split_pad_mass, track_pads
        self.Gf = Gf
        base = find_link_prim(stage, link)
        parent = base.GetParent()
        M_base = UsdGeom.Xformable(base).GetLocalTransformation()
        pads = track_pads()
        props = _read_mass(base)
        if not props[0] or not np.trace(props[2]) > 0:
            raise RuntimeError(f'{link} 의 질량·관성 속성을 못 읽었다 — 접지판 질량을 뺄 수 없다')
        m_b, c_b, I_b = split_pad_mass(*props, pads)
        _write_mass(base, m_b, c_b, I_b)
        self.mass_report = dict(base_mass_kg=(props[0], m_b), base_com_m=(props[1].tolist(), c_b.tolist()))
        self.attrs, self.paths, self.last = [], [], None
        for pad in pads:
            path = parent.GetPath().AppendChild(f'track_pad_{pad.name}')
            body = UsdGeom.Xform.Define(stage, path)
            body.AddTransformOp().Set(Gf.Matrix4d().SetTranslate(Gf.Vec3d(*map(float, pad.origin))) * M_base)
            UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
            _write_mass(body.GetPrim(), pad.mass, pad.slab_center, pad.inertia())
            slab = UsdGeom.Cube.Define(stage, path.AppendChild('slab'))     # 바닥판 (평지에서 받친다)
            slab.CreateSizeAttr(1.0)
            xf = UsdGeom.XformCommonAPI(slab)
            xf.SetTranslate(Gf.Vec3d(*map(float, pad.slab_center)))
            xf.SetScale(Gf.Vec3f(*map(float, pad.slab_size)))
            shapes = [slab]
            for k, pts in enumerate(pad.end_hulls()):        # 앞뒤 끝 1/4 원 조각 (숙거나 들릴 때)
                n = len(pts) // 2
                faces = [list(range(n)), list(range(2 * n - 1, n - 1, -1))] + [[i, (i + 1) % n, n + (i + 1) % n, n + i]
                                                                               for i in range(n)]
                mesh = UsdGeom.Mesh.Define(stage, path.AppendChild(f'end{k}'))
                mesh.CreatePointsAttr([Gf.Vec3f(*map(float, q)) for q in pts])
                mesh.CreateFaceVertexCountsAttr([len(f) for f in faces])
                mesh.CreateFaceVertexIndicesAttr([i for f in faces for i in f])
                UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr('convexHull')
                shapes.append(mesh)
            for sh in shapes:
                UsdPhysics.CollisionAPI.Apply(sh.GetPrim())
                UsdGeom.Imageable(sh.GetPrim()).MakeInvisible()
            joint = UsdPhysics.FixedJoint.Define(stage, parent.GetPath().AppendChild(f'track_pad_{pad.name}_joint'))
            joint.CreateBody0Rel().SetTargets([base.GetPath()])
            joint.CreateBody1Rel().SetTargets([path])
            joint.CreateLocalPos0Attr(Gf.Vec3f(*map(float, pad.origin)))
            joint.CreateLocalRot0Attr(Gf.Quatf(1, 0, 0, 0))
            joint.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0))
            joint.CreateLocalRot1Attr(Gf.Quatf(1, 0, 0, 0))
            sv = PhysxSchema.PhysxSurfaceVelocityAPI.Apply(body.GetPrim())
            sv.CreateSurfaceVelocityEnabledAttr(True)
            sv.CreateSurfaceVelocityLocalSpaceAttr(True)           # 로컬로 주되 값은 world 수평 방향을 로컬로 돌린 것 (set)
            sv.CreateSurfaceAngularVelocityAttr(Gf.Vec3f(0, 0, 0))
            self.attrs.append(sv.CreateSurfaceVelocityAttr(Gf.Vec3f(0, 0, 0)))
            self.paths.append(str(path))

    def set(self, lin, R_base=None):
        """lin [2, 3] world m/s — TrackDrive.surface_velocities(R_base). 접지판 로컬(= base_link 축)로 돌려 쓴다."""
        lin = np.asarray(lin, float)
        if R_base is not None:
            lin = lin @ np.asarray(R_base, float)          # (Rᵀ v)ᵀ = vᵀ R
        key = tuple(np.round(lin.ravel(), 6))
        if key == self.last:
            return
        self.last = key
        for a, v in zip(self.attrs, np.asarray(lin, float)):
            a.Set(self.Gf.Vec3f(*map(float, v)))


class CameraFollow:
    """뷰포트 카메라를 차체 이동만큼 평행 이동 (사용자가 돌려 놓은 시점은 그대로)."""

    # 카메라 prim 의 xformOp:translate 를 직접 고치면 뷰포트 카메라 조작기가 덮어써 안 움직였다(11-20 GUI 캡처) →
    # set_camera_view 와 같은 ViewportCameraState 로 위치·목표점을 같이 옮긴다.

    def __init__(self, stage):
        self.state = None
        try:
            from omni.kit.viewport.utility import get_active_viewport
            from omni.kit.viewport.utility.camera_state import ViewportCameraState
            from pxr import Gf
            vp = get_active_viewport()
            self.Gf, self.state = Gf, ViewportCameraState(str(vp.camera_path), vp)
        except Exception as exc:
            print('  카메라 따라가기 끔: ' + repr(exc))

    def shift(self, d):
        if self.state is None or not np.any(d):
            return
        try:
            dv = self.Gf.Vec3d(*map(float, d))
            # With rotate=False the local centre of interest stays fixed.
            # One translation preserves the user's view and moves both
            # eye and target without two temporary reorientations.
            self.state.set_position_world(self.state.position_world + dv, False)
        except Exception as exc:
            print('  카메라 따라가기 끔: ' + repr(exc))
            self.state = None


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
            if t >= a and i not in self._fired:
                self._fired.add(i)
                self.pending.extend(key for key in k.split('+') if key in CMD)


def set_worksite_drives(stage):
    """Apply the same measured arm limits and per-axis gains to each imported model."""
    from _bootstrap import set_arm_drive_gains
    from excavator_core import hydraulics as H
    for j, name in enumerate(I.JOINT_NAMES):
        count = set_arm_drive_gains(stage, H.WORKSITE_STIFFNESS[j], H.WORKSITE_DAMPING[j],
                                    H.WORKSITE_TORQUE[j], I.REAL_JOINT_MAX_VELOCITY[name],
                                    joint_suffixes=(name + '_joint',), joint_limits=False, verbose=False)
        if count != 1:
            raise RuntimeError(f"expected one {name} drive on the source machine, found {count}")


def run(args, app, report):
    from contextlib import nullcontext
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics
    from _bootstrap import (_try, add_dome_light, import_urdf_stage, load_api, set_arm_drive_gains,
                            set_arm_joint_limits, set_ground_friction)
    from excavator_core import hydraulics as H, real_shape as RS
    from excavator_core.base_state import LiftTracker, track_state
    free = args.stance == 'ground'
    stage, usd = import_urdf_stage(app, ROOT / 'assets/urdf_real/excavator_real.urdf', report['_tmp'], 'real_teleop',
                                   fix_base=not free, self_collision=True)
    print(f'  가져온 USD: {usd}  (stance {args.stance})')
    root = stage.GetDefaultPrim()
    earthwork = args.site in ('cut', 'trench')
    can_drive = free and (earthwork or args.site == 'none')
    flat_drive = free and args.site == 'none'
    detailed = earthwork and not args.headless
    visual_changes = Sdf.ChangeBlock if detailed else nullcontext
    pad_drop = I.REAL_TRACK_PAD_DROP_M if flat_drive else 0.
    if free:                                            # 궤도 바닥(접지판)이 지면에 막 닿게 (겹치면 튀어 오른다)
        UsdGeom.XformCommonAPI(root).SetTranslate(Gf.Vec3d(0, 0, 0.002 + pad_drop))
    art = next(p for p in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies())
               if p.HasAPI(UsdPhysics.ArticulationRootAPI))
    tracks = TrackPads(stage) if flat_drive else None   # 궤도 접지판 + 표면 속도 (이동 모드)
    tau_max = np.array([I.REAL_JOINT_MAX_TORQUE[n] for n in I.JOINT_NAMES])
    vel_max = np.array([I.REAL_JOINT_MAX_VELOCITY[n] for n in I.JOINT_NAMES])
    if earthwork:
        tau_max = H.WORKSITE_TORQUE.copy()
        set_worksite_drives(stage)
    else:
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
        if earthwork:
            from pxr import PhysxSchema
            from soil_grid.solver import WorksiteSoil, make_site
            # At 60 Hz TGS spent part of the boom velocity limit on a
            # gravity bias even at rest. PGS tracks the measured rates with
            # the original joint limits and the same single physics step.
            scene = next(p for p in stage.Traverse() if p.IsA(UsdPhysics.Scene))
            PhysxSchema.PhysxSceneAPI.Apply(scene).CreateSolverTypeAttr('PGS')
            site = make_site(args.site)
        else:
            site = SH.load_heightmap_site(args.heightmap)
        soil_scene = HeightSoilScene(stage, site, friction=I.BASE_PAD_FRICTION, detail=detailed)
        print(f'  흙 작업장 {args.site}: 높이맵 {site.field.shape} × {site.field.res * 100:.0f} cm, 단단한 바닥 z '
              f'{site.rigid_floor_z:+.2f} m (pad {site.pad}), 마찰 μ {I.BASE_PAD_FRICTION} — 콜라이더 {soil_scene.n_colliders} 개')
    add_dome_light(stage, intensity=2000.0, verbose=False)
    robot = world.scene.add(api['Articulation'](prim_path=str(art.GetPath()), name='excavator_real'))
    world.reset()
    names = list(robot.dof_names)
    arm = [names.index(f'{n}_joint') for n in I.JOINT_NAMES]
    view = robot._articulation_view                     # 예전 BaseReader 처럼 PhysX 링크 자세를 직접 읽는다
    pv, ib = view._physics_view, view.get_body_index('base_link')
    if tracks is not None:
        bodies = list(view.body_names)
        in_art = all(f'track_pad_{n}' in bodies for n in ('left', 'right'))
        print(f'  궤도 접지판 {tracks.paths} — articulation 링크 {"예" if in_art else "아님 (따로 된 강체 + 고정 관절)"}'
              f' · 하부 질량 {tracks.mass_report["base_mass_kg"][0]:.3f} → {tracks.mass_report["base_mass_kg"][1]:.3f} kg,'
              f' 질량중심 {np.round(tracks.mass_report["base_com_m"][0], 4)} → {np.round(tracks.mass_report["base_com_m"][1], 4)}',
              flush=True)
    if free:
        pose0 = robot.get_world_pose()
    from real_visuals import HydCylinders, apply_pc490_appearance, link_poses_from_view, polish_materials
    read_links = link_poses_from_view(robot)
    jacket = crawler = None
    if detailed:
        bodies = [find_link_prim(stage, link) for link in RS.LINKS]
        jacket = apply_pc490_appearance(stage, Path(usd).parent, bodies)
        if can_drive:
            from crawler_visuals import CrawlerVisuals
            crawler = CrawlerVisuals(find_link_prim(stage, "base_link"))
    elif not earthwork:
        print(f'  재질 손질: {polish_materials(stage)} 개 (거칠기·금속감)')
    # The scripted soil run needs the original link transforms only.
    cylinders = HydCylinders(stage, jacket=jacket) if detailed or not args.headless else None
    if not args.headless:
        sc, _ = _try([('isaacsim.core.utils.viewports', 'set_camera_view')])
        eye, target = VIEWS[args.view or ('iso' if args.site == 'none' else 'work')]
        sc(eye=np.array(eye), target=np.array(target))
    Action = api['ArticulationAction']
    lo = np.array([I.REAL_JOINT_LIMITS[n][0] for n in I.JOINT_NAMES])
    hi = np.array([I.REAL_JOINT_LIMITS[n][1] for n in I.JOINT_NAMES])
    full = np.zeros(len(names))

    def apply_target(rates=None):
        speed_target = None
        if earthwork:
            speed_target = np.zeros_like(full)
            if rates is not None:
                speed_target[arm] = rates
        robot.apply_action(Action(joint_positions=full.copy(), joint_velocities=speed_target))

    def set_pose(q):
        full[arm] = q
        if free:
            robot.set_world_pose(position=pose0[0], orientation=pose0[1])
            robot.set_linear_velocity(np.zeros(3))
            robot.set_angular_velocity(np.zeros(3))
        robot.set_joint_positions(full)
        robot.set_joint_velocities(np.zeros_like(full))
        apply_target()

    def base_pose():
        tf = np.asarray(pv.get_link_transforms()).reshape(-1, pv.max_links, 7)[0]
        return tf[ib, :3].astype(float), S.quat_xyzw_to_matrix(tf[ib, 3:])

    soil = terrain_tracks = soil_detail = prints = None
    if site is not None:
        from excavator_core import kinematics as K
        from soil_height_scene import BucketLoadVisual, BucketWrench
        params = SH.SoilParams.from_name(args.material)
        soil = WorksiteSoil(site, params) if earthwork else SH.BucketSoil(site, params)
        wrench = BucketWrench(robot)
        load_vis = None
        if detailed:
            from soil_render import BucketFill, ShoePrints, SoilDetail
            load_vis = BucketFill(stage, soil.b, find_link_prim(stage, "bucket"))
            soil_detail = SoilDetail(stage, site, soil.packets)
            if crawler is not None:
                prints = ShoePrints(stage, site.field, crawler)
            soil_scene.detail.material = soil.p.name
            soil_scene.update(force=True)
            soil_detail.update()
        elif not args.headless:
            load_vis = BucketLoadVisual(stage, soil.b, find_link_prim(stage, "bucket"))
        if earthwork and free:
            from soil_grid.tracks import TrackContact
            terrain_tracks = TrackContact(soil.batch)

    previous_base = None

    def terrain_input(poses, belts):
        nonlocal previous_base
        # Tensor link velocities can include the articulation solver's bias
        # even at rest. Differentiate the measured COM and attitude instead.
        base = base_pose()
        p, R = base
        com = p + R @ terrain_tracks.tr.com.numpy()[0]
        vel = np.zeros(6)
        prior = vel
        if previous_base is not None:
            old_com, old_R, prior = previous_base
            vel[:3] = (com - old_com) * I.PHYSICS_HZ
            D = R @ old_R.T
            vel[3:] = (D[[2, 0, 1], [1, 2, 0]] - D[[1, 2, 0], [2, 0, 1]]) * (.5 * I.PHYSICS_HZ)
        measured = 0.5 * (vel + prior)
        # With the damped slew drive, feeding a lagged yaw rate back
        # into track shear can excite a turn when the bucket is wedged.
        measured[5] = vel[5]
        previous_base = (com, R, vel)
        terrain_tracks.update(base, poses, measured, belts)
        return base[0], *terrain_tracks.host[5:7], poses['cab'][1], *terrain_tracks.host[8:10]

    set_pose(Q0)
    for _ in range(int(I.PHYSICS_HZ)):                  # 1 s 가라앉히기
        if terrain_tracks is not None:
            poses = read_links()
            support = terrain_input(poses, np.zeros(2))
            rb, pb = poses['bucket']
            load = soil.step(rb, pb, np.zeros(3), 1 / I.PHYSICS_HZ)
            wrench.apply(pb, load.wrenches(), support)
        world.step(render=False)
        if not args.headless:
            cylinders.update(read_links())
            world.render()
    p0 = base_pose()[0] if free else None
    swing = args.swing
    if earthwork:
        valves = H.WorksiteValves(Q0, swing=swing)
    else:
        valves = H.MeasuredValves(Q0, swing=swing, stall_torque=I.TELEOP_STALL_FRACTION * tau_max, lo=lo, hi=hi,
                                  stiffness=I.REAL_DRIVE_STIFFNESS)
    if soil is not None:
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
    from excavator_core.travel import TrackDrive
    drive, driving = TrackDrive(), False
    follow = None if args.headless or not can_drive else CameraFollow(stage)
    cam_ref = p0.copy() if follow else None
    p_start = p0.copy() if free else None
    title0 = '실기 모형 (1:14.5) 수동 조종' + (f' — {SITE_KO[args.site]}' if args.site != 'none' else '')
    latched = set()                                     # 모드를 바꿀 때 누르고 있던 키 (놓을 때까지 무시)
    pending = []
    keys = Keys(args.keys, pending, args.headless)
    panel = None if args.headless else make_panel(pending, args.site, can_drive)
    from excavator_core.guidance import GuidanceMonitor, png_bytes
    guide, monitor, guide_r = GuidanceMonitor(site), None, None     # 작업 모니터 (목표면 vs 지금 흙·날끝)
    if args.monitor and not args.headless:
        try:
            monitor = MonitorWindow(guide)
        except Exception as exc:
            print('  작업 모니터 창 생성 실패(무시): ' + repr(exc))
    corners = RS.track_contact_points() - np.array([0., 0., pad_drop])   # 접지판이 있으면 그 바닥
    lifts = LiftTracker()
    hud = dict(max_slide_m=0., max_effort_frac=np.zeros(4), max_track_err=np.zeros(4), travel_m=0.,
               max_travel_tilt_deg=0., max_drive_slide_m=0.)
    trace, step, t_wall0 = [], 0, time.perf_counter()
    shot_dir = Path(args.out) if args.out else ROOT / 'runs/teleop_real'
    tgt = Q0.copy()
    print('\n  조작: Q/E boom  W/S stick  D/A bucket  U/O cab  SPACE 정지  B 리셋  P 캡처'
          + ('  TAB 이동 모드' if can_drive else ''), flush=True)
    # 실시간 맞추기 (GUI 기본): 물리는 늘 1/60 s 씩, 그리기는 시뮬이 벽시계를 따라잡았을 때만(최소 RT_MAX_SKIP+1 step 에 한 번).
    # 물리 매 step 그리면 화면 속도(≈ 28 fps)에 묶여 시뮬 시간이 실시간의 0.46 배로 흘렀다(11-18 v6 실측). 앞서면 기다린다.
    realtime = not (args.headless or args.no_realtime)
    RT_MAX_SKIP = 3
    rt = dict(base=None, n0=0, skipped=0, renders=0)
    # 시간 배율 (sim 초 / 벽시계 초): 1 보다 작으면 벽시계로 한 step 에 1/(60·speed) s 를 쓴다 — 물리 step 자체는 그대로.
    speed = float(np.clip(args.speed, min(I.REAL_TELEOP_SPEEDS), 1.0))
    if speed != args.speed:
        print(f'  --speed {args.speed:g} → {speed:g} ({min(I.REAL_TELEOP_SPEEDS):g} ~ 1 로 자름)', flush=True)
    if not realtime and speed != 1.0:
        print('  ⚠ --speed 는 GUI 실시간 맞추기에서만 먹는다 (--headless·--no-realtime 은 최대한 빨리 돈다)', flush=True)
    elif speed != 1.0:
        print(f'  ⏱ 시간 배율 {speed:g}× (sim / 벽시계, [ ] 키로 바꿈)', flush=True)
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
                drive.reset()
                if crawler is not None:
                    crawler.distance[:] = 0.
                driving = False
                latched = {k for k in SHARED_KEYS if keys.down(k, t)}
                if earthwork:
                    soil.teleport()
                    previous_base = None
                    if terrain_tracks is not None:
                        terrain_tracks.tr.omega.zero_()
                    tau_soil[:] = 0.
                if tracks is not None:
                    tracks.set(np.zeros((2, 3)))
                if free:                                # 리셋은 시작 위치로 — 밀림 기준점·카메라도 같이
                    p0 = p_start.copy()
                    if follow:
                        follow.shift(p0 - cam_ref)
                        cam_ref = p0.copy()
                print('\n  ↺ 자세·차체 리셋', flush=True)
            elif c == 'TAB':
                if not can_drive:
                    print('\n  이동 모드는 --stance ground 및 --site cut, trench, none에서 사용합니다.', flush=True)
                else:
                    driving = not driving
                    # 모드를 바꿀 때 밸브의 지연·1 차 지연·스풀·앞섬을 비우고 지금 목표에서 멈춘다 — 안 비우면 이동 모드에서도
                    # 팔이 남은 유량만큼 더 움직였다(검토 11-20: 버킷 5.5°·선회 10.5° 더). 누르고 있던 키는 놓을 때까지 무시
                    # (W/S/A/D 는 두 모드에서 뜻이 다르다).
                    tgt = valves.reset(tgt)
                    latched = {k for k in SHARED_KEYS if keys.down(k, t)}
                    tip = 'W/S 왼쪽 궤도 · I/K 오른쪽 궤도' if earthwork else 'W/S 앞뒤 · A/D 선회'
                    print('\n  ⇄ ' + (f'이동 모드  {tip} · SHIFT 빠르게 (팔 정지)' if driving
                                      else '작업 모드  팔 조작'), flush=True)
            elif c in ('LEFT_BRACKET', 'RIGHT_BRACKET'):
                speed = step_speed(speed, -1 if c == 'LEFT_BRACKET' else +1)
                rt['base'] = None                       # 벽시계 기준을 지금 step 에서 다시 잡는다
                print(f'\n  ⏱ 시간 배율 {speed:g}× (sim / 벽시계)'
                      + ('' if realtime else ' — 실시간 맞추기가 꺼져 있어 안 먹는다'), flush=True)
            elif c == 'R' and soil is not None:
                soil.reset()
                if prints is not None:
                    prints.clear()
                tau_soil[:] = 0.
                inv0 = soil.invariant()
                soil_scene.update(force=True)
                print('\n  ↺ 흙 처음대로', flush=True)
            elif c == 'T' and soil is not None and site.box is not None:   # 트럭 교대: 실린 흙을 싣고 가고 빈 적재함
                v = soil.swap_truck() if earthwork else site.box.swap()
                print(f'\n  🚚 트럭 교대 — {v * 1e3:.1f} L 실어 보냄 (누적 {site.box.trucks} 대 · '
                      f'{site.box.shipped_m3 * 1e3:.1f} L)' if v > 0 else '\n  덤프 상자가 비어 있다 — 트럭 교대 안 함',
                      flush=True)
            elif c in MATERIAL_KEYS and soil is not None:
                soil.set_params(SH.SoilParams.from_name(MATERIAL_KEYS[c]))
                if detailed:
                    soil_scene.detail.material = soil.p.name
                    soil_scene.update(force=True)
                print(f'\n  흙 재료 → {MATERIAL_KO[soil.p.name]} (자립고 {soil.p.stand_height:.2f} m, 안식각 '
                      f'{soil.p.repose_deg:.0f}°)', flush=True)
            elif c == 'P':
                shot_dir.mkdir(parents=True, exist_ok=True)
                path = shot_dir / f"teleop_real_{time.strftime('%Y%m%d_%H%M%S')}_{step}.png"
                try:
                    from omni.kit.viewport.utility import capture_viewport_to_file, get_active_viewport
                    capture_viewport_to_file(get_active_viewport(), str(path))
                    print(f'\n  📷 {path}', flush=True)
                    if guide_r is not None:                 # 작업 모니터 그림도 같이
                        mpath = path.with_name(path.stem + '_monitor.png')
                        mpath.write_bytes(png_bytes(guide.sheet(guide.render(guide_r))))
                        print(f'  📷 {mpath}', flush=True)
                except Exception as exc:
                    print('\n  스크린샷 실패: ' + repr(exc), flush=True)
        q_now = np.asarray(robot.get_joint_positions()).ravel()[arm]
        latched = {k for k in latched if keys.down(k, t)}

        def held(k):
            return keys.down(k, t) and k not in latched
        lever = np.zeros(4)
        fwd = turn = left = right = 0.
        fast = False
        if driving and not keys.down('SPACE', t):
            if earthwork:
                left, right = track_keys(held)
            else:
                fwd = float(held('W') - held('S'))
                turn = float(held('A') - held('D'))
            fast = keys.down('LEFT_SHIFT', t) or keys.down('RIGHT_SHIFT', t)
        elif not driving and not keys.down('SPACE', t):
            lever = np.array([held('Q') - held('E'), held('W') - held('S'), held('D') - held('A'),
                              (held('U') - held('O')) if swing else 0], float)
        tgt = valves.step(lever, q_now, tau_soil if soil is not None else None)
        anchor = False
        if terrain_tracks is not None:
            was_moving = drive.moving
            drive.step_tracks(left, right, fast, 1 / I.PHYSICS_HZ)
            if crawler is not None:
                crawler.advance(drive.v, 1 / I.PHYSICS_HZ)
            anchor = was_moving and not drive.moving
        elif tracks is not None:                         # 키를 놓거나 모드를 바꿔도 램프로 선다
            was_moving = drive.moving
            drive.step(fwd, turn, fast, 1 / I.PHYSICS_HZ)
            if drive.moving:
                R_now = base_pose()[1]
                tracks.set(drive.surface_velocities(R_now), R_now)
            else:
                tracks.set(np.zeros((2, 3)))
            anchor = was_moving and not drive.moving    # 궤도가 선 그 step — 밀림 기준점을 여기서 다시 잡는다
        full[arm] = tgt
        apply_target(valves.velocity if earthwork else None)
        links = read_links()
        if soil is not None:                            # 흙: 실측 버킷 자세로 깎고, 명령한 날끝 속도로 저항 방향
            g = soil_geom()
            v_cmd = cmd_tip_velocity(q_now, g)
            Rb, pb = links['bucket']
            support = None
            if terrain_tracks is not None:
                support = terrain_input(links, drive.v)
            contact = soil.step(Rb, pb, v_cmd, 1 / I.PHYSICS_HZ)
            if prints is not None and drive.moving:
                pos, rot = terrain_tracks.host[:2]
                prints.stamp(pos[0], rot[0], drive.v, crawler.distance, terrain_tracks.host[7], 1 / I.PHYSICS_HZ)
            if not earthwork:
                soil.relax()
            # No lever-arm products for zero loads while running empty.
            loads = [(point, force) for point, force in contact.wrenches() if np.any(force)]
            wrench.apply(pb, loads, support)
            if loads:
                tau_soil = SH.joint_torques(q_now, g, loads)
            else:
                tau_soil.fill(0.)
            if support is not None:
                tau_soil[3] += np.dot(terrain_tracks.host[1][0, :, 2], support[5])
            soil_hud['max_force_n'] = max(soil_hud['max_force_n'], float(np.linalg.norm(contact.cut_force)))
            soil_hud['max_depth_m'] = max(soil_hud['max_depth_m'], contact.depth_m)
            soil_hud['max_load_kg'] = max(soil_hud['max_load_kg'], soil.load_mass)
            soil_hud['max_tau_frac'] = np.maximum(soil_hud['max_tau_frac'], np.abs(tau_soil) / tau_max)
        render = not args.headless
        if realtime:
            dt_wall = 1 / (I.PHYSICS_HZ * speed)       # 물리 한 step 이 차지할 벽시계 시간
            now = time.perf_counter()
            if rt['base'] is None:
                rt['base'], rt['n0'] = now, step
            lag = (now - rt['base']) - (step + 1 - rt['n0']) * dt_wall   # > 0 = 시뮬이 벽시계보다 늦다
            if lag < 0:
                time.sleep(-lag)                       # 앞서면 기다린다 (배율보다 빨라지지 않게)
            render = lag < dt_wall or rt['skipped'] >= RT_MAX_SKIP
            if render and lag > 0.25:                   # 너무 뒤처지면(창 끌기 등) 따라잡지 않고 기준을 옮긴다
                rt['base'] += lag
            rt['skipped'] = 0 if render else rt['skipped'] + 1
            rt['renders'] += render
        # Integrate once also on a display frame. Read back the same pose
        # that the renderer will use for the bucket, cylinders and hoses.
        world.step(render=False)
        if render:
            visible = read_links()
            with visual_changes():
                cylinders.update(visible)
                if crawler is not None:
                    crawler.update()
                if soil_scene is not None:
                    soil_scene.update()
                    load_vis.update(visible['bucket'][0], soil.load)
                    if soil_detail is not None:
                        soil_detail.update()
                    if prints is not None:
                        prints.draw()
            if follow is not None and (driving or drive.moving):
                pb_now = base_pose()[0]
                follow.shift(pb_now - cam_ref)
                cam_ref = pb_now
            world.render()
        step += 1
        if anchor:
            p0 = np.r_[base_pose()[0][:2], p0[2]]
        eff = np.abs(np.asarray(robot.get_measured_joint_efforts()).ravel()[arm])
        hud['max_effort_frac'] = np.maximum(hud['max_effort_frac'], eff / tau_max)
        if step % I.ACTION_REPEAT == 0:                 # 10 Hz 지표
            st, slide = None, 0.
            p, R = base_pose()
            if free:
                surface, width = 0., I.REAL_TRACK_SHOE_WIDTH_M
                if terrain_tracks is not None:
                    surface, width = shoe_support(guide, p, R, corners), 0.
                st = track_state(p, R, corners, surface, p0[2], I.REAL_TRACK_LIFT_EPS_M, width)
                if drive.moving:                        # 주행 중엔 '밀림' 기준점을 차체와 같이 옮긴다 (선 뒤부터 다시 잰다)
                    hud['max_travel_tilt_deg'] = max(hud['max_travel_tilt_deg'], st.tilt_deg)
                    p0 = np.array([p[0], p[1], p0[2]])
                slide = float(np.linalg.norm(p[:2] - p0[:2]))
                hud['max_slide_m'] = max(hud['max_slide_m'], slide)
                hud['travel_m'] = float(np.linalg.norm(p[:2] - p_start[:2]))
                yaw_deg = float(np.degrees(np.arctan2(R[1, 0], R[0, 0])))
                msg = lifts.update(st, t)
                if msg:
                    print('\n  ' + msg, flush=True)
            # Read the tip and the moving base at the same physics time.
            guide_r = guide.read(p, R, read_links())
            save_monitor = bool(args.out) and step % int(2 * I.PHYSICS_HZ) == 0
            draw = save_monitor or (monitor is not None and step % (2 * I.ACTION_REPEAT) == 0)   # 그림 5 Hz · 글 10 Hz
            if monitor is not None or save_monitor:
                imgs = guide.render(guide_r) if draw else None      # 그림 ≈ 10 ms (core numpy)
                if monitor is not None:
                    if not monitor.docked:
                        monitor.dock()
                    monitor.update(guide_r, imgs)
                if save_monitor:
                    (Path(args.out) / f'monitor_{t:06.1f}s.png').write_bytes(png_bytes(guide.sheet(imgs)))
            soil_txt, soil_rec = '', {}
            if soil is not None:
                prog = site.progress()
                c = soil.last
                soil_rec = dict(soil_depth_m=c.depth_m, soil_force_n=np.round(c.cut_force, 2).tolist(),
                                soil_load_kg=soil.load_mass, soil_tau=np.round(tau_soil, 2).tolist(),
                                soil_pushed_m3=soil.totals['pushed_m3'], soil_hmax_m=float(site.field.h.max()),
                                **{k: v for k, v in prog.items() if k in ('mean_depth_m', 'done', 'pile_m3', 'box_m3')})
                soil_txt = (f"\n\n흙 {MATERIAL_KO[soil.p.name]}  안식각 {soil.p.repose_deg:.0f}° · 자립고 "
                            f"{soil.p.stand_height:.2f} m · L {soil.p.swell:.2f}\n"
                            f"절삭 깊이 {c.depth_m * 100:.1f} cm  저항 {np.linalg.norm(c.cut_force):.0f} N"
                            f" (최대 {soil_hud['max_force_n']:.0f})\n"
                            f"흙 토크/한계  {np.array2string(np.abs(tau_soil[:3]) / tau_max[:3], precision=2)}\n"
                            f"버킷 {soil.load * 1e3:.2f} L / 평적 {soil.b.capacity * 1e3:.2f} · 고봉 {soil.heaped_capacity * 1e3:.2f} L"
                            f"  ({soil.load_mass:.2f} kg)\n"
                            f"깎음 {(soil.totals['cut_bank_m3'] + soil.totals['cut_loose_m3']) * 1e3:.1f} L · "
                            f"쏟음 {soil.totals['spilled_m3'] * 1e3:.1f} L · 밀림 {soil.totals['pushed_m3'] * 1e3:.1f} L\n"
                            + (f"터파기 평균 깊이 {prog['mean_depth_m'] * 100:.1f} / {site.target[2] * 100:.0f} cm  "
                               f"(최소 {prog['min_depth_m'] * 100:.1f}) · {prog['done'] * 100:.0f} %"
                               + (f"\n목표보다 깊게 판 흙 {prog['overdig_target_m3'] * 1e3:.2f} L"
                                  if prog['overdig_target_m3'] > 1e-6 else '')
                               if site.kind == 'trench' else
                               f"더미 남은 부피 {prog['pile_m3'] * 1e3:.1f} / {prog['pile0_m3'] * 1e3:.1f} L")
                            + (f"\n덤프 상자 {prog['box_m3'] * 1e3:.1f} / {prog['box_capacity_m3'] * 1e3:.1f} L"
                               f" (넘침 {prog['box_overflow_m3'] * 1e3:.1f} L)\n보낸 트럭 {prog['trucks']} 대 · "
                               f"{prog['shipped_m3'] * 1e3:.1f} L  (T = 트럭 교대)" if 'box_m3' in prog else ''))
            if args.out:
                trace.append(dict(t=t, q=q_now.tolist(), tgt=tgt.tolist(), lever=lever.tolist(), u=valves.u.tolist(),
                                  driving=driving, track_v=drive.v.tolist(),
                                  **({} if not free else dict(base_xy=p[:2].tolist(), base_z=float(p[2]), yaw_deg=yaw_deg)),
                                  **({} if terrain_tracks is None else dict(track_normal_n=terrain_tracks.host[7].tolist())),
                                  **({} if not earthwork else dict(airborne_m3=soil.airborne)),
                                  effort_frac=(eff / tau_max).tolist(), **soil_rec,
                                  guide_tip=np.round(guide_r.tip, 4).tolist(), guide_to_ref_m=guide_r.to_ref,
                                  guide_state=guide_r.state(),
                                  **({} if st is None else dict(tilt_deg=st.tilt_deg, pitch_deg=st.pitch_deg,
                                                                roll_deg=st.roll_deg, clearance_m=st.clearance_m.tolist(),
                                                                slide_m=slide))))
            if panel:
                drive_txt = ''
                if can_drive:
                    v_body, w_body = drive.body_twist()
                    drive_txt = (f"\n\n{'▶ 이동 모드 (TAB = 작업)' if driving else '작업 모드 (TAB = 이동)'}\n"
                                 f"궤도 좌/우 {drive.v[0] * 100:+.0f} / {drive.v[1] * 100:+.0f} cm/s  "
                                 f"(명령 {v_body * 100:+.0f} cm/s · {np.degrees(w_body):+.0f}°/s)\n"
                                 f"위치 ({p[0]:+.2f}, {p[1]:+.2f}) m · 하부 방향 {yaw_deg:+.0f}° · 시작점에서 "
                                 f"{hud['travel_m']:.2f} m")
                    if terrain_tracks is not None:
                        nl, nr = terrain_tracks.host[7]
                        drive_txt += f"\n궤도 접지 하중  왼쪽 {nl:.0f} N · 오른쪽 {nr:.0f} N"
                        if R[2, 2] < 0.:
                            drive_txt += "\n차체 전도 · B로 복귀"
                panel[0](f"관절 (deg)  {np.array2string(np.degrees(q_now[:3]), precision=1)}\n"
                         f"밸브 u  {np.array2string(valves.u, precision=2)}  (선회 {'사용' if swing else '잠금'})\n"
                         f"토크/한계  {np.array2string(eff / tau_max, precision=2)}\n"
                         f"릴리프·정지  {'예' if valves.stalled.any() else '-'}\n\n"
                         + ('하부 고정' if st is None else
                            f"{st.summary()}\n{lifts.panel_line()}\n밀림 {slide * 100:.1f} cm "
                            f"(최대 {hud['max_slide_m'] * 100:.1f} cm)")
                         + drive_txt + soil_txt + f"\n\nsim {t:.0f} s",
                         title0 + (' — 이동 모드' if driving else '')
                         + (f' — {speed:g}× 느리게' if realtime and speed < 1 else ''))
            if step % int(2 * I.PHYSICS_HZ) == 0:
                print(f"  t={t:5.1f}s q {np.round(q_now, 2)}  토크/한계 {np.round(eff / tau_max, 2)}"
                      + ('' if st is None else f"  기울기 {st.tilt_deg:.1f}° 들림 {max(0., st.clearance_m.max()) * 1000:.1f} mm"
                                               f" 밀림 {slide * 1000:.1f} mm")
                      + ('' if not drive.moving else f"  주행 xy ({p[0]:+.2f}, {p[1]:+.2f}) 방향 {yaw_deg:+.0f}°")
                      + ('' if soil is None else
                         f"  흙: 깊이 {soil.last.depth_m * 100:.1f} cm 저항 {np.linalg.norm(soil.last.cut_force):.0f} N"
                         f" 버킷 {soil.load * 1e3:.2f} L"
                         + (f" 터파기 {soil_rec['mean_depth_m'] * 100:.1f} cm ({soil_rec['done'] * 100:.0f} %)"
                            + (f" 상자 {soil_rec['box_m3'] * 1e3:.1f} L" if 'box_m3' in soil_rec else '')
                            if site.kind == 'trench' else f" 더미 {soil_rec['pile_m3'] * 1e3:.1f} L")), flush=True)
        if args.max_s and t >= args.max_s and t >= keys.script_end:
            break
    wall = time.perf_counter() - t_wall0
    if realtime:
        print(f'  실시간 비 {step / I.PHYSICS_HZ / max(wall, 1e-9):.2f} (sim/wall) · 화면 {rt["renders"] / max(wall, 1e-9):.0f} fps',
              flush=True)
    report.update(realtime=realtime, render_fps=rt['renders'] / max(wall, 1e-9) if realtime else None,
                  time_scale_final=speed if realtime else None)
    report.update(stance=args.stance, sim_s=step / I.PHYSICS_HZ, wall_s=wall, steps=step,
                  q_final=np.asarray(robot.get_joint_positions()).ravel()[arm].tolist(),
                  max_effort_frac=hud['max_effort_frac'].tolist(), max_slide_m=hud['max_slide_m'],
                  max_lift_m=lifts.max_lift_m, max_tilt_deg=lifts.max_tilt_deg, lift_events=lifts.events,
                  travel_m=hud['travel_m'], travel_odometer_m=drive.odometer_m,
                  max_travel_tilt_deg=hud['max_travel_tilt_deg'],
                  **({} if not free else dict(base_final_xy=base_pose()[0][:2].tolist(),
                                              base_final_yaw_deg=float(np.degrees(np.arctan2(*base_pose()[1][[1, 0], 0]))))),
                  finite=bool(np.isfinite(robot.get_joint_positions()).all()))
    if soil is not None:
        report.update(site=args.site, material=soil.p.name, soil_progress=site.progress(),
                      soil_totals=dict(soil.totals), soil_load_m3=soil.load, soil_heaped_m3=soil.heaped_capacity,
                      soil_ledger_drift_m3=soil.invariant() - inv0,
                      soil_max_force_n=soil_hud['max_force_n'], soil_max_depth_m=soil_hud['max_depth_m'],
                      soil_max_load_kg=soil_hud['max_load_kg'], soil_max_tau_frac=soil_hud['max_tau_frac'].tolist())
        if earthwork:
            report.update(soil_model="soil_grid", soil_airborne_m3=soil.airborne, soil_settling_m3=soil.settling,
                          max_imprint=float(site.field.imprint.max()))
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
