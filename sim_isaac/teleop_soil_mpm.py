"""
teleop_soil_mpm.py — **키보드로 굴착기를 조종해 MPM 흙(soil_mpm)을 직접 파 본다** (Isaac Sim GUI).

씬·결합은 smoke_soil_mpm.py 와 같다(SoilMPMScene: 실제 굴착기 + GPU MPM 흙 양방향 결합).
더미 world(4,−3), 드롭존 world(4,3). 시작 자세 = 스크립트 사이클의 접근 자세(더미 위).

조작 (collect_boulder_demo.py 와 같은 키)
  Q / E   boom 내림 / 올림           W / S   stick + / -
  D / A   bucket 말기 / 펴기          U / O   cab 좌 / 우 선회
  SPACE   누르는 동안 팔 정지
  B       흙 더미 리셋 + 팔 시작 자세로     C   스크립트 굴착 사이클 1 회 자동 재생 (다시 C = 중지)
  P       화면 캡처 → runs/teleop_soil_mpm/
  1 / 2 / 3   흙 재료 = 건조 / 중간(기본) / 축축 — 바꾸면 더미가 새 재료로 리셋된다 (패널 버튼도 같다)
  키가 안 먹으면 뷰포트를 한 번 클릭해 Isaac 창에 포커스를 준다.

관절 속도는 BB_RATE_MAX(ep_0044 실측 최대)까지. 키 → 관절 목표는 유압 밸브처럼 다룬다
(excavator_core.soil_mpm.TeleopValves, 상수는 interface.py 의 TELEOP_*):
  스풀      속도가 키를 0.3 s 남짓에 걸쳐 부드럽게 따라간다 (계단 속도는 팔을 6 Hz 로 울렸다)
  유압 정지  흙 반력을 거스르는 관절은 부하가 클수록 느려지다 구동 한계 × TELEOP_STALL_FRACTION 에서 멈춘다
             (없으면 버킷을 흙에 빠르게 찍을 때 붐이 4 m 튀었다)
  릴리프    드라이브가 한계에 닿으면 목표가 밀린 쪽으로 물러난다 / 키를 놓으면 그 자리를 지킨다
'Soil MPM Teleop' 패널: 버킷 흙·드롭존 흙(m³, kg), 버킷이 받는 흙 반력, 붐 관절 토크, 실시간 배율.

    C:\\isaacsim\\python.bat sim_isaac\\teleop_soil_mpm.py
    C:\\isaacsim\\python.bat sim_isaac\\teleop_soil_mpm.py --seed 3          # 다른 입자 배치
    C:\\isaacsim\\python.bat sim_isaac\\teleop_soil_mpm.py --render-every 3  # 더 가볍게(화면 20 Hz)
    C:\\isaacsim\\python.bat sim_isaac\\teleop_soil_mpm.py --stance pad     # 0.6 m 지지대 위 (base 1.435 m, 스크립트 기준선과 같은 높이)
    C:\\isaacsim\\python.bat sim_isaac\\teleop_soil_mpm.py --stance pinned  # base 고정 (들림 없음)
    C:\\isaacsim\\python.bat sim_isaac\\teleop_soil_mpm.py --material moist # 시작 흙 = 축축한 모래 (dry | default | moist)

기본은 지면에 바퀴로 선다(--stance ground, 실기처럼): 버킷을 흙·땅에 세게 누르거나 끌면 차체가 들리고 기운다.

검증용: `--keys "Q:1.0,W+D:1.5,C:0"` 은 가상 키(이름[+이름]:누르는 초)를 차례로 넣고, `--max-s` 뒤 종료하며
`--out` 에 summary.json 을 쓴다.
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

ARM_KEYS = ('Q', 'E', 'W', 'S', 'D', 'A', 'U', 'O', 'SPACE')
MATERIAL_KEYS = {'KEY_1': 'dry', 'KEY_2': 'default', 'KEY_3': 'moist'}   # 순서 = S.MATERIALS
CMD_KEYS = ('B', 'C', 'P') + tuple(MATERIAL_KEYS)


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--device', default=None)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--settle-s', type=float, default=1.0)
    p.add_argument('--render-every', type=int, default=2, help='물리 N step 마다 화면 갱신 (60/N Hz)')
    p.add_argument('--speed', type=float, default=1.0, help='관절 속도 배율 (BB_RATE_MAX 기준, ≤ 1 권장)')
    p.add_argument('--keys', default='', help='검증용 가상 키 순서 "이름:초,..."')
    p.add_argument('--max-s', type=float, default=0., help='검증용: sim 이 이 시간을 넘으면 종료 (0 = 무제한)')
    p.add_argument('--out', default=None, help='검증용: summary.json·스크린샷 폴더')
    p.add_argument('--material', choices=tuple(S.MATERIALS), default='default',
                   help='시작 흙: default = 건조·축축의 중간, dry = 건조 모래, moist = 축축한 모래. GUI 에선 1/2/3 키·패널 버튼')
    from _bootstrap import add_stance_arg
    add_stance_arg(p, I.BASE_STANCE_GUI)
    return p


def make_panel(pending, material):
    try:
        import omni.ui as ui
    except Exception as exc:
        print('  조작 패널 생성 실패(무시): ' + repr(exc))
        return None
    win = ui.Window('Soil MPM Teleop', width=360, height=680)
    try:                                               # 뷰포트를 가리지 않게 Property 칸에 붙인다
        win.deferred_dock_in('Property', ui.DockPolicy.CURRENT_WINDOW_IS_ACTIVE)
    except Exception:
        pass
    labels = {}
    with win.frame:
        with ui.VStack(spacing=6):
            labels['mode'] = ui.Label('수동 조종', height=26, style={'font_size': 20})
            labels['stats'] = ui.Label('', height=180, word_wrap=True)
            ui.Label('흙 재료 (누르면 더미가 새 재료로 리셋)', height=20)
            buttons = {}
            with ui.HStack(height=32, spacing=4):
                for key, name in MATERIAL_KEYS.items():
                    buttons[name] = ui.Button('', clicked_fn=lambda k=key: pending.append(k))
            labels['material'] = ui.Label('', height=20, word_wrap=True)
            ui.Button('B  흙 더미 리셋', height=32, clicked_fn=lambda: pending.append('B'))
            ui.Button('C  스크립트 사이클 재생 / 중지', height=32, clicked_fn=lambda: pending.append('C'))
            ui.Button('P  화면 캡처', height=28, clicked_fn=lambda: pending.append('P'))
            ui.Label('키를 누르고 있는 동안 관절이 움직인다\n(키가 안 먹으면 뷰포트를 한 번 클릭)\n\n'
                     'Q / E   boom 내림 / 올림\nW / S   stick + / -\nD / A   bucket 말기 / 펴기\n'
                     'U / O   cab 좌 / 우 선회\nSPACE   누르는 동안 팔 정지', word_wrap=True)

    def update(mode, stats, material=None):
        labels['mode'].text = mode
        labels['stats'].text = stats
        if material is not None:                       # 지금 재료 버튼에 ● 표시
            for key, name in MATERIAL_KEYS.items():
                buttons[name].text = ('● ' if name == material else '') + f'{key[-1]}  {S.MATERIAL_LABELS[name]}'
            labels['material'].text = S.material_summary(S.material_from_name(material))
    update('수동 조종', '', material)
    return update, win


class Keys:
    """실제 키보드(carb.input) + 검증용 가상 키 스크립트."""

    def __init__(self, script, pending):
        import carb.input
        import omni.appwindow
        self.ci = carb.input
        self.kbd = omni.appwindow.get_default_app_window().get_keyboard()
        self.inp = carb.input.acquire_input_interface()
        self.pending = pending
        self.sub = None
        try:
            self.sub = self.inp.subscribe_to_keyboard_events(self.kbd, self._on_key)
        except Exception as exc:
            print('  키 이벤트 구독 실패 → 폴링: ' + repr(exc))
        self.prev = {k: False for k in CMD_KEYS}
        self.script = []                              # [(key, t_start, t_end)]
        t = 0.
        for item in filter(None, (s.strip() for s in script.split(','))):
            name, dur = item.split(':')
            self.script.append((name.strip().upper(), t, t + float(dur)))
            t += float(dur)
        self.script_end = t
        self._fired = set()

    def _on_key(self, e, *_):
        if e.type == self.ci.KeyboardEventType.KEY_PRESS:
            for n in CMD_KEYS:
                if e.input == getattr(self.ci.KeyboardInput, n):
                    self.pending.append(n)
        return True

    def down(self, name, t):
        for k, a, b in self.script:
            if name in k.split('+') and a <= t < b:
                return True
        return self.inp.get_keyboard_value(self.kbd, getattr(self.ci.KeyboardInput, name)) > .5

    def poll_commands(self, t):
        for i, (k, a, _) in enumerate(self.script):   # 가상 단발 키: 구간 시작 때 한 번
            if k in CMD_KEYS and t >= a and i not in self._fired:
                self._fired.add(i)
                self.pending.append(k)
        if self.sub is None:
            for n in CMD_KEYS:
                now = self.down(n, t)
                if now and not self.prev[n]:
                    self.pending.append(n)
                self.prev[n] = now


def run(args, app, report):
    from soil_mpm_scene import SoilMPMScene
    from _bootstrap import stance_from_args
    scene = SoilMPMScene(app, headless=False, device=args.device, seed=args.seed, render_every=args.render_every,
                         stance=stance_from_args(args), material=S.material_from_name(args.material))
    material = args.material
    phases, Q = S.dig_cycle_plan(geom=scene.geom)
    q_start = Q[0]
    print(f'[TELEOP MPM] 흙 입자 {scene.soil.N} 개 ({scene.soil.N * scene.pvol:.2f} m³), '
          f'{S.MATERIAL_LABELS[material]} ({S.material_summary(scene.soil.material)}), 가라앉히는 중…', flush=True)
    scene.reset_soil(q_start, args.settle_s)
    for _ in range(30):
        scene.step(q_start)
    pending = []
    keys = Keys(args.keys, pending)
    panel = make_panel(pending, material)
    update_panel = panel[0] if panel else None
    tgt = scene.q().copy()
    valves = S.TeleopValves(tgt, rate_max=np.asarray(I.BB_RATE_MAX) * args.speed)
    auto = None                                        # 스크립트 사이클 재생 위치 (None = 수동)
    step, t_wall0, sim_t = 0, time.perf_counter(), 0.
    hud = dict(bucket_m3=0., drop_m3=0., peak_bucket_m3=0., fz_N=0., boom_Nm=0., rtf=0.)
    rtf_t, rtf_step = time.perf_counter(), 0
    trace = []
    shot_dir = Path(args.out) if args.out else ROOT / 'runs/teleop_soil_mpm'
    tau_soil = np.zeros(4)
    hud['stalled'] = np.zeros(4, bool)
    hud.update(max_lift_m=0., max_tilt_deg=0.)         # free base: 바퀴 최대 들림·최대 기울기
    from excavator_core.base_state import LiftTracker
    lifts = LiftTracker()
    print('\n  조작: Q/E boom  W/S stick  D/A bucket  U/O cab  SPACE 정지  B 리셋  C 자동 사이클  P 캡처  '
          '1/2/3 흙 건조/중간/축축', flush=True)
    switches = []                                      # 재료를 바꾼 기록 (검증용)
    while app.is_running():
        if not scene.world.is_playing():                # GUI 정지(■) 중엔 물리 뷰가 없다 — 화면만 갱신
            app.update()
            continue
        sim_t = step / I.PHYSICS_HZ
        keys.poll_commands(sim_t)
        cmds, pending[:] = list(pending), []
        for c in cmds:
            if c in MATERIAL_KEYS:                     # 재료 바꾸기 = 새 재료로 더미 리셋 (파던 흙의 응력은 옛 재료 것이라)
                material = MATERIAL_KEYS[c]
                scene.soil.set_material(S.material_from_name(material))
                switches.append(dict(t=sim_t, material=material))
                print(f'\n  ⛏ 흙 재료 → {S.MATERIAL_LABELS[material]} ({S.material_summary(scene.soil.material)})',
                      flush=True)
                c = 'B'
            if c == 'B':
                auto = None
                scene.reset_soil(q_start, args.settle_s)
                tgt = valves.reset(q_start)
                hud['peak_bucket_m3'] = 0.
                print('\n  ↺ 흙 더미 리셋', flush=True)
                if update_panel:
                    update_panel('수동 조종', '', material)
            elif c == 'P':
                shot_dir.mkdir(parents=True, exist_ok=True)
                path = shot_dir / f"teleop_{time.strftime('%Y%m%d_%H%M%S')}_{step}.png"
                try:
                    from omni.kit.viewport.utility import capture_viewport_to_file, get_active_viewport
                    capture_viewport_to_file(get_active_viewport(), str(path))
                    print(f'\n  📷 {path}', flush=True)
                except Exception as exc:
                    print('\n  스크린샷 실패: ' + repr(exc), flush=True)
            elif c == 'C':
                if auto is None:
                    auto = 0
                    # 사이클 첫 자세까지 순간이동하지 않고, 지금 자세에서 시작 자세로 부드럽게 이어 붙인다.
                    # cab 이 몇 바퀴 돌아 있어도 가까운 가지로 들어가고, 진입 속도는 관절 속도 한계 안 (S.cycle_entry)
                    run_Q = S.cycle_entry(tgt, Q, rate_max=np.asarray(I.BB_RATE_MAX) * args.speed)
                    print('\n  ▶ 스크립트 사이클 재생 (C = 중지)', flush=True)
                else:
                    auto = None
                    valves.reset(tgt)                  # 지금 목표에서 이어 간다 (실측으로 점프하면 MPM 버킷이 튄다)
                    print('\n  ■ 사이클 중지 → 수동', flush=True)
        q_now = scene.q()
        if auto is not None:
            tgt = run_Q[auto].copy()
            auto += 1
            if auto >= len(run_Q):
                auto = None
                valves.reset(tgt)
                print('\n  ■ 사이클 끝 → 수동', flush=True)
        else:
            lever = np.zeros(4)
            if not keys.down('SPACE', sim_t):          # SPACE = 모든 레버 중립
                lever = np.array([keys.down('Q', sim_t) - keys.down('E', sim_t),
                                  keys.down('W', sim_t) - keys.down('S', sim_t),
                                  keys.down('D', sim_t) - keys.down('A', sim_t),
                                  keys.down('U', sim_t) - keys.down('O', sim_t)], float)
            tgt = valves.step(lever, q_now, tau_soil)
            hud['stalled'] = valves.stalled
        rep = scene.step(tgt)
        tau_soil = scene.soil_joint_torques()
        step += 1
        if step % I.ACTION_REPEAT == 0:                # 10 Hz 지표
            piv, R = scene.bucket_pose()
            x = scene.soil.positions()[0]
            inb = S.in_bucket(x, piv, R)
            hud.update(bucket_m3=float(inb.sum() * scene.pvol),
                       drop_m3=float((S.in_drop_zone(x) & ~inb).sum() * scene.pvol),
                       fz_N=float(rep.force[0, 2]), boom_Nm=float(scene.efforts()[0]),
                       finite=bool(np.isfinite(x).all()))
            hud['peak_bucket_m3'] = max(hud['peak_bucket_m3'], hud['bucket_m3'])
            bst = scene.base
            if bst is not None:
                msg = lifts.update(bst, sim_t)
                hud.update(max_lift_m=lifts.max_lift_m, max_tilt_deg=lifts.max_tilt_deg, lift_events=lifts.events)
                if msg:
                    print('\n  ' + msg, flush=True)
            if args.out:
                trace.append(dict(t=sim_t, q=q_now.tolist(), tgt=tgt.tolist(), pivot=piv.tolist(),
                                  tip=(piv + R @ I.P_TIP_IN_BUCKET).tolist(), force_N=rep.force[0].tolist(),
                                  bucket_m3=hud['bucket_m3'], drop_m3=hud['drop_m3'], boom_Nm=hud['boom_Nm'],
                                  tau_soil=tau_soil.tolist(), stalled=hud['stalled'].tolist(),
                                  **({} if bst is None else dict(base=scene.geom.base_xyz.tolist(),
                                                                 tilt_deg=bst.tilt_deg,
                                                                 wheel_clearance_m=bst.clearance_m.tolist()))))
            if step % I.PHYSICS_HZ == 0:
                now = time.perf_counter()
                hud['rtf'] = (step - rtf_step) / I.PHYSICS_HZ / max(now - rtf_t, 1e-9)
                rtf_t, rtf_step = now, step
                print(f"  t={sim_t:6.1f}s 버킷 {hud['bucket_m3']:.3f} m³  드롭존 {hud['drop_m3']:.3f} m³  "
                      f"반력 Fz {hud['fz_N'] / 1e3:+6.2f} kN  붐 {hud['boom_Nm'] / 1e3:+6.1f} kN·m  "
                      f"×{hud['rtf']:.2f} 실시간", flush=True)
            rho = scene.soil.material.density
            if update_panel:
                update_panel('▶ 자동 사이클' if auto is not None else '수동 조종',
                             f"버킷 흙   {hud['bucket_m3']:.3f} m³  ({hud['bucket_m3'] * rho:.0f} kg)\n"
                             f"드롭존 흙 {hud['drop_m3']:.3f} m³  ({hud['drop_m3'] * rho:.0f} kg)\n"
                             f"흙 반력 Fz {hud['fz_N'] / 1e3:+.2f} kN\n"
                             f"붐 관절 토크 {hud['boom_Nm'] / 1e3:+.1f} kN·m\n"
                             f"실시간 ×{hud['rtf']:.2f}   sim {sim_t:.0f} s"
                             + ('' if bst is None else '\n' + bst.summary() + '\n' + lifts.panel_line()))
        if args.max_s and sim_t >= args.max_s and sim_t >= keys.script_end:
            break
    if panel:
        report.update(panel_docked=bool(getattr(panel[1], 'docked', False)),
                      panel_visible=bool(getattr(panel[1], 'visible', False)))
    report.update(stance=scene.stance, base_z=scene.base_z, material=material,
                  material_params=scene.soil.material.__dict__, material_switches=switches,
                  sim_s=sim_t, wall_s=time.perf_counter() - t_wall0, steps=step, particles=scene.soil.N,
                  q_final=scene.q().tolist(), **{k: v for k, v in hud.items() if k != 'stalled'})
    if args.out:
        (Path(args.out) / 'trace.json').write_text(json.dumps(trace), encoding='utf-8')
        try:
            from omni.kit.viewport.utility import capture_viewport_to_file, get_active_viewport
            capture_viewport_to_file(get_active_viewport(), str(Path(args.out) / 'teleop_end.png'))
            for _ in range(10):
                app.update()
        except Exception as exc:
            report['screenshot_error'] = repr(exc)
    report['status'] = 'passed' if hud.get('finite', True) else 'failed'


def main(argv=None):
    args = parser().parse_args(argv)
    report = dict(status='starting')
    if args.out:
        Path(args.out).mkdir(parents=True, exist_ok=True)
    import soil_mpm  # noqa: F401  (ASCII temp 를 Kit 보다 먼저)
    from isaacsim import SimulationApp
    from _bootstrap import korean_font_args
    app = SimulationApp({'headless': False, 'extra_args': korean_font_args()})
    code = 1
    try:
        run(args, app, report)
        code = 0 if report['status'] == 'passed' else 1
    except Exception as exc:
        report.update(status='failed', error=repr(exc), traceback=traceback.format_exc())
        traceback.print_exc()
    finally:
        if args.out:
            out = Path(args.out)
            out.mkdir(parents=True, exist_ok=True)
            (out / 'summary.json').write_text(json.dumps(report, indent=2, default=float), encoding='utf-8')
        print(json.dumps({k: v for k, v in report.items() if k != 'traceback'}, indent=2, default=float))
        app.close()
    return code


if __name__ == '__main__':
    sys.exit(main())
