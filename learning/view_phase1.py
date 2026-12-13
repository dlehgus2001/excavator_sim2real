"""1차 연구 RL 보기 — Isaac GUI 에서 학습한 정책이 절토 지형을 파는 모습을 실시간으로 (env 하나, 학습과 같은 PhysX 백엔드).

    C:\\isaacsim\\python.bat learning\\view_phase1.py --ckpt runs/phase1/lab/step1.pt
    ... --case 3                       # 지형 번호 (eval_phase1 --site cut 의 env 번호와 같은 지형: 시드 seed + case)
    ... --speed 0.5                    # 느리게 (sim/벽시계)
    ... --policy learned               # 상위도 학습한 체크포인트 (step2·step3·final). 상위를 학습 안 한 것(step1·low_*)은
                                       #   기본이 learned_low_rule_high (규칙 상위가 스쿱 방향을 고른다)
    ... --site cut_nominal | trench    # 기존 절토장 원뿔 / 터파기(시험)
    ... --mound-height 0.03 0.16       # 절토 더미 높이 범위 (m). 보기 기본 0.12 ~ 0.16 = 학습 범위의 위쪽 끝 + 박층 지형 없음
                                       #   (12-11 사용자 "흙더미가 너무 낮다" — 학습 분포 그대로면 꼭대기 중앙 10 cm).
                                       #   이 둘을 바꾸면 같은 --case 라도 eval_phase1 --site cut 의 지형과 다르다.
                                       #   학습·평가와 같은 지형: --mound-height 0.03 0.16 --thin-prob 0.25
    ... --no-monitor                   # 작업 모니터(머신 가이던스, teleop_real 과 같은 창) 끄기

학습 백엔드는 흙(torch 높이맵)·트럭을 PhysX 물체로 만들지 않아 GUI 를 켜도 굴착기만 보인다 — 여기서 그 배열을 메시로 그린다
(sim_isaac/phase1_view_scene.py). 뷰포트 왼쪽엔 작업 모니터(teleop_real --site 와 같은 core guidance 그림: 라이트바·날끝 지나는
옆모습·평면도, 목표면 = 학습 지형의 목표면 — phase1_rl/guidance_bridge.py). 에피소드(지형 하나)가 끝나면 결과를 찍고 다음 지형으로 넘어간다 (--once 면 끝).
창을 닫으면 멈춘다. 학습 중에는 돌리지 말 것 — GPU 메모리(학습 1024 env ≈ 10 GB / 12 GB).
"""
import argparse
import math
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
for _s in (sys.stdout, sys.stderr):                  # Windows 콘솔(cp949)에 없는 글자로 죽지 않게
    try:
        _s.reconfigure(errors="replace")
    except (AttributeError, ValueError):
        pass
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "sim_isaac"))

POLICIES = ("learned", "learned_low_rule_high", "rule", "rule_low_learned_high")
DUMP_NAMES = ("lift", "swing", "reach", "open", "close", "done")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", default=str(ROOT / "runs" / "phase1" / "lab" / "step1.pt"))
    p.add_argument("--policy", choices=POLICIES, default=None,
                   help="기본: 체크포인트가 상위를 학습했으면 learned, 아니면 learned_low_rule_high")
    p.add_argument("--site", choices=["cut", "cut_nominal", "trench"], default="cut")
    p.add_argument("--material", default="default", help="cut_nominal·trench 흙 (dry|default|moist)")
    p.add_argument("--case", type=int, default=0, help="첫 지형 번호 (이후 1 씩)")
    p.add_argument("--mound-height", type=float, nargs=2, default=[0.12, 0.16], metavar=("LO", "HI"),
                   help="절토 더미 높이 범위 m (학습 0.03 0.16). 보기 기본 = 학습 범위 위쪽 끝")
    p.add_argument("--thin-prob", type=float, default=0.0, help="1~2 cm 박층 지형 확률 (학습 0.25)")
    p.add_argument("--no-monitor", action="store_true", help="작업 모니터 창 끄기")
    p.add_argument("--seed", type=int, default=12345, help="eval_phase1 와 같은 기본 시드")
    p.add_argument("--speed", type=float, default=1.0, help="시간 배율 sim/벽시계 (1 = 실시간)")
    p.add_argument("--once", action="store_true", help="지형 하나만")
    p.add_argument("--seconds", type=float, default=None, help="이 sim 시간(초) 뒤 끝 (점검용)")
    p.add_argument("--shot", default=None, help="이 폴더(영문 경로)에 화면을 5 sim 초마다 PNG 로 (점검용)")
    p.add_argument("--soil", choices=["auto", "grid", "height"], default="auto",
                   help="흙: auto = 체크포인트 것 (새 학습 grid = main-2 soil_grid, 12-11 이전 height), grid·height 로 바꿔 보기")
    p.add_argument("--tmp", default="C:/isaac_tmp")
    p.add_argument("--device", default="cpu",
                   help="물리·흙 장치. env 1 개는 cpu 가 빠르다 (12-10 실측 제어 step 50 ms 에 cuda 206 ms = 실시간 0.24 배, cpu 29 ms)")
    a = p.parse_args()

    import phase1_rl  # noqa: F401  (numpy OpenMP 를 torch 보다 먼저)
    import torch
    from phase1_rl.config import Phase1Cfg
    from phase1_isaaclab_backend import prepare_ascii_env
    ck = None
    if a.policy != "rule":
        ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
        ck = {k: ck[k] for k in ("low", "high", "cfg", "iters") if k in ck}
    trained_high = bool(ck and int(ck.get("iters", {}).get("high", 0)) > 0)
    policy = a.policy or ("learned" if trained_high else "learned_low_rule_high")
    if ck and not trained_high and policy in ("learned", "rule_low_learned_high"):
        print("경고: 이 체크포인트는 상위를 학습한 적이 없다 - 상위 정책은 무작위다")
    cfg = Phase1Cfg.from_checkpoint(ck["cfg"]) if ck else Phase1Cfg()
    if a.soil != "auto":
        cfg.sim.soil_model = a.soil
    elif not ck:
        cfg.sim.soil_model = "grid"
    cfg.sim.num_envs = 1
    cfg.sim.backend = "isaaclab"
    cfg.sim.device = a.device
    cfg.sim.relax_iters = Phase1Cfg().sim.relax_iters      # 흙 완화는 지금 규칙(흙 step 마다) — 예전 체크포인트의 제어 step 끝 2 회는 안 더한다
    cfg.terrain.mound_height_m = (float(min(a.mound_height)), float(max(a.mound_height)))   # 보기 전용 (12-11 사용자 "흙더미가 너무 낮다")
    cfg.terrain.thin_layer_prob = float(a.thin_prob)
    if a.device == "cpu":
        torch.set_num_threads(1)                           # env 1 개의 작은 텐서는 스레드 1 개가 빠르다 (12-10 실측 −15 %)
    prepare_ascii_env(a.tmp)
    from isaaclab.app import AppLauncher
    from _bootstrap import korean_font_args                 # 작업 모니터 한글 (Kit 기본 글꼴엔 한글이 없다)
    kit = "" if a.no_monitor else " ".join(korean_font_args())
    app = AppLauncher(headless=False, visualizer=["kit"], device=cfg.sim.device, kit_args=kit).app  # Isaac Lab 3.0: 창은 visualizer kit 을 줘야 열린다 (headless=False 만으론 조용히 헤드리스)
    try:
        run(a, cfg, ck, policy, app)
    finally:
        app.close()


def run(a, cfg, ck, policy, app):
    import numpy as np
    import omni.usd
    import torch
    from excavator_core import soil_mpm as S
    from phase1_rl.evaluate import load_actors, policy_fns, site_source
    from phase1_rl.geometry import roll_pitch
    from phase1_rl.task import DUMP, LOW, Phase1Env
    from pathlib import Path
    from excavator_core import real_shape as RS
    from phase1_view_scene import GridSoilView, Phase1SoilView
    from real_visuals import HydCylinders, apply_pc490_appearance
    from soil_render import BucketFill
    from teleop_real import find_link_prim

    env = Phase1Env(cfg, app=app)
    m = env.machine
    t = env.terrain
    low = high = None
    if ck is not None:
        low, high = load_actors(env, ck)
    hf, lf = policy_fns(env, low, high, rule_low=policy in ("rule", "rule_low_learned_high"),
                        rule_high=policy in ("rule", "learned_low_rule_high"))
    # 지형: reset 때마다 다음 번호 (eval_phase1 --site cut 의 env k 와 같은 지형 = 시드 seed + k)
    state = {"case": a.case, "shown": None}
    base_src = site_source(env, a.site, a.seed, a.material)

    def src(ids):
        k = state["case"]
        state["shown"], state["case"] = k, k + 1
        if a.site == "cut":
            g = t.gen
            t.gen = torch.Generator(device="cpu").manual_seed(a.seed + k)
            t.generate_cut(ids)
            t.gen = g
        else:
            base_src(ids)
    env.terrain_source = src
    env.goal_source = None
    env.valves.randomize = False
    env.reset_all("hrl")

    stage = omni.usd.get_context().get_stage()
    origin = m.origins[0].cpu().numpy()
    # 외형 = teleop_real --site 의 상세 그림 (12-13 검토: 예전 단순 외형·BucketLoadVisual 예전 호출로 뷰어가 안 떴다)
    #   PC490 상세 외형(assets/pc490 → 링크 visual 교체) + 실린더(같은 외형 USD) + 무한궤도 그림 + 버킷 속 흙(BucketFill)
    bodies = [find_link_prim(stage, link) for link in RS.LINKS]
    jacket = apply_pc490_appearance(stage, Path(m.usd_path).parent, bodies)
    try:
        from crawler_visuals import CrawlerVisuals
        CrawlerVisuals(find_link_prim(stage, "base_link"))            # 궤도는 안 돈다 (Phase 1 은 주행 명령 없음)
    except Exception as exc:
        print("  무한궤도 그림 없음:", repr(exc))
    cyl = HydCylinders(stage, jacket=jacket)
    load_vis = BucketFill(stage, env.arm.bucket, find_link_prim(stage, "bucket"))
    # 흙 그림: grid = teleop_real --site 와 같은 흙 표면·흙 덩이·날아가는 흙 (main-2 그림), height = 예전 높이맵 메시
    view = GridSoilView(stage, t, 0, origin) if env.grid else Phase1SoilView(stage, t, 0, origin)
    body = {k: m.robot.find_bodies(k)[0][0] for k in ("base_link", "cab", "boom", "stick", "bucket")}
    guide = monitor = None
    if not a.no_monitor:                                     # 작업 모니터 (teleop_real 과 같은 창 · core guidance 그림)
        try:
            from excavator_core import interface as I
            from phase1_rl.guidance_bridge import Phase1Guidance
            from teleop_real import MonitorWindow
            target = None
            if a.site == "trench":                           # 노란 테두리 = 터파기 목표 범위
                c = I.REAL_TRENCH_SITE
                target = (tuple(c["target_x"]), (-c["target_half_width"], c["target_half_width"]), c["target_depth"])
            guide = Phase1Guidance(env, 0, target=target)
            monitor = MonitorWindow(guide.guide)
        except Exception as exc:
            print("  작업 모니터 없음:", repr(exc))
            guide = monitor = None

    def links():
        pose = m.robot.data.body_link_pose_w.torch[0].cpu().numpy()      # (x, y, z, qx, qy, qz, qw)
        return {k: (S.quat_xyzw_to_matrix(pose[i, 3:7]), pose[i, :3].astype(float)) for k, i in body.items()}

    eye = origin + np.array([1.25, -1.35, 0.9])                       # 마우스로 돌려 볼 수 있다
    target = origin + np.array([0.15, 0.05, 0.1])
    try:
        m.sim.set_camera_view(eye=eye.tolist(), target=target.tolist())
    except Exception:
        from isaacsim.core.utils.viewports import set_camera_view
        set_camera_view(eye=eye, target=target)

    def render():
        try:
            m.sim.render()
        except AttributeError:
            app.update()

    hud = _Hud()
    print(f"[view] 정책 {policy} · 지형 {a.site} #{state['shown']} · 시간 배율 {a.speed}")
    E0 = float(t.E0[0])
    scoop_fill = None
    dt = env.ctrl_dt
    wall0, sim0 = time.perf_counter(), 0.0
    sim_t = 0.0
    rate_w, rate_s, rate = time.perf_counter(), 0.0, float("nan")   # 실측 sim/벽시계 (2 s 마다)
    prof, prof_n, prof_w = {"step": 0.0, "draw": 0.0, "render": 0.0}, 0, time.perf_counter()   # 구간별 시간 (5 s 마다 출력)
    # 실시간 맞추기 (teleop_real 처럼): 뒤처지면 그리기를 건너뛴다(최소 DRAW_MAX_SKIP step 에 한 번), 흙 메시는 SOIL_DRAW_S 마다
    DRAW_MAX_SKIP, SOIL_DRAW_S = 4, 0.2
    since_draw, soil_w, soil_force = DRAW_MAX_SKIP, 0.0, True
    while app.is_running():
        need = torch.nonzero(env.need_high).flatten()
        if len(need):
            goal = hf(need)
            env.set_goal(need, goal)
            print(f"  스쿱 {int(env.scoop_idx[0]) + 1}: 방향 {math.degrees(float(goal[0])):+.0f}° (상위 {'학습' if 'rule_high' not in policy and policy != 'rule' else '규칙'})")
        cur = state["shown"]                                 # 이 step 의 지형 (끝나면 step 안에서 다음 지형으로 리셋된다)
        _t0 = time.perf_counter()
        with torch.inference_mode():                     # 자동미분 기록 없이 (env 1 개 cpu 에서 작은 연산 오버헤드 −15 %)
            out = env.step(lf())
        prof["step"] += time.perf_counter() - _t0
        sim_t += dt
        info = out.info
        if bool(out.low_exit[0]):
            scoop_fill = float(info["fill"][0])
            skipped = "dump_skipped" in info and bool(info["dump_skipped"][0])
            print(f"    정상 이탈 - 채움 {scoop_fill:.2f}" + (" (빈 버킷 - 배토 없이 그 자리에서 다음 지시)" if skipped else ""))
        elif bool(out.low_done[0]) and bool(info["fail"][0]):
            print("    실패 (전복·밀림 한계)")
        if bool(out.high_done[0]):
            r = 1 - float(info["E"][0]) / max(E0, 1e-6)
            print(f"[view] 지형 #{cur} 끝 - 제거율 {r * 100:.0f} % · "
                  f"RMSE {float(info['rmse'][0]) * 1e3:.1f} mm · 스쿱 {int(info['scoops'][0])} · "
                  f"{float(info['episode_time'][0]):.0f} s · 트럭 {float(info['box_m3'][0]) * 1e3:.2f} L · "
                  f"{'완수' if bool(info['done_ok'][0]) else '미완'}")
            if a.once:
                break
            print(f"[view] 다음 지형 #{state['shown']}")
            E0 = float(t.E0[0])
            soil_force = True
        # 그림 (뒤처졌으면 건너뛴다)
        behind = (sim_t - sim0) / max(a.speed, 1e-3) < (time.perf_counter() - wall0)
        since_draw += 1
        draw = (not behind) or since_draw >= DRAW_MAX_SKIP or a.shot is not None
        _t0 = time.perf_counter()
        soil_now = draw and (soil_force or time.perf_counter() - soil_w >= SOIL_DRAW_S)
        if soil_now:
            view.update()
            soil_w, soil_force = time.perf_counter(), False
        elif draw and hasattr(view, "update_stream"):
            view.update_stream()                             # 쏟는 흙은 그릴 때마다
        if draw:
            since_draw = 0
            L = links()
            if monitor is not None:                          # 글은 그릴 때마다, 그림(≈ 10 ms)·흙 다시 읽기는 흙 메시와 같이 5 Hz
                if soil_now:
                    guide.sync()
                if not monitor.docked:
                    monitor.dock()
                gr = guide.read(L, origin)
                monitor.update(gr, guide.guide.render(gr) if soil_now else None)
            cyl.update(L)
            load_vis.update(L["bucket"][0], float(t.load[0]))
            roll, pitch = roll_pitch(m.base_R)
            ph = "scoop" if int(env.phase[0]) == LOW else "dump:" + DUMP_NAMES[min(int(env.dphase[0]), 5)]
            hud.set(f"terrain #{state['shown']}  scoop {int(env.scoop_idx[0]) + (1 if int(env.phase[0]) == LOW else 0)}  [{ph}]",
                    f"bucket fill {float(t.load[0]) / t.cap_struck:.2f}   last exit fill "
                    f"{'-' if scoop_fill is None else f'{scoop_fill:.2f}'}",
                    f"removal {(1 - float(env.E[0]) / max(E0, 1e-6)) * 100:.0f} %   truck {float(t.box_m3[0]) * 1e3:.2f} L"
                    f" (+{float(t.shipped_m3[0]) * 1e3:.1f} L shipped)",
                    f"pitch {math.degrees(float(pitch[0])):+.1f} deg  roll {math.degrees(float(roll[0])):+.1f} deg   "
                    f"t {float(env.ep_time[0]):.1f} s   x{a.speed:g} (now x{rate:.2f})")
        prof["draw"] += time.perf_counter() - _t0
        _t0 = time.perf_counter()
        if draw:
            render()
        prof["render"] += time.perf_counter() - _t0
        prof_n += 1
        if time.perf_counter() - prof_w >= 5.0:
            print(f"[view] 실측 x{rate:.2f} · 제어 step 당 ms: 정책+물리+흙 {prof['step'] / prof_n * 1e3:.0f} · "
                  f"그림 갱신 {prof['draw'] / prof_n * 1e3:.0f} · 렌더 {prof['render'] / prof_n * 1e3:.0f} (실시간 = {dt * 1e3:.0f})")
            prof, prof_n, prof_w = {k: 0.0 for k in prof}, 0, time.perf_counter()
        if a.shot and int(round(sim_t / dt)) % int(round(5.0 / dt)) == 0:
            try:
                from omni.kit.viewport.utility import capture_viewport_to_file, get_active_viewport
                pathlib.Path(a.shot).mkdir(parents=True, exist_ok=True)
                capture_viewport_to_file(get_active_viewport(), str(pathlib.Path(a.shot) / f"view_{sim_t:06.1f}.png"))
            except Exception as exc:
                print("  화면 저장 실패:", repr(exc))
        if a.seconds is not None and sim_t >= a.seconds:
            break
        if time.perf_counter() - rate_w >= 2.0:
            rate = (sim_t - rate_s) / (time.perf_counter() - rate_w)
            rate_w, rate_s = time.perf_counter(), sim_t
        # 실시간 맞추기: 앞서면 기다린다
        ahead = (sim_t - sim0) / max(a.speed, 1e-3) - (time.perf_counter() - wall0)
        if ahead > 0:
            time.sleep(ahead)
        elif ahead < -1.0:                                   # 크게 뒤처지면 기준을 다시 잡는다 (따라잡으려 몰아 돌리지 않게)
            wall0, sim0 = time.perf_counter(), sim_t
    hud.close()


class _Hud:
    """작은 글 창 (영문 — Kit 기본 글꼴에 한글이 없다)."""

    def __init__(self):
        self.win = None
        try:
            import omni.ui as ui
            self.win = ui.Window("Phase1 policy", width=470, height=130)
            with self.win.frame:
                with ui.VStack(spacing=2):
                    self.labels = [ui.Label("", height=20) for _ in range(4)]
        except Exception as exc:                             # 창이 없어도 보기는 된다
            print("  글 창 없음:", repr(exc))

    def set(self, *lines):
        if self.win is None:
            return
        for lab, s in zip(self.labels, lines):
            lab.text = s

    def close(self):
        if self.win is not None:
            self.win.visible = False


if __name__ == "__main__":
    main()
