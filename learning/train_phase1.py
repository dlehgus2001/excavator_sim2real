"""1차 연구: 절토 2 계층 RL 학습 (Phase1_IsaacLab_RL_Spec.md). 수치는 phase1_rl/config.py, 알고리즘은 phase1_rl/ppo.py.

    # Isaac Lab PhysX (명세서 학습 백엔드)
    C:\\isaacsim\\python.bat learning\\train_phase1.py --backend isaaclab --num-envs 512 --out runs/phase1/lab
    # 순수 torch 근사 (Isaac 없이 빠른 디버깅)
    C:\\isaacsim\\python.bat learning\\train_phase1.py --backend torch --out runs/phase1/torch
    # 단계만 / 이어서 / 하이퍼파라미터 덮어쓰기
    ... --steps 1            ... --steps 23 --resume runs/phase1/lab/step1.pt
    ... --set low_ppo.learning_rate=1e-4 --set reward_low.w_f=2 --config my.json
    # 하위는 새 흙에서 처음부터, Step 1 지시는 예전 Step 2 상위가 (12-13), Step 2 는 그 상위에서 이어 학습
    ... --init-high runs/phase1/lab7_s2/high_best.pt --set protocol.step1_high_goal_frac=1 --steps 12

새 학습의 흙 = main-2 soil_grid (sim.soil_model grid, 12-13 — teleop_real --site 와 같은 흙·밸브·궤도–흙 접촉). 예전
체크포인트를 --resume 하면 그 체크포인트의 흙(height)을 쓴다 — 새 흙으로 이어 가려면 --set sim.soil_model=grid.
학습·검증 지형은 절토(cut)뿐이다 (더미 모양·흙 재질·더미 위치를 굴착 가능 범위에서 랜덤). 터파기는 eval_phase1.py --site trench.
"""
import argparse
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
for _s in (sys.stdout, sys.stderr):                  # Windows 콘솔(cp949)에 없는 글자(—, ≥ …)로 죽지 않게
    try:
        _s.reconfigure(errors="replace")
    except (AttributeError, ValueError):
        pass
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "sim_isaac"))


def main():
    ok = False
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--backend", choices=["isaaclab", "torch"], default=None,
                   help="기본 isaaclab (명세서 학습 백엔드). torch = Isaac 없는 근사 (디버깅)")
    p.add_argument("--num-envs", type=int, default=None)
    p.add_argument("--out", default=str(ROOT / "runs" / "phase1" / "train"))
    p.add_argument("--steps", default="123", help="돌릴 단계: 1 · 2 · 3 의 조합 (예 23)")
    p.add_argument("--resume", default=None, help="체크포인트 .pt (가중치·설정·Terrain Replay). 설정은 체크포인트 것 + --config/--set 덮어쓰기")
    p.add_argument("--config", default=None, help="JSON 설정 (일부 키만)")
    p.add_argument("--set", action="append", default=[], help="section.key=value (여러 번)")
    p.add_argument("--init-high", default=None,
                   help="상위 망 가중치만 이 체크포인트에서 (하위는 처음부터, 옵티마이저·Replay 새로). 상위 망 설정·θ_max 는 체크포인트 것. "
                        "Step 1 지시를 이 상위가 내게 하려면 --set protocol.step1_high_goal_frac=1")
    p.add_argument("--reset-plateau", action="store_true",
                   help="--resume 때 체크포인트의 검증 기록(정체 판정용)을 비운다 — 같은 보상으로 이어 학습하되 예전 최고점과 비교하지 않게")
    p.add_argument("--gui", action="store_true", help="isaaclab: 창 띄우기")
    p.add_argument("--tmp", default="C:/isaac_tmp", help="isaaclab: 영문 임시 폴더 (URDF importer)")
    a = p.parse_args()

    import json
    import time
    import uuid

    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    import importlib.util                            # 잠금은 표준 라이브러리만 — phase1_rl 패키지 초기화(numpy)보다 먼저
    _sp = importlib.util.spec_from_file_location("_phase1_dirlock", ROOT / "phase1_rl" / "dirlock.py")
    _dl = importlib.util.module_from_spec(_sp)
    _sp.loader.exec_module(_dl)
    _lock_dir = _dl._lock_dir
    try:
        lock = _lock_dir(out)                        # 상태 파일을 쓰기 전에 폴더 소유 — 거절되면 실행 중인 학습의 상태를 건드리지 않는다
    except SystemExit as e:
        print(e.code, file=sys.stderr)
        sys.exit(1)
    status_f = out / "run_status.json"
    status = {"run_id": uuid.uuid4().hex[:12], "state": "running", "completed": None, "converged": None,
              "steps": a.steps, "resume": a.resume, "started": time.strftime("%Y-%m-%d %H:%M:%S")}

    def write_status(**kw):
        status.update(kw, updated=time.strftime("%Y-%m-%d %H:%M:%S"))
        status_f.write_text(json.dumps(status, ensure_ascii=False, indent=1), encoding="utf-8")

    write_status()                                   # 이번 실행 시작 — 설정·체크포인트를 읽기 전 (예전 실행의 완료 표시가 남지 않게)
    code = 1
    app = None
    try:
        import phase1_rl  # noqa: F401  (numpy OpenMP 를 torch 보다 먼저)
        from phase1_rl.config import Phase1Cfg, make_cfg
        # 설정 우선순위 (낮음 → 높음): 기본값(새 학습은 백엔드 isaaclab) 또는 체크포인트 설정 → --config JSON → --set → --num-envs·--backend
        if a.resume:
            import torch
            ck = torch.load(a.resume, map_location="cpu", weights_only=False)
            cfg = Phase1Cfg.from_checkpoint(ck["cfg"])
        else:
            cfg = Phase1Cfg()
            cfg.sim.backend = "isaaclab"                 # 명세서 학습 백엔드 (Phase1Cfg 기본 torch 는 테스트·디버깅용)
            cfg.sim.soil_model = "grid"                  # 12-13: main-2 soil_grid 흙·WorksiteValves (예전 흙은 --set sim.soil_model=height)
        init_ck = None
        if a.init_high:
            if a.resume:
                raise SystemExit("--init-high 와 --resume 은 같이 못 쓴다 (--resume 은 하위·상위 모두 이어 간다)")
            import torch
            init_ck = torch.load(a.init_high, map_location="cpu", weights_only=False)
            old = Phase1Cfg.from_checkpoint(init_ck["cfg"])
            cfg.high_net = old.high_net                  # 망 모양·tanh·표준편차 하한이 가중치와 맞게
            if old.low_task.goal_max_deg != cfg.low_task.goal_max_deg:
                print(f"[init-high] θ_max {cfg.low_task.goal_max_deg} → {old.low_task.goal_max_deg}° (상위 출력의 뜻을 같게)", flush=True)
                cfg.low_task.goal_max_deg = old.low_task.goal_max_deg
        cfg_json = json.loads(pathlib.Path(a.config).read_text(encoding="utf-8")) if a.config else {}
        cfg.update(cfg_json)
        sets = list(a.set)
        if a.num_envs:
            sets.append(f"sim.num_envs={a.num_envs}")
        if a.backend:
            sets.append(f"sim.backend={a.backend}")
        cfg = make_cfg(None, sets, base=cfg)
        if cfg.sim.backend == "isaaclab":
            from phase1_isaaclab_backend import prepare_ascii_env
            prepare_ascii_env(a.tmp)
            from isaaclab.app import AppLauncher
            app = AppLauncher(headless=not a.gui, device=cfg.sim.device,
                              **({"visualizer": ["kit"]} if a.gui else {})).app  # Isaac Lab 3.0: 창은 visualizer kit 을 줘야 열린다 (headless=False 만으론 조용히 헤드리스)
        from phase1_rl.trainer import Trainer
        tr = Trainer(cfg, out, app=app, lock=lock)
        if init_ck is not None:
            tr.init_high(init_ck, a.init_high)
            del init_ck
        if a.resume:
            # 명시한 학습률(--set 또는 --config)은 옵티마이저 복원 뒤 적용
            lr = {}
            for k in ("low", "high"):
                if (any(x.startswith(f"{k}_ppo.learning_rate=") for x in a.set)
                        or "learning_rate" in cfg_json.get(f"{k}_ppo", {})):
                    lr[k] = getattr(cfg, f"{k}_ppo").learning_rate
            tr.load(a.resume, lr_override=lr, ck=ck)     # 설정을 읽은 그 dict 재사용 (Replay 를 두 벌 들지 않게)
            if a.reset_plateau:
                tr.history = {"low": [], "high": []}
                print("[resume] 검증 기록(정체 판정용)을 비웠다", flush=True)
            del ck
        res = tr.run(tuple(a.steps))
        if res["completed"]:
            note = {None: "Step 3 를 돌리지 않음 (수렴 판정 없음)", True: "",
                    False: "Step 3 라운드 예산 소진 (최종 수렴 기준은 못 채움)"}[res["converged"]]
            write_status(state="finished", completed=True, converged=res["converged"], note=note)
            code = 0
        else:
            write_status(state="stopped_at_gate", completed=False, converged=None, stopped_at=res.get("stopped_at"),
                         note="전환 기준 미달로 멈춤 — final.pt 는 이번 실행 결과가 아니다 (있다면 예전 것)")
            code = 3                                 # 3 = 전환 게이트에서 멈춤
    except BaseException as e:                       # 예외·중단도 상태에 남긴다
        if not isinstance(e, SystemExit) or e.code not in (0, None):
            write_status(state="error", completed=False, error=f"{type(e).__name__}: {str(e)[:500]}")
        raise
    finally:
        if app is not None:
            app.close()
    sys.exit(code)


if __name__ == "__main__":
    main()
