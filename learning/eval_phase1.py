"""1차 연구 평가 (명세서 6 장). 평가 지형 = 절토(cut). 터파기(trench)는 '잘 되나' 보는 시험용.

    C:\\isaacsim\\python.bat learning\\eval_phase1.py --ckpt runs/phase1/lab/final.pt --site cut --num-envs 64
    ... --policy rule                 # 규칙 기반 상·하위 (비교 기준)
    ... --policy learned_low_rule_high # 학습 하위 + 규칙 상위 (상위 기여 분리)
    ... --site trench                 # 시험: 학습한 정책을 목표면만 바꿔 (제로샷)
    ... --site cut_nominal            # 학습용 기본 더미 하나, 평지 목표면

결과는 --out 의 eval_<site>_<policy>.json. 보상 비교(공통 보상 vs 작업별 보상)는 학습을 reward_low.mode=fill_time 으로
따로 돌린 체크포인트를 같은 명령으로 평가한다.
"""
import argparse
import json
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

POLICIES = ("learned", "rule", "learned_low_rule_high", "rule_low_learned_high")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", default=None)
    p.add_argument("--policy", choices=POLICIES, default="learned")
    p.add_argument("--site", choices=["cut", "cut_nominal", "trench"], default="cut")
    p.add_argument("--material", default="default", help="cut_nominal·trench 흙 (dry|default|moist)")
    p.add_argument("--backend", choices=["isaaclab", "torch"], default=None)
    p.add_argument("--num-envs", type=int, default=64)
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--seed", type=int, default=12345)
    p.add_argument("--out", default=str(ROOT / "runs" / "phase1" / "eval"))
    p.add_argument("--config", default=None)
    p.add_argument("--set", action="append", default=[])
    p.add_argument("--gui", action="store_true")
    p.add_argument("--tmp", default="C:/isaac_tmp")
    a = p.parse_args()

    import phase1_rl  # noqa: F401  (numpy OpenMP 를 torch 보다 먼저 — phase1_rl/__init__.py)
    import torch
    from phase1_rl.config import Phase1Cfg, make_cfg
    ck = None
    if a.ckpt:
        import zipfile                               # mmap 은 ZIP 저장(기본)만 — 예전 비-ZIP 저장은 일반 로드
        ck = torch.load(a.ckpt, map_location="cpu", weights_only=False,
                        mmap=zipfile.is_zipfile(a.ckpt))   # mmap: 안 쓰는 Replay 본문은 메모리에 안 올린다
        ck = {k: ck[k] for k in ("low", "high", "cfg") if k in ck}                  # 평가엔 설정·actor 만
    cfg = make_cfg(a.config, a.set) if (a.config or not ck) else Phase1Cfg.from_checkpoint(ck["cfg"])
    for s in a.set:
        cfg.set(s)
    cfg.sim.num_envs = a.num_envs
    if a.backend:
        cfg.sim.backend = a.backend
    if a.policy != "rule" and ck is None:
        raise SystemExit("--ckpt 가 필요하다 (또는 --policy rule)")

    app = None
    if cfg.sim.backend == "isaaclab":
        from phase1_isaaclab_backend import prepare_ascii_env
        prepare_ascii_env(a.tmp)
        from isaaclab.app import AppLauncher
        app = AppLauncher(headless=not a.gui, device=cfg.sim.device,
                          **({"visualizer": ["kit"]} if a.gui else {})).app  # Isaac Lab 3.0: 창은 visualizer kit 을 줘야 열린다 (headless=False 만으론 조용히 헤드리스)
    try:
        from phase1_rl.evaluate import load_actors, policy_fns, run_episodes, site_source
        from phase1_rl.task import Phase1Env
        env = Phase1Env(cfg, app=app)
        low = high = None
        if ck is not None:
            low, high = load_actors(env, ck)          # 평가엔 actor 만 (critic 입력이 바뀐 체크포인트도 읽힌다)
        hf, lf = policy_fns(env, low, high, rule_low=a.policy in ("rule", "rule_low_learned_high"),
                            rule_high=a.policy in ("rule", "learned_low_rule_high"))
        r = run_episodes(env, hf, lf, site_source(env, a.site, a.seed, a.material), a.max_steps)
        r.update(site=a.site, policy=a.policy, ckpt=a.ckpt, backend=cfg.sim.backend,
                 note="trench = 시험용 (학습·평가는 cut)" if a.site == "trench" else "")
        out = pathlib.Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        f = out / f"eval_{a.site}_{a.policy}.json"
        f.write_text(json.dumps(r, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps(r, indent=2, ensure_ascii=False))
        print("저장:", f)
    finally:
        if app is not None:
            app.close()


if __name__ == "__main__":
    main()
