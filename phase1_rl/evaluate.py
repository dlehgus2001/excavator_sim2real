"""
evaluate.py — 명세서 6 장 평가. **학습·평가 지형은 절토(cut)뿐**이다. 터파기(trench)는 '돌아가나' 보는 시험용(학습 정책을
목표면만 바꿔 그대로 돌린다 — 제로샷).

지표 (에피소드 = 한 지형을 끝낼 때까지 여러 사이클):
  removal      (E0 − E_final)/E0                       지형 오차 제거율
  rmse_mm      작업 구역 RMSE (최종)
  over_L       과굴착 부피 Σ max(0, H_BIM − H)·A (L)    over_max_mm 가장 깊은 과굴착
  remain_L     남은 흙 (L)
  prod_L_min   생산성 = (처음 남은 흙 − 최종 남은 흙) / 작업 시간 (원지반 L/분)
  scoops · cycle_s · fill · fail · done_ok(완수율) · box_L(트럭에 실은 흙) · outside_L(작업 구역 밖으로 옮긴·흘린 흙)
  invalid      수치 실패(NaN) 에피소드 수 — 모든 지표에서 뺀다 (표본이 없으면 null)

정책 쌍: 학습(체크포인트) / 규칙(baselines) / 섞기 (학습 하위 + 규칙 상위 등) — 같은 지형 세트에서 비교.
"""
from __future__ import annotations

import math

import torch

from .baselines import RuleHigh, RuleLow
from .geometry import wrap
from .task import LOW, Phase1Env


def load_actors(env: Phase1Env, ck: dict):
    """체크포인트의 하위·상위 망 (평가·보기용). actor·log_std 만 엄격히 읽는다 — critic 입력이 바뀐 체크포인트(예: 상위
    Critic 정답 11 → 5 개, 12-10)도 읽히게."""
    from .networks import ActorCritic, add_global_encoder, split_height_channels
    cfg, dims = env.cfg, env.obs_dims()
    low = ActorCritic(dims["low"], 4, cfg.low_net).to(env.device)
    high = ActorCritic(dims["high"], 1, cfg.high_net).to(env.device)
    for mdl, sd in ((low, ck["low"]), (high, ck["high"])):
        sd, _ = split_height_channels(sd, mdl.actor.enc.conv[0].in_channels)     # 예전 ΔH 한 장 체크포인트 (12-11)
        sd, _, _ = add_global_encoder(sd, mdl)
        part = {k: v for k, v in sd.items() if not k.startswith("critic.")}
        missing, unexpected = mdl.load_state_dict(part, strict=False)
        bad = [k for k in missing if not k.startswith("critic.")] + list(unexpected)
        if bad:
            raise SystemExit(f"체크포인트 actor 형식이 다르다: {bad[:5]}")
    return low, high


def policy_fns(env: Phase1Env, low_model=None, high_model=None, rule_low: bool = False, rule_high: bool = False):
    theta_max = math.radians(env.cfg.low_task.goal_max_deg)
    if rule_high or high_model is None:
        hf = RuleHigh(env)
    else:
        def hf(ids):
            with torch.no_grad():
                a, _, _ = high_model.act({k: v[ids] for k, v in env.high_obs().items()}, deterministic=True)
            return torch.clamp(a[:, 0], -1, 1) * theta_max
    if rule_low or low_model is None:
        lf = RuleLow(env)
    else:
        def lf(obs=None):
            with torch.no_grad():
                a, _, _ = low_model.act(env.low_obs(), deterministic=True)
            return a
    return hf, lf


@torch.no_grad()
def run_episodes(env: Phase1Env, high_fn, low_fn, terrain_source, max_steps: int | None = None) -> dict:
    """env 마다 에피소드 하나 (terrain_source 로 지형). 모든 env 평균 (시간 상한에 걸린 env 는 그때 상태)."""
    cfg = env.cfg
    env.terrain_source = terrain_source
    env.goal_source = None
    env.valves.randomize = False
    env.reset_all("hrl")
    N, dev = env.N, env.device
    E0, V0 = env.terrain.E0.clone(), env.terrain.V0.clone()
    fin = torch.zeros(N, dtype=torch.bool, device=dev)
    keys = ("removal", "rmse_mm", "over_L", "over_max_mm", "remain_L", "prod_L_min", "scoops", "time_s", "done_ok",
            "box_L", "fail", "V0_L", "outside_L")
    bad = torch.zeros(N, dtype=torch.bool, device=dev)      # 수치 실패(NaN·inf) 에피소드 — 모든 지표에서 뺀다
    res = {k: torch.zeros(N, device=dev) for k in keys}
    fill_sum = torch.zeros(N, device=dev)
    fill_n = torch.zeros(N, device=dev)
    cyc_sum = torch.zeros(N, device=dev)
    cyc_n = torch.zeros(N, device=dev)
    goal_err = torch.zeros(N, device=dev)
    goal_n = torch.zeros(N, device=dev)
    cap = max_steps or int(cfg.high_task.max_scoops * (cfg.low_task.scoop_timeout_s + 6 * cfg.dump.phase_timeout_s)
                           / env.ctrl_dt)
    for _ in range(cap):
        need = torch.nonzero(env.need_high).flatten()
        if len(need):
            env.set_goal(need, high_fn(need))
        a = low_fn()
        low_now = env.phase == LOW
        goal_err += torch.where(low_now & ~fin, wrap(env.goal - env.machine.q[:, 3]).abs(), torch.zeros_like(goal_err))
        goal_n += (low_now & ~fin).float()
        out = env.step(a)
        bad |= out.info["nonfinite"] & ~fin
        ex = out.low_exit & ~fin
        fill_sum += torch.where(ex, out.info["fill"], torch.zeros_like(fill_sum))
        fill_n += ex.float()
        if bool(out.cycle_done.any()):
            ids = torch.nonzero(out.cycle_done).flatten()
            ok = ids[~fin[ids]]
            cyc_sum[ok] += out.info["cycle_time"][ok]
            cyc_n[ok] += 1
            end = ids[out.high_done[ids] & ~fin[ids]]
            if len(end):
                inf = out.info
                t = inf["episode_time"][end].clamp(min=1e-6)
                res["removal"][end] = 1 - inf["E"][end] / E0[end].clamp(min=1e-6)
                res["rmse_mm"][end] = inf["rmse"][end] * 1e3
                res["over_L"][end] = inf["over_m3"][end] * 1e3
                res["remain_L"][end] = inf["remaining_m3"][end] * 1e3
                res["V0_L"][end] = V0[end] * 1e3
                res["prod_L_min"][end] = (V0[end] - inf["remaining_m3"][end]) * 1e3 / (t / 60)
                res["scoops"][end] = inf["scoops"][end]
                res["time_s"][end] = t
                res["done_ok"][end] = inf["done_ok"][end].float()
                res["box_L"][end] = inf["box_m3"][end] * 1e3
                res["fail"][end] = inf["cycle_fail"][end].float()
                res["over_max_mm"][end] = inf["over_max"][end] * 1e3
                res["outside_L"][end] = inf["outside_m3"][end] * 1e3
                fin[end] = True
        if bool(fin.all()):
            break
    # 시간 상한에 걸린 env 는 그 순간 상태로 센다 (같은 지형 세트 전체를 비교 — finished = 끝까지 간 비율)
    left = torch.nonzero(~fin).flatten()
    if len(left):
        t = env.terrain
        et = env.ep_time[left].clamp(min=1e-6)
        res["removal"][left] = 1 - env.E[left] / E0[left].clamp(min=1e-6)
        res["rmse_mm"][left] = t.rmse()[left] * 1e3
        res["over_L"][left] = t.over_m3()[left] * 1e3
        res["remain_L"][left] = t.remaining_m3()[left] * 1e3
        res["V0_L"][left] = V0[left] * 1e3
        res["prod_L_min"][left] = (V0[left] - t.remaining_m3()[left]) * 1e3 / (et / 60)
        res["scoops"][left] = env.scoop_idx[left].float()
        res["time_s"][left] = et
        res["box_L"][left] = (t.box_m3 + t.shipped_m3)[left] * 1e3
        res["over_max_mm"][left] = t.over_max()[left] * 1e3
        res["outside_L"][left] = t.outside_m3()[left] * 1e3
    m = fin.float()
    valid = torch.stack([torch.isfinite(v) for v in res.values()]).all(0) & ~bad   # 수치 실패 에피소드는 모든 지표에서 뺀다
    r = {k: (float(v[valid].mean()) if bool(valid.any()) else None) for k, v in res.items()}
    r["invalid"] = int((~valid).sum())

    def ratio(num, den):
        num, den = num[valid], den[valid]
        return float(num.sum() / den.sum()) if float(den.sum()) > 0 else None
    r["fill"] = ratio(fill_sum, fill_n)
    g = ratio(goal_err, goal_n)
    r["goal_err_deg"] = math.degrees(g) if g is not None else None
    r["cycle_s"] = ratio(cyc_sum, cyc_n)                                       # 끝난 사이클만
    r["finished"] = float((fin & valid).float().mean())        # 유효하게 끝까지 간 비율 (분모 = 전체 env)
    r["episodes"] = int((fin & valid).sum())                    # 유효하게 끝난 에피소드
    r["ended"] = int(fin.sum())                                 # 물리적으로 끝난 에피소드 (수치 실패 포함)
    return r


def site_source(env: Phase1Env, site: str, seed: int = 12345, material: str = "default"):
    """'cut' = 고정 시드 랜덤 절토, 'cut_nominal' = 학습용 기본 더미와 평지 목표면, 'trench' = 터파기(시험)."""
    t = env.terrain
    if site == "cut":
        def src(ids):
            # env 하나씩 시드 seed + env 번호로 (12-13 검토): 예전엔 한 번에 뽑아 지형 k 가 함께 리셋한 env 수에 따라 달라져
            # view_phase1 --case k (env 하나, 시드 seed + k) 와 다른 지형이 나왔다
            g = t.gen
            for i in torch.as_tensor(ids).reshape(-1).tolist():
                t.gen = torch.Generator(device="cpu").manual_seed(seed + int(i))
                t.generate_cut(torch.tensor([i], device=t.device))
            t.gen = g
        return src
    if site == "cut_nominal":
        return lambda ids: t.make_nominal_cut(ids, material=material)
    if site == "trench":
        return lambda ids: t.make_trench(ids, material=material)
    raise ValueError(f"site {site!r}: cut | cut_nominal | trench (학습·평가는 cut, trench 는 시험용)")
