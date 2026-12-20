"""
trainer.py — 명세서 5 장의 3 단계 학습 절차와 전환 기준. 알고리즘(PPO)은 ppo.py, 수치는 config.py.

  Step 1  하위 단독: mode "low" — 1 스쿱 끝나면 새 절토 지형으로 리셋, θ_goal = 남은 흙 방향 + N(0, σ).
          → 전환: 검증 세트 정상 이탈 성공률 ≥ low_success_rate 그리고 검증 점수 정체(plateau) 그리고 진입 벌점
          커리큘럼 끝 (또는 최대 반복). 지시 추종 기울기(follow_slope)는 기록만.
  Step 2  상위 단독: mode "hrl" — 하위 얼림(평균 행동), 비동기 상위 버퍼(transitions_per_update), 중간 지형을
          Terrain Replay Buffer 에 저장 (ΔE_k > replay_min_gain).
          → 전환: 검증 제거율 (E0 − E_final)/E0 ≥ high_removal_target 그리고 생산성 정체.
  Step 3  교대 공진화 (step3_rounds 회): 하위 재적응(지형 replay_mix 는 버퍼, θ_goal 은 얼린 상위가) ↔ 상위 재적응.
          Step 2·3 전체에서 완수율 → 낮은 RMSE → 생산성 순으로 고른 상·하위 조합을 보관한다.

검증 = 고정 시드 절토 지형 validation_size 개 (학습 env 를 잠시 빌려 타일로 깐다 → Isaac Lab 백엔드에서도 같은 길).
"""
from __future__ import annotations

import copy
import json
import math
import os
import sys
import time
import uuid
from pathlib import Path

import numpy as np
import torch

from .config import Phase1Cfg
from .networks import ActorCritic
from .ppo import PPO, HighBuffer, RolloutBuffer
from .dirlock import _lock_dir
from .task import CAB, Phase1Env

ACT_DIM_LOW, ACT_DIM_HIGH = 4, 1


def _say(msg: str):
    """콘솔 인코딩(cp949 등)에 없는 글자로 죽지 않는 print."""
    try:
        print(msg, flush=True)
    except UnicodeEncodeError:
        enc = getattr(sys.stdout, "encoding", None) or "ascii"
        print(msg.encode(enc, "replace").decode(enc), flush=True)


def _cpu(x):
    """Replay 항목을 CPU 로 (호출자가 GPU 로 읽은 dict 를 넘겨도 새 스냅샷과 같은 장치가 되게)."""
    if torch.is_tensor(x):
        return x.cpu()
    if isinstance(x, dict):
        return {k: _cpu(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(_cpu(v) for v in x)
    return x


class TerrainReplay:
    """[SPEC 5.2] 중간 지형 버퍼 — 상위 rollout 중 의미 있는 진전(ΔE_k > ε)이 있었던 지형 스냅샷 (CPU, half)."""

    def __init__(self, capacity: int, seed: int = 0):
        self.cap, self.items, self.k = capacity, [], 0
        self.version = 0                                  # 추가할 때마다 +1 (체크포인트 ↔ 파일 짝 확인)
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.items)

    def add(self, snap: dict):
        n = snap["h"].shape[0]
        self.version += n
        for i in range(n):
            one = _snap_rows(snap, slice(i, i + 1))
            if len(self.items) < self.cap:
                self.items.append(one)
            else:
                self.items[self.k] = one
                self.k = (self.k + 1) % self.cap

    def keep_only(self, key) -> int:
        """스냅샷 형식(snap_key)이 key 와 다른 항목을 버린다 (예전 높이맵 흙 128² ↔ soil_grid 192² — 한 묶음으로 되살릴 수 없다,
        12-13 검토). 반환: 버린 수."""
        keep = [x for x in self.items if snap_key(x) == key]
        dropped = len(self.items) - len(keep)
        if dropped:
            self.items = keep
            self.k = 0 if len(keep) < self.cap else self.k % max(len(keep), 1)
        return dropped

    def sample(self, m: int) -> dict:
        idx = self.rng.integers(0, len(self.items), m)
        return _snap_cat([self.items[i] for i in idx])


def snap_key(snap: dict) -> tuple:
    """스냅샷 형식: (좌표계, 격자 크기). 'world' = soil_grid(GridTerrain), 'machine' = 예전 높이맵 흙."""
    return snap.get("frame", "machine"), tuple(snap["h"].shape[-2:])


def _snap_rows(snap: dict, k) -> dict:
    """지형 스냅샷의 행 k (텐서 키는 전부 — h·loose·az·design·soil …, 문자열 키(frame)는 그대로)."""
    return {n: ({a: b[k] for a, b in v.items()} if isinstance(v, dict) else v[k] if torch.is_tensor(v) else v)
            for n, v in snap.items()}


def _snap_cat(its: list) -> dict:
    """스냅샷 여러 개 → 하나. 키가 다른 스냅샷(예전 버퍼 — design 없음)이 섞이면 공통 키만.
    처음 작업 구역 work 는 예외 (12-15): 없는 행(예전 스냅샷)이 섞여도 있는 행 것을 버리지 않는다 — 없는 행은 0 으로 채우고
    work_valid 로 표시해 되살릴 때 그 행만 지금 흙으로 다시 정한다."""
    keys = set(its[0])
    for x in its[1:]:
        keys &= set(x)
    out = {}
    if any(x.get("work") is not None for x in its):
        ref = next(x["work"] for x in its if x.get("work") is not None)
        out["work"] = torch.cat([x["work"] if x.get("work") is not None else
                                 torch.zeros((len(x["h"]),) + tuple(ref.shape[1:]), dtype=ref.dtype) for x in its])
        out["work_valid"] = torch.cat([
            x["work_valid"].bool() if x.get("work_valid") is not None else
            torch.full((len(x["h"]),), x.get("work") is not None, dtype=torch.bool) for x in its])
    for n in its[0]:
        if n not in keys or n in ("work", "work_valid"):
            continue
        v = its[0][n]
        if isinstance(v, dict):
            out[n] = {a: torch.cat([x[n][a] for x in its]) for a in v}
        elif torch.is_tensor(v):
            out[n] = torch.cat([x[n] for x in its])
        else:
            out[n] = v
    return out


def _ramp(it: int, w0: int, wr: int) -> float:
    if it < w0:
        return 0.0
    return 1.0 if wr <= 0 else min(1.0, (it - w0) / wr)


def entry_weight(it: int, rw) -> float:
    """진입 방위 벌점 커리큘럼 (12-10): 하위 반복 it 까지 warmup 동안 0, 그 뒤 ramp 동안 0 → 1 선형, 이후 1."""
    return _ramp(it, int(rw.entry_warmup_iters), int(rw.entry_ramp_iters))


def pitch_over_weight(it: int, rw) -> float:
    """2° 넘는 피치 벌점 커리큘럼 (12-14 사용자): 기본 200 반복까지 0, 300 반복까지 0 → 1 선형, 이후 1."""
    return _ramp(it, int(rw.pitch_over_warmup_iters), int(rw.pitch_over_ramp_iters))


def _full_high(v: dict) -> bool:
    """제한 시간에 잘린 검증, 수치 실패, 빈 세트는 순위·전환·수렴 판정에서 제외한다."""
    return (v["finished"] == 1.0 and v["invalid"] == 0 and v.get("n", 1) > 0
            and all(v[k] is not None and math.isfinite(v[k]) for k in ("done_ok", "rmse", "prod", "removal")))


def _high_rank(v: dict) -> tuple:
    return v["done_ok"], -v["rmse"], v["prod"]


def _changes(ref: dict, cur: dict) -> tuple:
    """완수율 차이(절대), RMSE·생산성 개선율(상대). 모두 양수일 때 개선."""
    return (cur["done_ok"] - ref["done_ok"],
            (ref["rmse"] - cur["rmse"]) / max(ref["rmse"], 1e-9),
            (cur["prod"] - ref["prod"]) / max(abs(ref["prod"]), 1e-9))


class Trainer:
    def __init__(self, cfg: Phase1Cfg, run_dir, env: Phase1Env | None = None, app=None, lock=None):
        self.cfg = cfg
        self.dir = Path(run_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self._lock = lock if lock is not None else _lock_dir(self.dir)   # 같은 출력 폴더에 두 Trainer 가 동시에 쓰지 않게
        self._clean_tmp()                                # 강제 종료된 예전 저장의 임시 파일 (잠금을 쥔 뒤라 안전)
        cfg.save(self.dir / "config.json")
        self.env = env if env is not None else Phase1Env(cfg, app=app)
        self.dev = self.env.device
        dims = self.env.obs_dims()
        self.low = ActorCritic(dims["low"], ACT_DIM_LOW, cfg.low_net).to(self.dev)
        self.high = ActorCritic(dims["high"], ACT_DIM_HIGH, cfg.high_net).to(self.dev)
        self.low_algo = PPO(self.low, cfg.low_ppo)
        self.high_algo = PPO(self.high, cfg.high_ppo)
        self.replay = TerrainReplay(cfg.protocol.replay_capacity, cfg.sim.seed)
        self.log_f = open(self.dir / "log.jsonl", "a", encoding="utf-8")
        self.iters = {"low": 0, "high": 0}
        self.history = {"low": [], "high": []}
        self.best_low_score = None
        self.best_high = None                           # 같은 시점의 두 망·두 PPO와 완주 검증값. 라운드를 넘어 유지
        self._best_id = uuid.uuid4().hex                # 같은 검증 조건으로 이어 온 학습의 최고 기록만 비교
        self._val = None
        self._val_mid = None                             # 이어 파던 지형 검증 사례 (고정, 체크포인트에 저장)
        self._mid_gave_up = False                        # val_mid_wait 까지 기다려도 모인 지형이 없었다
        self._val_low = None                             # 하위 검증 세트 = 첫 스쿱 + 이어 파던 지형 (캐시)
        self._use_low_set = False
        self._in_val = False
        self._mid_pool, self._mid_seen = None, None
        self._mid_rng = np.random.default_rng(cfg.terrain.validation_seed + 7)
        self.theta_max = math.radians(cfg.low_task.goal_max_deg)
        if cfg.protocol.val_mid_cases > 0:
            self.env.on_continue = self._collect_mid

    # ─────────────────────────── 기록 ───────────────────────────
    def log(self, kind: str, d: dict):
        def clean(v):
            if isinstance(v, (bool, np.bool_)):
                return bool(v)
            if isinstance(v, (int, float, np.floating)):
                return float(v) if math.isfinite(float(v)) else None      # NaN·inf → null (표준 JSON)
            return v
        d = {"kind": kind, "t": time.time(), **{k: clean(v) for k, v in d.items()}}
        self.log_f.write(json.dumps(d, ensure_ascii=False) + "\n")
        self.log_f.flush()
        keys = [k for k in d if k not in ("kind", "t")][:10]
        line = f"[{kind}] " + " ".join(f"{k}={d[k]:.4g}" if isinstance(d[k], float) else f"{k}={d[k]}" for k in keys)
        _say(line)                                     # Windows 콘솔(cp949)에 없는 글자 (—, ≥ …) — 기록 파일은 그대로 UTF-8

    def close(self):
        """기록 파일·출력 폴더 잠금을 푼다."""
        for f in (self.log_f, self._lock):
            try:
                f.close()
            except Exception:
                pass

    def _train_state(self):
        return {"low": self.low.state_dict(), "high": self.high.state_dict(),
                "low_opt": self.low_algo.state_dict(), "high_opt": self.high_algo.state_dict(),
                "iters": self.iters, "history": self.history}

    def _consider_high(self, v: dict):
        if not _full_high(v) or (self.best_high is not None and _high_rank(v) <= _high_rank(self.best_high["val"])):
            return
        # state_dict 텐서는 다음 PPO 갱신 때 함께 변한다. CPU에 독립된 사본을 둔다.
        self.best_high = {"val": dict(v), "state": copy.deepcopy(_cpu(self._train_state()))}
        self.save("high_best")
        self.log("high_best", {**self.iters, "done_ok": v["done_ok"], "rmse": v["rmse"], "prod": v["prod"]})

    def _restore_best(self):
        """두 정책과 Adam·학습률을 함께 복구한다. 누적 기록 번호와 수집한 Terrain Replay는 계속 이어 간다."""
        state = self.best_high["state"]
        for kind in ("low", "high"):
            getattr(self, kind).load_state_dict(state[kind])
            # CPU에서는 Adam이 전달받은 텐서를 그대로 쓸 수 있다. 복구 후에도 최고 기록은 고정한다.
            getattr(self, kind + "_algo").load_state_dict(copy.deepcopy(state[kind + "_opt"]))
            self.history[kind].clear()

    def save(self, tag: str):
        # [SPEC 5.2] Step 3 재개용 중간 지형 버퍼는 **단계 체크포인트**(step2 · step3_roundK · final) **안에** 함께 쓴다 —
        # 한 파일이라 짝이 어긋날 수 없고, 임시 파일 → 원자적 교체로 저장이 끊겨도 예전 체크포인트가 온전하다.
        # 나머지 체크포인트(low_best·high_best·low_N·high_N)는 Replay 없이 (재개하면 경고).
        stage = tag in ("step2", "final") or tag.startswith("step3_round")
        ck_f = self.dir / f"{tag}.pt"
        tmp = self.dir / f".{tag}.{uuid.uuid4().hex[:12]}.pt.tmp"   # 저장별 임시 파일
        replay = ({"items": self.replay.items, "k": self.replay.k, "version": self.replay.version}
                  if stage and len(self.replay) else None)
        # 별도 폴더에서 재개해도 최고 조합을 복구할 수 있게 함께 저장한다. high_best 자체는 텐서를 공유해 한 번만 쓴다.
        state = self.best_high["state"] if tag == "high_best" and self.best_high is not None else self._train_state()
        try:
            torch.save({**state, "best_id": self._best_id, "best_high": self.best_high,
                        "best_low_score": self.best_low_score, "cfg": self.cfg.to_dict(),
                        "replay": replay, "val_mid": self._val_mid, "format": 4}, tmp)
            os.replace(tmp, ck_f)                        # 원자적 교체
        except BaseException:
            try:
                tmp.unlink()                             # 이번 저장의 임시 파일만 (교체됐으면 이미 없다)
            except OSError:
                pass
            raise

    def _clean_tmp(self):
        """강제 종료된 저장이 남긴 이 Trainer 형식의 임시 파일(`.<tag>.<12 hex>.pt.tmp`)만 지운다 — 다른 파일은 읽지도 않는다."""
        import re
        for f in self.dir.iterdir():
            if re.fullmatch(r"\..+\.[0-9a-f]{12}\.pt\.tmp", f.name):
                try:
                    f.unlink()
                except OSError:
                    pass

    def _resume_high_best(self, path, ck, lr_override):
        best = ck.get("best_high")
        # 같은 폴더의 예전 회차에서 재개해도 이후에 얻은 더 좋은 high_best를 덮어쓰지 않는다.
        saved = self.dir / "high_best.pt"
        if ck.get("best_id"):
            self._best_id = ck["best_id"]
            if Path(path).resolve().parent == self.dir.resolve() and saved.is_file() and Path(path).resolve() != saved.resolve():
                latest = torch.load(saved, map_location="cpu", weights_only=True)
                other = latest.get("best_high")
                if (latest.get("best_id") == self._best_id and other and _full_high(other["val"])
                        and (best is None or _high_rank(other["val"]) > _high_rank(best["val"]))):
                    best = other
        if best is None or not _full_high(best["val"]):
            return
        self.best_high = copy.deepcopy(_cpu(best))
        for kind, lr in (lr_override or {}).items():
            if lr is not None:
                opt = self.best_high["state"][kind + "_opt"]
                opt["lr"] = float(lr)
                for group in opt["opt"]["param_groups"]:
                    group["lr"] = float(lr)

    def load(self, path, lr_override: dict | None = None, ck: dict | None = None):
        """체크포인트 재개. lr_override = {"low": lr, "high": lr} — 명시한 학습률을 옵티마이저 복원 뒤 적용."""
        # CPU 로 한 번 읽는다 — 망·옵티마이저는 load_state_dict 가 학습 장치로 옮기고, Replay 는 스냅샷 규약대로 CPU 에 둔다
        # (GPU 로 읽으면 예전 지형만 cuda 에 있어 새 지형과 섞어 뽑을 때 장치가 어긋난다). ck = 호출자가 이미 읽은 것 (두 번 읽지 않게).
        if ck is None:
            ck = torch.load(path, map_location="cpu", weights_only=False)
        fresh_high = False
        from .networks import add_global_encoder, split_height_adam, split_height_channels
        low_sd, ch_low = split_height_channels(ck["low"], self.low.actor.enc.conv[0].in_channels)
        low_sd, low_adam, expanded = add_global_encoder(low_sd, self.low, ck.get("low_opt", {}).get("opt"))
        if expanded:
            _say("[resume] 하위 Actor·Critic 전체 맵 CNN 추가. 기존 정책의 출력을 유지한 채 새 입력 연결을 학습한다")
        high_sd, ch_high = split_height_channels(ck["high"], self.high.actor.enc.conv[0].in_channels)
        if ch_low or ch_high:
            _say("[resume] 예전 맵 관측(ΔH 한 장) 체크포인트 → 흙 높이·목표면 높이 채널로 옮겼다 (같은 출력, 12-11)")
        try:
            self.low.load_state_dict(low_sd)
        except RuntimeError as e:
            raise SystemExit(f"체크포인트의 하위 망 형식이 지금 망과 다르다. 학습 재개는 못 한다.\n{str(e)[:300]}")
        try:
            self.high.load_state_dict(high_sd)
        except RuntimeError as e:
            # 상위를 한 번도 학습하지 않은 체크포인트(step1·low_*)면 상위 망만 새로 만든다 — 잃을 것이 없다.
            # (사용자 12-10: 상위 Critic 정답 11 → 5 개로 줄인 뒤 step1.pt 에서 상위부터 학습)
            if int(ck.get("iters", {}).get("high", 0)) != 0:
                raise SystemExit(f"체크포인트의 상위 망 형식이 지금 망과 다르다 (예: 상위 Critic 정답 11 → 5 개, 12-10). 상위를 "
                                 f"학습한 체크포인트라 학습 재개는 못 하고 평가(eval_phase1.py, actor 만 읽음)만 된다.\n{str(e)[:300]}")
            fresh_high = True
            _say("[resume] 상위 망 형식이 달라 새로 만든다 (이 체크포인트는 상위를 학습한 적이 없다 - 하위 망·옵티마이저만 이어 쓴다)")
        if "low_opt" in ck:
            self.low_algo.load_state_dict({**ck["low_opt"], "opt": split_height_adam(low_adam, self.low, ch_low)})
            if not fresh_high:
                self.high_algo.load_state_dict({**ck["high_opt"],
                                                "opt": split_height_adam(ck["high_opt"]["opt"], self.high, ch_high)})
        for name, algo in (("low", self.low_algo), ("high", self.high_algo)):
            if lr_override and lr_override.get(name) is not None:
                algo._set_lr(float(lr_override[name]))
        self.iters = dict(ck.get("iters", self.iters))
        self.history = copy.deepcopy(ck.get("history", self.history))
        self.best_high, self.best_low_score = None, None
        self._best_id = uuid.uuid4().hex
        # 정체 판정은 검증 점수(= 보상)를 예전 최고와 비교한다 — 보상 설정이 바뀌었으면 예전 점수는 다른 잣대라 비운다
        # (12-11 lab5: lab4 의 지시 묶음 없는 최고 2.25 와 묶음 뒤 2.13 을 비교해 하위가 아직 오르는 290 반복에 Step 2 로 넘어갔다)
        if "cfg" in ck:
            old = Phase1Cfg.from_checkpoint(ck["cfg"])
            # 바뀐 검증 문제나 다른 물리 모델에서 측정한 최고점은 이어 쓰지 않는다.
            same_task = all(getattr(old, k) == getattr(self.cfg, k) for k in
                            ("terrain", "error", "low_task", "high_task", "dump", "low_net", "high_net"))
            same_sim = all(getattr(self.cfg.sim, k) == x for k, x in vars(old.sim).items()
                           if k not in ("device", "num_envs", "headless", "seed"))
            if same_task and same_sim and not fresh_high and not (ch_low or ch_high or expanded):
                self._resume_high_best(path, ck, lr_override)
                if old.reward_low == self.cfg.reward_low and old.protocol.val_mid_cases == self.cfg.protocol.val_mid_cases:
                    self.best_low_score = ck.get("best_low_score", max(self.history["low"], default=None))
            elif ck.get("best_high") is not None:
                _say("[resume] 검증 조건이 바뀌어 최고 조합을 이번 검증부터 다시 선정한다")
            for kind, sec in (("low", "reward_low"), ("high", "reward_high")):
                if self.history.get(kind) and getattr(old, sec) != getattr(self.cfg, sec):
                    _say(f"[resume] {sec} 가 체크포인트와 달라 {kind} 검증 기록 {len(self.history[kind])} 개(정체 판정용)를 비운다")
                    self.history[kind] = []
        if expanded or "stroke_m" not in ck.get("cfg", {}).get("reward_low", {}):
            # 이전 점수는 부채꼴 보상이고, 이전 최고 조합에는 새 CNN이 없다. 같은 조건에서 재검증한다.
            self.history = {"low": [], "high": []}
            self.best_low_score, self.best_high = None, None
        # 지형 분포(terrain)가 바뀌었으면 검증 지형(첫 스쿱 세트는 설정으로 다시 뽑힌다)·이어 파던 검증 사례·Terrain Replay 가 예전
        # 분포 것이다 → 기록을 비우고 버린다 (12-13 흙 시작 거리 0.35 → 0.50: 예전 지형은 못 파는 가까운 흙을 품는다)
        terrain_changed = "cfg" in ck and Phase1Cfg.from_checkpoint(ck["cfg"]).terrain != self.cfg.terrain
        if terrain_changed:
            for kind in ("low", "high"):
                if self.history.get(kind):
                    _say(f"[resume] terrain 설정이 체크포인트와 달라 {kind} 검증 기록 {len(self.history[kind])} 개(정체 판정용)를 비운다")
                    self.history[kind] = []
            ck = {k: v for k, v in ck.items() if k not in ("replay", "replay_file", "val_mid")}
            _say("[resume] terrain 설정이 달라 체크포인트의 Terrain Replay·이어 파던 지형 검증 사례를 버린다 (새 분포로 다시 모은다)")
        rp = ck.get("replay_file")
        has_replay = ck.get("replay") is not None or bool(rp)
        if ck.get("replay") is not None:                 # format 4: 체크포인트 안에
            r = ck.pop("replay")                         # 호출자 dict 에 사본이 남지 않게
            self.replay.items, self.replay.k = _cpu(r["items"][: self.replay.cap]), r["k"] % max(self.replay.cap, 1)
            self.replay.version = r.get("version", len(self.replay.items))
            _say(f"[resume] Terrain Replay {len(self.replay)} 개")
        elif rp:                                          # format ≤ 3: 옆 파일 (읽기만, 지우지 않는다)
            f = Path(path).parent / rp
            if not f.exists():
                raise SystemExit(f"체크포인트가 가리키는 Terrain Replay 파일이 없다: {f} — 같은 폴더에 함께 두어야 Step 3 혼합이 된다")
            r = torch.load(f, map_location="cpu", weights_only=False)
            if ck.get("replay_id") is not None or r.get("replay_id") is not None:
                if r.get("replay_id") != ck.get("replay_id"):
                    raise SystemExit(f"Replay 파일 {f} 이 이 체크포인트와 함께 저장된 것이 아니다 "
                                     f"(id {r.get('replay_id')} ≠ {ck.get('replay_id')} — 다른 실행·다른 저장이 덮어씀)")
            else:                                         # 예전 형식 (format ≤ 2): id 없음 — 확인할 수 있는 필드끼리만
                bad = []
                if ck.get("replay_len") is not None and ck["replay_len"] != len(r["items"]):
                    bad.append(f"항목 수 {len(r['items'])} ≠ {ck['replay_len']}")
                if ck.get("replay_version") is not None and r.get("version") is not None \
                        and ck["replay_version"] != r["version"]:
                    bad.append(f"추가 횟수 {r['version']} ≠ {ck['replay_version']}")
                if bad:
                    raise SystemExit(f"예전 형식 Replay {f} 가 이 체크포인트의 짝이 아니다: " + ", ".join(bad))
                _say(f"[resume] 경고: 예전 형식 체크포인트 - Replay 파일 {f.name} 이 이 체크포인트의 짝인지 완전히 보증할 수 "
                     f"없다 (항목 수·추가 횟수만 확인). 다음 저장부터 id 로 확인한다.")
            self.replay.items, self.replay.k = _cpu(r["items"][: self.replay.cap]), r["k"] % max(self.replay.cap, 1)
            self.replay.version = r.get("version", len(self.replay.items))
            _say(f"[resume] Terrain Replay {len(self.replay)} 개")
        vm = ck.get("val_mid")
        if vm is not None and self.cfg.protocol.val_mid_cases > 0:
            key = snap_key(self.env.terrain.snapshot(torch.arange(1, device=self.dev)))
            if snap_key(vm) == key:
                self._val_mid, self._val_low = vm, None
                _say(f"[resume] 이어 파던 지형 검증 사례 {int(vm['h'].shape[0])} 개 (체크포인트 것 그대로)")
            else:
                _say("[resume] 체크포인트의 이어 파던 지형 검증 사례는 지금 흙과 형식이 달라 버린다 - 이번 학습에서 다시 모은다")
        if len(self.replay):
            key = snap_key(self.env.terrain.snapshot(torch.arange(1, device=self.dev)))
            dropped = self.replay.keep_only(key)
            if dropped:
                _say(f"[resume] Terrain Replay {dropped} 개는 지금 흙({key[0]} {key[1][0]}²)과 형식이 달라 버린다 "
                     f"(흙 모델을 바꿔 이어 가는 경우) - 남은 {len(self.replay)} 개")
        if not has_replay:
            _say("[resume] 경고: 이 체크포인트엔 Terrain Replay 가 없다 (Replay 는 step2·step3_roundK·final 에만) - "
                 "Step 3 첫 하위 학습은 새 절토 지형 100 % (상위 학습이 다시 채운다)")

    # ─────────────────────────── 지형 공급 ───────────────────────────
    def _cut_source(self, ids):
        self.env.terrain.generate_cut(ids)

    def _mixed_source(self, ids):
        """Step 3 하위: replay_mix 비율은 버퍼의 중간 지형, 나머지는 새 절토."""
        m = len(ids)
        if len(self.replay) == 0:
            return self._cut_source(ids)
        use = torch.rand(m) < self.cfg.protocol.replay_mix
        r_ids, n_ids = ids[use.to(ids.device)], ids[~use.to(ids.device)]
        if len(r_ids):
            self.env.terrain.restore(r_ids, self.replay.sample(len(r_ids)))
        if len(n_ids):
            self._cut_source(n_ids)

    def _step1_goal(self, ids):
        """Step 1 θ_goal: protocol.step1_high_goal_frac 비율은 얼린 상위가, 나머지는 명세서 샘플(sample_goal)."""
        g = self._high_goal(ids)
        frac = self.cfg.protocol.step1_high_goal_frac
        if frac < 1.0:
            own = torch.rand(len(ids), device=g.device) >= frac
            if own.any():
                g[own] = self.env.sample_goal(ids[own.to(ids.device)]).to(g.dtype)
        return g

    def init_high(self, ck: dict, path=""):
        """상위 망 가중치만 체크포인트에서 (하위 망·옵티마이저·Replay·검증 기록은 새로). 12-13 사용자: 하위를 새 흙에서 처음부터 학습하며
        예전 Step 2 상위가 지시를 낸다. 설정(high_net·goal_max_deg)은 train_phase1 이 체크포인트 것으로 맞춘 뒤 Trainer 를 만든다."""
        from .networks import split_height_channels
        sd, ch = split_height_channels(ck["high"], self.high.actor.enc.conv[0].in_channels)
        try:
            self.high.load_state_dict(sd)
        except RuntimeError as e:
            raise SystemExit(f"--init-high {path}: 상위 망 형식이 지금 망과 다르다\n{str(e)[:300]}")
        _say(f"[init-high] 상위 망을 {path} 에서 (상위 학습 {int(ck.get('iters', {}).get('high', 0))} 반복분"
             f"{' · 맵 채널 옮김' if ch else ''}) - 하위는 처음부터")

    def _high_goal(self, ids):
        """Step 3 하위: θ_goal 을 얼린 상위 정책이 (평균 행동) 고른다 — 공진화."""
        with torch.no_grad():
            ho = {k: v[ids] for k, v in self.env.high_obs().items()}
            a, _, _ = self.high.act(ho, deterministic=True)
        return torch.clamp(a[:, 0], -1, 1) * self.theta_max

    # ─────────────────────────── 하위 학습 ───────────────────────────
    def train_low(self, max_iters: int, terrain_source=None, goal_source=None, phase="step1") -> dict:
        env, cfg = self.env, self.cfg
        env.mode = "low"
        env.terrain_source = terrain_source or self._cut_source
        env.goal_source = goal_source
        env.reset_all("low")
        buf = RolloutBuffer(cfg.low_ppo.rollout_steps, cfg.low_ppo)
        obs = env.low_obs()
        ep = {"r": torch.zeros(env.N, device=self.dev)}
        passed = False
        for it in range(max_iters):
            t0 = time.time()
            env.entry_weight = entry_weight(self.iters["low"], cfg.reward_low)
            env.pitch_over_weight = pitch_over_weight(self.iters["low"], cfg.reward_low)
            stats = {"ret": [], "exit": 0, "done": 0, "fill": [], "fail": 0, "gerr": []}
            for _ in range(buf.T):
                a, logp, v = self.low.act(obs)
                out = env.step(a)
                tv = None
                if out.final_low_obs is not None and bool(out.low_timeout.any()):
                    with torch.no_grad():
                        tv = self.low.value(out.final_low_obs) * out.low_timeout.float()
                buf.add(obs, a, logp, v, out.low_reward, out.low_done, tv)
                ep["r"] += out.low_reward
                en = out.info["entry_now"]
                if bool(en.any()):                       # 흙 진입 순간 지시와의 각 (지시 추종 — 12-10)
                    stats["gerr"] += out.info["entry_err"][en].tolist()
                d = out.low_done
                if bool(d.any()):
                    stats["ret"] += ep["r"][d].tolist()
                    stats["fill"] += out.info["fill"][out.low_exit].tolist()
                    stats["exit"] += int(out.low_exit.sum())
                    stats["fail"] += int(out.info["fail"].sum())
                    stats["done"] += int(d.sum())
                    ep["r"][d] = 0.0
                obs = env.low_obs()
            with torch.no_grad():
                last_v = self.low.value(obs)
            u = self.low_algo.update(buf.batch(last_v))
            self.iters["low"] += 1
            n = max(stats["done"], 1)
            self.log(f"{phase}/low", {"iter": self.iters["low"], "ret": np.mean(stats["ret"]) if stats["ret"] else 0.0,
                                      "exit_rate": stats["exit"] / n, "fail_rate": stats["fail"] / n,
                                      "fill": np.mean(stats["fill"]) if stats["fill"] else 0.0,
                                      "goal_err_deg": math.degrees(float(np.median(stats["gerr"]))) if stats["gerr"] else None,
                                      "entry_w": env.entry_weight, "pitch_w": env.pitch_over_weight,
                                      "episodes": stats["done"], "sec": time.time() - t0, **u})
            if (it + 1) % cfg.protocol.validate_every == 0:
                # 이어 파기면 학습 지형을 들고 있다가 검증 뒤 되살린다 (검증마다 첫 스쿱으로 돌아가지 않게)
                held = env.hold_low_state() if cfg.low_task.continue_terrain > 0 else None
                v = self.validate_low()
                if v["invalid"] == 0:
                    self.history["low"].append(v["score"])
                self.log(f"{phase}/low_val", v)
                if v["invalid"] == 0 and (self.best_low_score is None or v["score"] > self.best_low_score):
                    self.best_low_score = v["score"]
                    self.save("low_best")
                env.terrain_source = terrain_source or self._cut_source
                env.goal_source = goal_source
                if held is not None:
                    env.mode = "low"
                    env.resume_low_state(held)
                    del held
                else:
                    env.reset_all("low")
                obs = env.low_obs()
                ep["r"].zero_()
                ramped = ((cfg.reward_low.w_entry <= 0 or entry_weight(self.iters["low"], cfg.reward_low) >= 1.0)
                          and (cfg.reward_low.w_pitch_over <= 0
                               or pitch_over_weight(self.iters["low"], cfg.reward_low) >= 1.0))   # 피치 벌점도 다 켜진 뒤
                mid_ready = (cfg.protocol.val_mid_cases <= 0 or cfg.low_task.continue_terrain <= 0
                             or self._val_mid is not None or self._mid_gave_up)     # 이어 파던 지형 검증 세트가 고정된 뒤에만 전환
                if (self._low_passed(v) and self._plateau("low") and ramped and mid_ready
                        and (phase != "step1" or it + 1 >= cfg.protocol.step1_min_iters)):                    # 진입 벌점이 다 켜지기 전엔 전환 안 함 (지시 추종을 다 배우기 전)
                    self.log(f"{phase}/switch", {"reason": "success+plateau", "iter": self.iters["low"]})
                    passed = True
            if self.iters["low"] % cfg.protocol.checkpoint_every == 0:
                self.save(f"low_{self.iters['low']}")
            if passed:
                break
        return {"iters": self.iters["low"], "passed": passed}

    # ─────────────────────────── 상위 학습 ───────────────────────────
    def _hrl_loop(self, steps_or_until, train: bool, deterministic_high: bool, on_cycle=None, buf=None):
        """hrl 모드 공용 루프. train 이면 buf 가 찰 때마다 상위 PPO 갱신. steps_or_until: 함수 () → 끝?"""
        env, cfg = self.env, self.cfg
        det_low = cfg.high_task.deterministic_low
        n_updates = 0
        while not steps_or_until():
            need = torch.nonzero(env.need_high).flatten()
            if len(need):
                ho = {k: v[need] for k, v in env.high_obs().items()}
                a, logp, val = self.high.act(ho, deterministic=deterministic_high)
                env.set_goal(need, torch.clamp(a[:, 0], -1, 1) * self.theta_max)
                if buf is not None:
                    buf.begin(need, ho, a, logp, val)
            with torch.no_grad():
                la, _, _ = self.low.act(env.low_obs(), deterministic=det_low)
            out = env.step(la)
            if bool(out.cycle_done.any()):
                ids = torch.nonzero(out.cycle_done).flatten()
                if buf is not None:
                    with torch.no_grad():
                        nv = self.high.value({k: v[ids] for k, v in out.final_high_obs.items()})
                    term = out.high_done[ids] & ~out.high_timeout[ids]
                    buf.finish(ids, out.high_reward[ids], term, out.high_done[ids], nv)
                if on_cycle is not None:
                    on_cycle(out, ids)
            if train and buf is not None and buf.ready():
                u = self.high_algo.update(buf.pop_batch())
                buf.drop_pending()             # 갱신 전 정책으로 결정한 미완료 전이는 버린다 (다음 결정부터 새로)
                n_updates += 1
                return u
        return None

    def _store_replay(self, out, ids):
        p = self.cfg.protocol
        keep = ids[(out.delta_E[ids] > p.replay_min_gain) & ~out.high_done[ids]]
        if len(keep):
            self.replay.add(self.env.terrain.snapshot(keep))

    def train_high(self, max_iters: int, phase="step2") -> dict:
        env, cfg = self.env, self.cfg
        env.mode = "hrl"
        env.terrain_source = self._cut_source
        env.goal_source = None
        env.reset_all("hrl")
        buf = HighBuffer(env.N, cfg.high_ppo)
        stats = {"r": [], "dE": [], "done": 0, "cycles": 0}
        stroke_stats = []

        def on_cycle(out, ids):
            self._store_replay(out, ids)
            stats["r"] += out.high_reward[ids].tolist()
            stats["dE"] += out.delta_E[ids].tolist()
            stats["cycles"] += len(ids)
            stats["done"] += int(out.high_done[ids].sum())
            if "bulk_bonus" in out.info:
                stroke_stats.append(torch.stack([out.info[k][ids] for k in
                                                 ("stroke_m3", "best_stroke_m3", "bulk_bonus")], 1))

        last_val = None
        passed = False
        for it in range(max_iters):
            t0 = time.time()
            u = self._hrl_loop(lambda: False, True, False, on_cycle, buf)
            self.iters["high"] += 1
            stroke_log = {}
            if stroke_stats:
                chosen, best, bonus = torch.cat(stroke_stats).mean(0).tolist()
                stroke_log = {"stroke_l": 1e3 * chosen, "best_stroke_l": 1e3 * best, "bulk_bonus": bonus}
                stroke_stats.clear()
            self.log(f"{phase}/high", {"iter": self.iters["high"], "r": np.mean(stats["r"]) if stats["r"] else 0.0,
                                       "dE": np.mean(stats["dE"]) if stats["dE"] else 0.0, "cycles": stats["cycles"],
                                       "episodes": stats["done"], "replay": len(self.replay), "sec": time.time() - t0,
                                       **stroke_log, **(u or {})})
            stats = {"r": [], "dE": [], "done": 0, "cycles": 0}
            if (it + 1) % cfg.protocol.validate_every == 0 or it + 1 == max_iters:
                v = self.validate_high(cfg.protocol.high_val_max_steps or None)
                last_val = v
                self.log(f"{phase}/high_val", v)
                full = _full_high(v)
                if full:                                               # 정체 판정 기록도 완주 검증만
                    self.history["high"].append(v["prod"])
                    self._consider_high(v)
                env.terrain_source = self._cut_source
                env.reset_all("hrl")
                buf.drop_pending()
                # [SPEC 5.3] 상위 → 하위: 제거율 목표 도달 AND 생산성 정체
                if full and v["removal"] >= cfg.protocol.high_removal_target and self._plateau("high"):
                    self.log(f"{phase}/switch", {"reason": "removal+plateau", "iter": self.iters["high"]})
                    passed = True
            if self.iters["high"] % cfg.protocol.checkpoint_every == 0:
                self.save(f"high_{self.iters['high']}")
            if passed:
                break
        return {"iters": self.iters["high"], "passed": passed, "val": last_val}

    def _plateau(self, kind: str) -> bool:
        h, w = self.history[kind], self.cfg.protocol.plateau_window
        if len(h) < w + 1:
            return False
        ref = max(h[:-w])
        recent = max(h[-w:])
        return (recent - ref) <= self.cfg.protocol.plateau_rel * max(abs(ref), 1e-6)

    # ─────────────────────────── 검증 (고정 절토 세트) ───────────────────────────
    def _validation_set(self):
        """validation_size 개 절토 지형 스냅샷 (고정 시드, 병렬 수와 무관 — env N 개씩 만들어 붙인다). 처음 한 번 만든다."""
        if self._use_low_set and self._val_mid is not None:
            if self._val is None:
                self._use_low_set = False
                self._validation_set()
                self._use_low_set = True
            if self._val_low is None:
                a, b = self._val, self._val_mid
                core = _snap_cat([{k: v for k, v in x.items() if k not in ("cab", "u")} for x in (a, b)])
                self._val_low = core | {"cab": torch.cat([a["cab"], b["cab"]]), "u": torch.cat([a["u"], b["u"]])}
            return self._val_low
        if self._val is None:
            t, N = self.env.terrain, self.env.N
            V = self.cfg.terrain.validation_size
            g_old = t.gen
            parts, cabs, us = [], [], []
            G = max(int(self.cfg.protocol.val_follow_goals), 0)
            gm = math.radians(self.cfg.low_task.goal_max_deg)
            ids = torch.arange(1, device=self.dev)
            for i in range(V):                            # 사례 i = 시드 (validation_seed, i) 하나로 지형·물성·트럭·시작 자세
                g = torch.Generator(device="cpu").manual_seed(self.cfg.terrain.validation_seed * 100003 + i)
                t.gen = g
                az = None
                if self.cfg.terrain.eval_dump_az_deg is not None:
                    az = torch.full((1,), math.radians(self.cfg.terrain.eval_dump_az_deg))
                t.generate_cut(ids, az)
                parts.append(t.snapshot(ids))
                near = float(torch.rand(1, generator=g)) < self.cfg.low_task.start_near_dump_prob
                cabs.append(float(parts[-1]["az"][0]) if near else float(-gm + 2 * gm * torch.rand(1, generator=g)))
                us.append(torch.rand(G, generator=g))     # 지시 추종 시험의 무작위 지시 분위 (흙 있는 방위 중) — 한 번 뽑아 고정
            t.gen = g_old
            self._val = _snap_cat(parts) | {"cab": torch.tensor(cabs), "u": torch.stack(us)}
            self._val_off, self._val_m = 0, min(N, V)
        return self._val

    # ── 이어 파던 지형 검증 사례 (protocol.val_mid_cases) ──
    def _collect_mid(self, ids):
        """이어 파기로 다음 스쿱을 시작한 env 의 지형·시작 선회각을 남은 흙 E/E0 구간별 저수지 표본으로 모은다 (검증 중엔 안 모은다)."""
        if self._val_mid is not None or self._in_val or len(ids) == 0:
            return
        p, env, t = self.cfg.protocol, self.env, self.env.terrain
        if self.iters["low"] < p.val_mid_after - p.validate_every:   # 처음부터 학습: 정책이 흙을 팔 줄 알게 된 뒤부터 모은다
            return
        bins = np.asarray(p.val_mid_bins, float)
        nb = len(bins) - 1
        cap = max(4 * (-(-p.val_mid_cases // nb)), 8)    # 구간마다 필요한 수의 4 배까지 들고 있다가 고른다
        if self._mid_pool is None:
            self._mid_pool, self._mid_seen = [[] for _ in range(nb)], [0] * nb
        ratio = (env.E[ids] / t.E0[ids].clamp(min=1e-9)).clamp(0.0, 0.999).cpu().numpy()
        b = np.clip(np.searchsorted(bins, ratio, side="right") - 1, 0, nb - 1)
        take = []
        for j, (i, bi) in enumerate(zip(ids.tolist(), b.tolist())):
            if ratio[j] < bins[0] or ratio[j] >= bins[-1]:
                continue
            self._mid_seen[bi] += 1
            pool = self._mid_pool[bi]
            if len(pool) < cap:
                take.append((i, bi, len(pool)))
                pool.append(None)
            else:
                k = int(self._mid_rng.integers(self._mid_seen[bi]))
                if k < cap:
                    take.append((i, bi, k))
        if take:
            sel = torch.tensor([x[0] for x in take], device=self.dev)
            snap = self.env.terrain.snapshot(sel)
            cab = env.machine.q[sel, CAB].cpu()
            for j, (_, bi, slot) in enumerate(take):
                row = _cpu(_snap_rows(snap, slice(j, j + 1)))
                row["cab"] = cab[j:j + 1]
                self._mid_pool[bi][slot] = row

    def _freeze_mid(self):
        """이번 실행의 첫 하위 검증 직전: 모은 표본에서 구간마다 고르게 골라 이어 파던 지형 검증 사례로 고정."""
        p = self.cfg.protocol
        if p.val_mid_cases <= 0 or self._val_mid is not None or self._mid_gave_up:
            return
        it = self.iters["low"]
        if it < p.val_mid_after:
            return
        late = it >= p.val_mid_after + p.val_mid_wait
        nb = len(p.val_mid_bins) - 1
        want = [p.val_mid_cases // nb + (1 if b < p.val_mid_cases % nb else 0) for b in range(nb)]
        if not self._mid_pool or not any(self._mid_pool):
            if late:
                self._mid_gave_up = True
            self.log("val_mid", {"note": "모인 지형 없음 (low_task.continue_terrain 이 꺼져 있거나 아직 이어 판 스쿱이 없다) - 첫 스쿱 지형만으로 검증"
                                         + (" (기다림 끝 — 이번 실행은 첫 스쿱 지형만)" if late else "")})
            return
        have = [sum(x is not None for x in pool) for pool in self._mid_pool]
        if not late and any(h < w for h, w in zip(have, want)):
            self.log("val_mid", {"note": "구간마다 몫이 아직 안 찼다 - 이번 검증은 첫 스쿱 지형만", "have": have, "want": want})
            return
        rows, got = [], []
        for b in range(nb):
            pool = [x for x in self._mid_pool[b] if x is not None]
            k = min(want[b], len(pool))
            pick = self._mid_rng.choice(len(pool), k, replace=False) if k else []
            rows += [pool[i] for i in pick]
            got.append(k)
        G = max(int(p.val_follow_goals), 0)
        g = torch.Generator(device="cpu").manual_seed(self.cfg.terrain.validation_seed + 11)
        snap = _snap_cat([{k: v for k, v in r.items() if k != "cab"} for r in rows])
        self._val_mid = snap | {"cab": torch.cat([r["cab"] for r in rows]), "u": torch.rand(len(rows), G, generator=g)}
        self._val_low = None
        self._mid_pool = None
        self.best_low_score = None                       # 첫 스쿱만으로 잰 점수와 새 세트의 점수는 비교하지 않는다
        if self.history["low"]:
            _say(f"[val_mid] 검증 세트가 바뀌어 하위 검증 기록 {len(self.history['low'])} 개(정체 판정용)를 비운다")
            self.history["low"] = []
        self.log("val_mid", {"cases": len(rows), "per_bin": got, "want": want, "bins": list(p.val_mid_bins),
                             "seen": self._mid_seen})

    def _val_chunks(self):
        V, N = self._validation_set()["h"].shape[0], self.env.N
        return [(off, min(N, V - off)) for off in range(0, V, N)]

    def _val_source(self, ids):
        """env 슬롯 i → 검증 지형 off + (i mod m). 슬롯 m 이상은 같은 지형을 한 번 더 (결과는 안 센다)."""
        snap = self._validation_set()
        k = self._val_off + (ids.cpu() % self._val_m)
        rows = _snap_rows({n: v for n, v in snap.items() if n not in ("cab", "u")}, k)
        self.env.terrain.restore(ids, rows)

    def _val_goal(self, ids):
        """검증 하위 θ_goal: 남은 흙 무게중심 방위 (결정적, 하부 차체 좌표). 지시 추종 시험 중이면 슬롯 사본 c = 슬롯 // m 이
        _val_copy[c] ≥ 1 인 슬롯은 그 지형의 고정 무작위 지시 (흙 있는 방위 중 분위 u — 지형·차체 자세가 같으니 늘 같은 방위).
        지시 − 무게중심 방향을 _val_grel 에 적어 둔다."""
        t = self.env.terrain
        w = (torch.relu(t.h[ids] - t.design[ids]) * ~t.blocked[ids])
        s = w.sum((1, 2)).clamp(min=1e-9)
        x, y = (w * t.X).sum((1, 2)) / s, (w * t.Y).sum((1, 2)) / s
        cent = self.env.az_in_base(x, y, ids).clamp(-self.theta_max, self.theta_max)
        copy = getattr(self, "_val_copy", None)
        if copy is None:
            return cent
        ic = ids.cpu()
        cp = copy[(ic // self._val_m).clamp(max=len(copy) - 1)]
        goal = cent.clone()
        rnd = cp >= 1
        if bool(rnd.any()):
            k = self._val_off + ic[rnd] % self._val_m
            sg, has = self.env.soil_goal(ids[rnd.to(ids.device)], self._validation_set()["u"][k, cp[rnd] - 1])
            goal[rnd.to(goal.device)] = torch.where(has, sg, cent[rnd.to(cent.device)])
        self._val_grel[ids] = goal - cent
        return goal

    def _with_validation(self, mode: str, off: int, m: int):
        env = self.env
        saved = (env.terrain_source, env.goal_source, env.valves.randomize, env.mode, env.start_cab_source)
        self._val_off, self._val_m = off, m
        env.terrain_source, env.valves.randomize = self._val_source, False
        env.start_cab_source = lambda ids: self._validation_set()["cab"][self._val_off + (ids.cpu() % self._val_m)]
        self._in_val = True
        if mode == "low":
            env.goal_source = self._val_goal
        g = env.gen
        env.gen = torch.Generator(device="cpu").manual_seed(self.cfg.terrain.validation_seed + 1)  # (지터 끔 — 시작 자세는 사례별)
        env.reset_all(mode)
        return saved, g

    def _restore(self, saved, g):
        env = self.env
        env.terrain_source, env.goal_source, env.valves.randomize, env.mode, env.start_cab_source = saved
        env.gen = g
        self._in_val = False

    @torch.no_grad()
    def validate_low(self) -> dict:
        """고정 세트 1 스쿱씩 (평균 행동): 정상 이탈 성공률(실패·타임아웃 없이) · 충전율 · ΔE · 시간 ·
        score = [SPEC 5.3] 스쿱당 평균 보상 (정체 판정에 쓴다) — 여기까지는 흙 방향 지시 몫만.
        지시 추종 시험 (12-11 사용자): 같은 지형·시작 자세에 지시만 흙 있는 방위의 고정 무작위 값 protocol.val_follow_goals 개로 돌려
        follow_slope = 진입 방위(흙 방향 기준)를 지시(흙 방향 기준)에 1 차 회귀한 기울기 (1 = 따름, 0 = 무시),
        follow_err_deg = 무작위 지시의 진입 순간 |Δθ_goal| 중앙값, follow_success·follow_fill = 그 스쿱들의 정상 이탈률·채움.
        남는 env 슬롯(슬롯 c·m + j = 지형 j 의 사본 c)에서 함께 돌린다 — 모자라면 한 번 더."""
        self._freeze_mid()
        self._use_low_set = True
        try:
            return self._validate_low()
        finally:
            self._use_low_set = False

    def _validate_low(self) -> dict:
        env = self.env
        keys = ("exit", "fill", "dE", "time", "fail", "ret", "nonfinite")
        allres = {k: [] for k in keys}
        gerr_all = []
        fol = {"grel": [], "erel": [], "aerr": [], "exit": [], "fill": [], "valid": [], "off": []}
        offs = list(range(int(self._validation_set()["u"].shape[1]) + 1))   # 사본 0 = 무게중심 지시, 1.. = 무작위 지시
        w_saved, env.entry_weight = env.entry_weight, 1.0   # 검증 점수 = 진입 벌점을 다 켠 최종 목표 (커리큘럼과 무관)
        p_saved, env.pitch_over_weight = env.pitch_over_weight, 1.0   # 피치 벌점도 다 켠 값
        for off, m in self._val_chunks():
            copies = max(1, env.N // m)
            for p0 in range(0, len(offs), copies):
                group = offs[p0:p0 + copies]
                k_cnt = len(group) * m                     # 세는 슬롯
                self._val_copy = torch.tensor(group)
                self._val_grel = torch.zeros(env.N, device=self.dev)
                saved, g = self._with_validation("low", off, m)
                done = torch.zeros(env.N, dtype=torch.bool, device=self.dev)
                res = {k: torch.zeros(env.N, device=self.dev) for k in keys}
                ret = torch.zeros(env.N, device=self.dev)
                gerr = torch.full((env.N,), float("nan"), device=self.dev)   # 첫 진입 순간 |Δθ_goal|
                erel = torch.full((env.N,), float("nan"), device=self.dev)   # 첫 진입 방위 − 흙 방향
                E0 = env.E.clone()
                limit = int(self.cfg.low_task.scoop_timeout_s / env.ctrl_dt) + 2
                for _ in range(limit):
                    a, _, _ = self.low.act(env.low_obs(), deterministic=True)
                    out = env.step(a)
                    ret += out.low_reward * (~done).float()
                    first = out.info["entry_now"] & ~done & torch.isnan(gerr)
                    gerr = torch.where(first, out.info["entry_err"], gerr)
                    erel = torch.where(first, self._val_grel - out.info["entry_dgoal"], erel)
                    new = out.low_done & ~done
                    if bool(new.any()):
                        res["ret"][new] = ret[new]
                        res["exit"][new] = out.low_exit[new].float()
                        res["fill"][new] = out.info["fill"][new]
                        res["fail"][new] = out.info["fail"][new].float()
                        res["dE"][new] = (E0 - out.info["E"])[new]         # info 의 E = 리셋 전 (마지막 step 포함)
                        res["nonfinite"][new] = out.info["nonfinite"][new].float()
                        res["time"][new] = out.info["scoop_time"][new]
                        done |= new
                    if bool(done[:k_cnt].all()):
                        break
                grel = self._val_grel.clone()
                self._restore(saved, g)
                self._val_copy = None
                ok = torch.stack([torch.isfinite(res[k][:k_cnt]) for k in keys]).all(0) & (res["nonfinite"][:k_cnt] == 0)
                for c, o in enumerate(group):
                    sl = slice(c * m, (c + 1) * m)
                    if o == 0:
                        for k in keys:
                            allres[k].append(res[k][sl])
                        gerr_all.append(gerr[sl])
                    fol["grel"].append(grel[sl]); fol["erel"].append(erel[sl]); fol["aerr"].append(gerr[sl])
                    fol["exit"].append(res["exit"][sl]); fol["fill"].append(res["fill"][sl])
                    fol["valid"].append(ok[sl]); fol["off"].append(torch.full((m,), o != 0, device=self.dev))
        env.entry_weight = w_saved
        env.pitch_over_weight = p_saved
        gerr = torch.cat(gerr_all)
        res = {k: torch.cat(v) for k, v in allres.items()}
        n = len(res["exit"])
        valid = torch.stack([torch.isfinite(v) for v in res.values()]).all(0) & (res["nonfinite"] == 0)
        ok_exit = (res["exit"] > 0) & valid

        def mean(v, m):
            return float(v[m].mean()) if bool(m.any()) else None
        # 성공률·실패율 분모 = 세트 전체 (수치 실패 = 성공 아님·실패), 나머지 측정은 유효 슬롯만 (없으면 None)
        r = {"success": float(ok_exit.sum()) / n, "fail": float((res["fail"].bool() | ~valid).float().mean()),
             "fill": mean(res["fill"], valid), "fill_exit": mean(res["fill"], ok_exit),
             "dE": mean(res["dE"], valid), "time": mean(res["time"], valid),
             "score": mean(res["ret"], valid)}           # score = 스쿱당 평균 보상
        ge = valid & torch.isfinite(gerr)
        r["goal_err_deg"] = math.degrees(float(gerr[ge].median())) if bool(ge.any()) else None   # 진입 방위 − 지시 (중앙값)
        r["n"], r["invalid"] = n, int((~valid).sum())
        V1 = int(self._val["h"].shape[0]) if self._val is not None else n
        if n > V1:                                       # 첫 스쿱 지형 / 이어 파던 지형 따로 (사례 순서 = 첫 스쿱 V1 개 → 이어 파던 지형)
            for tag, sl in (("first", slice(0, V1)), ("mid", slice(V1, n))):
                v_, e_ = valid[sl], ok_exit[sl]
                r[f"score_{tag}"] = mean(res["ret"][sl], v_)
                r[f"success_{tag}"] = float(e_.sum()) / max(int(v_.numel()), 1)
                r[f"fill_{tag}"] = mean(res["fill"][sl], v_)
                r[f"dE_{tag}"] = mean(res["dE"][sl], v_)
            r["n_mid"] = n - V1
        r.update(self._follow_stats({k: torch.cat(v) for k, v in fol.items()}))
        return r

    @staticmethod
    def _follow_stats(f: dict) -> dict:
        """지시 추종 시험 요약. f: grel·erel(rad, 무게중심 방향 기준 지시·진입 방위) · aerr · exit · fill · valid · off(무작위 지시)."""
        off, valid = f["off"].bool(), f["valid"].bool()
        pts = valid & torch.isfinite(f["erel"])
        x, y = f["grel"][pts].double(), f["erel"][pts].double()
        var = float(((x - x.mean()) ** 2).sum()) if len(x) else 0.0
        slope = float(((x - x.mean()) * (y - y.mean())).sum()) / var if var > 1e-6 else None
        oa = off & pts
        return {"follow_slope": slope,
                "follow_err_deg": math.degrees(float(f["aerr"][oa].median())) if bool(oa.any()) else None,
                "follow_success": float(((f["exit"] > 0) & valid & off).sum()) / max(int(off.sum()), 1) if bool(off.any()) else None,
                "follow_fill": float(f["fill"][off & valid].mean()) if bool((off & valid).any()) else None,
                "follow_n": int(off.sum())}

    def _low_passed(self, v: dict) -> bool:
        """하위 전환 기준 중 검증 값으로 정하는 것: 수치 실패 없음 · 성공률 (정체·커리큘럼은 따로). 지시 추종 기울기
        (follow_slope)는 기록·현황판만 — 전환엔 안 쓴다 (12-11 사용자)."""
        p = self.cfg.protocol
        return v["invalid"] == 0 and v["success"] >= p.low_success_rate

    @torch.no_grad()
    def validate_high(self, max_steps: int | None = None) -> dict:
        """고정 세트 전체 에피소드 (상·하위 평균 행동): 제거율 (E0 − E_final)/E0, 최종 RMSE, 스쿱 수, 완수율, 생산성.
        시간 상한에 걸린 에피소드는 그 순간 상태로 센다 (같은 세트 전체를 비교 — finished = 끝까지 간 비율)."""
        env, cfg = self.env, self.cfg
        keys = ("removal", "rmse", "scoops", "done_ok", "time", "over", "prod", "fail", "fin", "nonfinite")
        allres = {k: [] for k in keys}
        cap = max_steps or int(cfg.high_task.max_scoops * (cfg.low_task.scoop_timeout_s + 6 * cfg.dump.phase_timeout_s)
                               / env.ctrl_dt)
        for off, m in self._val_chunks():
            saved, g = self._with_validation("hrl", off, m)
            t = env.terrain
            E0, V0 = t.E0.clone(), t.V0.clone()
            fin = torch.zeros(env.N, dtype=torch.bool, device=self.dev)
            fin[m:] = True                                 # 세트를 넘는 슬롯은 안 센다
            res = {k: torch.zeros(env.N, device=self.dev) for k in keys}

            def record(ids, E, rmse, remaining, over, ep_t, scoops, done_ok, fail, finished, nonfinite=0.0):
                res["rmse"][ids] = rmse
                res["removal"][ids] = 1 - E / E0[ids].clamp(min=1e-6)
                res["scoops"][ids] = scoops
                res["done_ok"][ids] = done_ok
                res["time"][ids] = ep_t
                res["over"][ids] = over
                # [SPEC 5.3] 단위 시간당 유효 굴착 생산성 ΔV/T (원지반 L/분)
                res["prod"][ids] = (V0[ids] - remaining) * 1e3 / (ep_t / 60).clamp(min=1e-6)
                res["fail"][ids] = fail
                res["fin"][ids] = finished
                res["nonfinite"][ids] = nonfinite

            def on_cycle(out, ids):
                end = ids[out.high_done[ids] & ~fin[ids]]
                if len(end):
                    inf = out.info                        # info 는 리셋 전 값 (task._post_step)
                    record(end, inf["E"][end], inf["rmse"][end], inf["remaining_m3"][end], inf["over_m3"][end],
                           inf["episode_time"][end], inf["scoops"][end], inf["done_ok"][end].float(),
                           inf["cycle_fail"][end].float(), 1.0, inf["nonfinite"][end].float())
                    fin[end] = True

            steps = [0]

            def until():
                steps[0] += 1
                return bool(fin.all()) or steps[0] > cap

            self._hrl_loop(until, False, True, on_cycle, None)
            left = torch.nonzero(~fin).flatten()
            if len(left):                                  # 시간 상한: 지금 상태로 (끝나지 않음 표시)
                record(left, env.E[left], t.rmse()[left], t.remaining_m3()[left], t.over_m3()[left],
                       env.ep_time[left], env.scoop_idx[left].float(), 0.0, 0.0, 0.0)
            self._restore(saved, g)
            for k in keys:
                allres[k].append(res[k][:m])
        res = {k: torch.cat(v) for k, v in allres.items()}
        valid = torch.stack([torch.isfinite(v) for v in res.values()]).all(0) & (res["nonfinite"] == 0)
        r = {k: (float(v[valid].mean()) if bool(valid.any()) else None) for k, v in res.items()
             if k not in ("fin", "nonfinite")}
        r["finished"] = float(res["fin"].mean())
        r["n"], r["invalid"] = len(res["fin"]), int((~valid).sum())
        return r

    # ─────────────────────────── 전체 절차 ───────────────────────────
    def _check_round(self, k: int, prev: dict | None, cur: dict) -> tuple:
        """라운드 종료 후 (다음 비교 기준, 수렴 여부). 중간 검증의 최고 조합도 복구 후보에 포함한다."""
        self.log("step3/val", {"round": k, **cur})
        self._consider_high(cur)
        if self.best_high is None:
            return None, False
        best = self.best_high["val"]
        if not _full_high(cur):
            if cur["invalid"] > 0:
                self._restore_best()
                self.log("step3/rollback", {"round": k, "reason": "invalid", **self.best_high["state"]["iters"]})
                return best, False
            return None, False                         # 시간 상한으로 잘린 검증은 기록만
        done, rmse, prod = _changes(best, cur)
        drop = self.cfg.protocol.step3_rollback_drop * (1 - 1e-7)  # 경계 부근 float32 반올림 허용
        if done <= -drop or (rmse <= -drop and prod <= -drop):
            self._restore_best()
            self.log("step3/rollback", {"round": k, "reason": "regression", "d_done": done, "d_rmse": rmse,
                                        "d_prod": prod, **self.best_high["state"]["iters"]})
            return best, False
        if prev is not None:
            d_done, d_rmse, d_prod = _changes(prev, cur)
            limit = self.cfg.protocol.plateau_rel
            # 하락·완수 건수 증가·최고점 미달은 정체에서 제외한다. 전부 실패한 채 정체해도 수렴으로 보지 않는다.
            if (cur["done_ok"] > 0 and _high_rank(cur) == _high_rank(best) and d_done == 0
                    and 0 <= d_rmse < limit and 0 <= d_prod < limit):
                self.log("step3/stop", {"round": k, "d_done": d_done, "d_rmse": d_rmse, "d_prod": d_prod})
                return cur, True
        return cur, False

    def run(self, steps=("1", "2", "3")):
        p = self.cfg.protocol
        prev = None
        if self.best_high is not None and ("2" in steps or "3" in steps):
            self.save("high_best")                     # 다른 출력 폴더에서 재개해도 최고 조합을 바로 평가할 수 있게
        if "1" in steps:
            r = self.train_low(p.step1_max_iters, phase="step1",
                               goal_source=self._step1_goal if p.step1_high_goal_frac > 0 else None)
            self.save("step1")
            if not r["passed"] and p.require_pass:
                self.log("step1/stop", {"reason": "전환 기준 미달 (성공률·정체) — 최대 반복 소진", "iter": self.iters["low"]})
                return {"completed": False, "converged": None, "stopped_at": "step1"}
        if "2" in steps:
            if self.iters["high"] and self.best_high is None:
                # 예전 체크포인트에는 최고 조합이 없다. 재개한 정책도 갱신 전에 같은 기준으로 평가한다.
                initial = self.validate_high(p.high_val_max_steps or None)
                self.log("step2/resume_val", initial)
                self._consider_high(initial)
            r = self.train_high(p.step2_max_iters, phase="step2")
            prev = r["val"]
            self.save("step2")
            if not r["passed"] and p.require_pass:
                self.log("step2/stop", {"reason": "전환 기준 미달 (제거율·정체) — 최대 반복 소진", "iter": self.iters["high"]})
                return {"completed": False, "converged": None, "stopped_at": "step2"}
        converged = None                              # Step 3 를 돌리지 않으면 판정 없음
        if "3" in steps:
            converged = False
            # 바로 직전 상위 갱신의 완주 검증을 중복 실행하지 않는다.
            if prev is None:
                prev = self.validate_high(p.high_val_max_steps or None)
            prev, _ = self._check_round(-1, None, prev)
            for k in range(p.step3_rounds):
                self.history["low"].clear()
                rl = self.train_low(p.step3_low_iters, terrain_source=self._mixed_source, goal_source=self._high_goal,
                                    phase=f"step3.{k}")
                self.history["high"].clear()
                rh = self.train_high(p.step3_high_iters, phase=f"step3.{k}")
                # Step 3 교대는 정해진 예산(라운드마다 step3_low/high_iters)으로 돈다 — 전환 기준 충족 여부는 기록만
                self.log("step3/round", {"round": k, "low_passed": rl["passed"], "high_passed": rh["passed"]})
                cur = rh["val"] or self.validate_high(p.high_val_max_steps or None)
                prev, converged = self._check_round(k, prev, cur)
                self.save(f"step3_round{k}")           # 복구한 경우 다음 라운드가 실제로 이어 갈 상태
                if converged:
                    break
            if not converged:                         # 라운드 예산 소진 — 검증된 수렴과 구별
                self.log("step3/budget", {"rounds": p.step3_rounds, "note": "최종 종료 기준(RMSE·생산성 정체, 완주 검증) 미충족"})
            if self.best_high is not None:
                self._restore_best()
                self.log("step3/final_best", {**self.best_high["state"]["iters"], **self.best_high["val"]})
        self.save("final")
        return {"completed": True, "converged": converged}
