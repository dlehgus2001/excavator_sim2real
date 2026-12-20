"""
networks.py — 명세서 3.2 의 단일 결합망 (CNN 지형 인코더 + MLP), Actor–Critic.

  Actor   map → CNN → 64 차원 요약 ┐
          vec ─────────────────────┴→ MLP → tanh → 행동 평균 ∈ (−1,1) (NetCfg.squash_mean, 12-10), 상태 무관 log σ.
          표본 = 평균 + 가우스 잡음 → env 가 [−1,1] 로 자른다 (log-prob 은 자르기 전 가우스 그대로)
  Critic  같은 구조의 별도 망. critic_privileged 면 vec 에 priv(토양 물성·유압·저항력 정답)를 붙인다 (비대칭 Critic).

관측 dict = {"map": [N,C,H,W], "vec": [N,D], "priv": [N,P]}. 하위는 "global_map" [N,2,64,64]를
별도 CNN으로 인코딩해 전방 맵 특징·기존 벡터와 결합한다. Actor와 Critic은 입력 맵만 공유한다.
구조 노브는 config.NetCfg (채널·커널·stride·은닉층 actor_hidden / critic_hidden·활성함수).
"""
from __future__ import annotations

from dataclasses import replace

import torch
import torch.nn as nn

from .config import NetCfg

ACT = {"elu": nn.ELU, "relu": nn.ReLU, "tanh": nn.Tanh, "silu": nn.SiLU}


# 12-11 사용자: 맵 관측의 ΔH 한 장 → 흙 높이 · 목표면 높이 두 장 (하위 3 → 4, 상위 1 → 2 채널). 예전 체크포인트의 첫 conv 는
# ΔH 가중치 W 를 (흙 높이 +W, 목표면 −W) 로 옮기면 같은 함수다 (W·h − W·d = W·ΔH). 예전 채널 수 → (새 채널 수, 원 채널, 부호).
SPLIT_MAP = {3: (4, (0, 1, 1, 2), (1.0, 1.0, -1.0, 1.0)), 1: (2, (0, 0), (1.0, -1.0))}
CONV0 = ("actor.enc.conv.0.weight", "critic.enc.conv.0.weight")


def split_height_channels(sd: dict, new_in: int):
    """state_dict 의 첫 conv 가 예전(ΔH) 채널 수면 새 채널로 옮긴다 — 출력 같다. → (새 sd, {이름: (원 채널, 부호)})."""
    out, changed = dict(sd), {}
    for k in CONV0:
        w = sd.get(k)
        if w is None or w.shape[1] == new_in or w.shape[1] not in SPLIT_MAP or SPLIT_MAP[w.shape[1]][0] != new_in:
            continue
        _, src, sign = SPLIT_MAP[w.shape[1]]
        out[k] = w[:, list(src)] * torch.tensor(sign, dtype=w.dtype, device=w.device)[None, :, None, None]
        changed[k] = (src, sign)
    return out, changed


def split_height_adam(opt_sd: dict, model: nn.Module, changed: dict) -> dict:
    """Adam 상태도 같이 (1 차 모멘트는 부호 그대로, 2 차는 부호 없이). opt 는 Adam(model.parameters()) — 파라미터 순서가 같다."""
    if not changed:
        return opt_sd
    names = [n for n, _ in model.named_parameters()]
    pids = opt_sd["param_groups"][0]["params"]
    state = {k: dict(v) for k, v in opt_sd["state"].items()}
    for n, (src, sign) in changed.items():
        s = state.get(pids[names.index(n)])
        if not s:
            continue
        sg = torch.tensor(sign, dtype=s["exp_avg"].dtype, device=s["exp_avg"].device)[None, :, None, None]
        s["exp_avg"] = s["exp_avg"][:, list(src)] * sg
        s["exp_avg_sq"] = s["exp_avg_sq"][:, list(src)]
    return {"state": state, "param_groups": opt_sd["param_groups"]}


def add_global_encoder(sd: dict, model: nn.Module, adam=None):
    """전방 맵만 쓰던 하위 모델을 확장한다. 새 특징의 MLP 가중치를 0으로 시작해 기존 출력을 보존한다."""
    if model.actor.global_enc is None or any(".global_enc." in k for k in sd):
        return sd, adam, False
    out = dict(sd)
    template = model.state_dict()
    for name in ("actor", "critic"):
        key = name + ".head.0.weight"
        if key not in sd:
            continue
        w = sd[key]
        if template[key].shape != (w.shape[0], w.shape[1] + model.cfg.map_feat_dim):
            raise RuntimeError(f"{key} 형식이 달라 전체 높이맵 입력을 추가할 수 없다")
        out[key] = torch.nn.functional.pad(w, (0, model.cfg.map_feat_dim))
        out.update({k: v for k, v in template.items() if k.startswith(name + ".global_enc.")})
    if adam is not None:
        # 등록 순서에 새 CNN 파라미터가 끼어든다. 기존 Adam 상태를 이름으로 옮기고 새 CNN은 첫 갱신 때 초기화한다.
        group, = adam["param_groups"]
        names = [name for name, _ in model.named_parameters()]
        old = [name for name in names if ".global_enc." not in name]
        if len(old) != len(group["params"]):
            raise RuntimeError("하위 Adam 파라미터 수가 예전 전방 맵 모델과 다르다")
        indices = {name: i for i, name in enumerate(names)}
        states = {}
        for name, pid in zip(old, group["params"]):
            if pid not in adam["state"]:
                continue
            state = dict(adam["state"][pid])
            if name.endswith(".head.0.weight"):
                for moment in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                    if moment in state:
                        state[moment] = torch.nn.functional.pad(state[moment], (0, model.cfg.map_feat_dim))
            states[indices[name]] = state
        adam = {"param_groups": [{**group, "params": list(range(len(names)))}], "state": states}
    return out, adam, True


class MapEncoder(nn.Module):
    def __init__(self, in_ch: int, hw: tuple, cfg: NetCfg):
        super().__init__()
        layers, c = [], in_ch
        for oc, k, s in zip(cfg.cnn_channels, cfg.cnn_kernels, cfg.cnn_strides):
            layers += [nn.Conv2d(c, oc, k, s, padding=k // 2), ACT[cfg.activation]()]
            c = oc
        self.conv = nn.Sequential(*layers, nn.Flatten())
        with torch.no_grad():
            n = self.conv(torch.zeros(1, in_ch, *hw)).shape[1]
        self.fc = nn.Sequential(nn.Linear(n, cfg.map_feat_dim), ACT[cfg.activation]())

    def forward(self, x):
        return self.fc(self.conv(x))


def mlp(i: int, hidden: tuple, o: int, act: str) -> nn.Sequential:
    layers = []
    for h in hidden:
        layers += [nn.Linear(i, h), ACT[act]()]
        i = h
    layers.append(nn.Linear(i, o))
    return nn.Sequential(*layers)


class Branch(nn.Module):
    def __init__(self, map_shape, vec_dim, out_dim, cfg: NetCfg, hidden: tuple, global_shape=None):
        super().__init__()
        self.enc = MapEncoder(map_shape[0], tuple(map_shape[1:]), cfg)
        self.global_enc = None
        if global_shape is not None:
            # 64² 맵도 첫 합성곱 뒤 16². 5×5 커널이 이웃 칸을 겹쳐 본다.
            strides = (min(4, cfg.cnn_kernels[0]), *cfg.cnn_strides[1:])
            self.global_enc = MapEncoder(global_shape[0], tuple(global_shape[1:]), replace(cfg, cnn_strides=strides))
        width = cfg.map_feat_dim * (2 if global_shape is not None else 1)
        self.head = mlp(width + vec_dim, hidden, out_dim, cfg.activation)

    def forward(self, m, v, global_map=None):
        features = [self.enc(m), v]
        if self.global_enc is not None:
            features.append(self.global_enc(global_map.to(m.dtype)))
        return self.head(torch.cat(features, -1))


class ActorCritic(nn.Module):
    def __init__(self, obs_dims: dict, act_dim: int, cfg: NetCfg):
        super().__init__()
        self.cfg = cfg
        ms, vd, pd = obs_dims["map"], obs_dims["vec"][0], obs_dims["priv"][0]
        full = obs_dims.get("global_map")
        self.actor = Branch(ms, vd, act_dim, cfg, cfg.actor_hidden, full)
        self.critic = Branch(ms, vd + (pd if cfg.critic_privileged else 0), 1, cfg, cfg.critic_hidden, full)
        self.log_std = nn.Parameter(torch.full((act_dim,), float(cfg.init_log_std)))
        # 작은 출력층 (처음 행동 ≈ 0)
        last = self.actor.head[-1]
        nn.init.orthogonal_(last.weight, 0.01)
        nn.init.zeros_(last.bias)

    def _cvec(self, obs):
        return torch.cat([obs["vec"], obs["priv"]], -1) if self.cfg.critic_privileged else obs["vec"]

    def dist(self, obs) -> torch.distributions.Normal:
        mu = self.actor(obs["map"], obs["vec"], obs.get("global_map"))
        if self.cfg.squash_mean:
            mu = torch.tanh(mu)
        return torch.distributions.Normal(mu, self.log_std.clamp(float(self.cfg.log_std_min), 1.0).exp().expand_as(mu))

    def value(self, obs) -> torch.Tensor:
        return self.critic(obs["map"], self._cvec(obs), obs.get("global_map")).squeeze(-1)

    @torch.no_grad()
    def act(self, obs, deterministic: bool = False):
        d = self.dist(obs)
        a = d.mean if deterministic else d.sample()
        return a, d.log_prob(a).sum(-1), self.value(obs)

    def evaluate(self, obs, actions):
        d = self.dist(obs)
        return d.log_prob(actions).sum(-1), d.entropy().sum(-1), self.value(obs)
