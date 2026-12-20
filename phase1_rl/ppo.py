"""
ppo.py — 강화학습 알고리즘 (PPO, clipped surrogate + clipped value + GAE). **알고리즘을 바꾸려면 이 파일만 고친다.**

학습 절차(trainer.py)는 아래 세 가지만 쓴다 — 같은 이름으로 다른 알고리즘(SAC·APPO …)을 넣어도 된다:
    algo = PPO(model, cfg)                     cfg = config.PPOCfg
    algo.update(batch) -> dict(지표)           batch = RolloutBuffer.batch() 또는 HighBuffer.pop_batch() 가 준 dict
    RolloutBuffer / HighBuffer                 하위(고정 64 step) / 상위(비동기 스쿱 전이) 수집

batch dict 키: obs(dict of [B,...]), actions [B,A], logp [B], values [B], advantages [B], returns [B].
하이퍼파라미터는 config.py 의 low_ppo / high_ppo (PPOCfg).
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .config import PPOCfg


def _cat_obs(obs_list):
    return {k: torch.cat([o[k] for o in obs_list], 0) for k in obs_list[0]}


class PPO:
    def __init__(self, model: nn.Module, cfg: PPOCfg):
        self.model, self.cfg = model, cfg
        self.lr = cfg.learning_rate
        self.opt = torch.optim.Adam(model.parameters(), lr=self.lr)

    def _set_lr(self, lr):
        self.lr = lr
        for g in self.opt.param_groups:
            g["lr"] = lr

    def _backward_part(self, batch, adv, idx, weight):
        """마지막 조각의 표본 수가 달라도 미니배치 평균과 같은 가중치로 누적한다."""
        c = self.cfg
        obs = {k: v[idx] for k, v in batch["obs"].items()}
        logp, ent, v = self.model.evaluate(obs, batch["actions"][idx])
        log_r = logp - batch["logp"][idx]
        ratio = torch.exp(log_r)
        a = adv[idx]
        l_pi = -torch.min(ratio * a, torch.clamp(ratio, 1 - c.clip_param, 1 + c.clip_param) * a).mean()
        ret, v_old = batch["returns"][idx], batch["values"][idx]
        if c.clip_value:
            v_cl = v_old + torch.clamp(v - v_old, -c.clip_param, c.clip_param)
            l_v = torch.max((v - ret) ** 2, (v_cl - ret) ** 2).mean()
        else:
            l_v = ((v - ret) ** 2).mean()
        entropy = ent.mean()
        loss = l_pi + c.value_loss_coef * l_v - c.entropy_coef * entropy
        (loss * weight).backward()
        with torch.no_grad():
            kl = (ratio - 1 - log_r).mean()  # KL(old‖new)의 음이 아닌 k3 추정
            clipped = ((ratio - 1).abs() > c.clip_param).float().mean()
            return torch.stack([l_pi, l_v, entropy, kl, clipped]) * weight

    def update(self, batch: dict) -> dict:
        c = self.cfg
        B = batch["actions"].shape[0]
        adv = batch["advantages"]
        if c.normalize_advantage and B > 1:
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        n_mb = max(1, min(c.num_minibatches, B))
        stats = {"loss_pi": 0.0, "loss_v": 0.0, "entropy": 0.0, "kl": 0.0, "clip_frac": 0.0}
        n = 0
        for _ in range(c.num_epochs):
            perm = torch.randperm(B, device=adv.device)
            for mb in perm.chunk(n_mb):
                self.opt.zero_grad(set_to_none=True)
                size = c.global_microbatch if "global_map" in batch["obs"] else 0
                metrics = sum(self._backward_part(batch, adv, idx, len(idx) / len(mb))
                              for idx in mb.split(size or len(mb)))
                nn.utils.clip_grad_norm_(self.model.parameters(), c.max_grad_norm)
                self.opt.step()
                l_pi, l_v, entropy, kl, clipped = metrics.tolist()
                if c.lr_schedule == "adaptive":
                    if kl > 2 * c.desired_kl:
                        self._set_lr(max(c.lr_min, self.lr / 1.5))
                    elif kl < c.desired_kl / 2:
                        self._set_lr(min(c.lr_max, self.lr * 1.5))
                stats["loss_pi"] += l_pi
                stats["loss_v"] += l_v
                stats["entropy"] += entropy
                stats["clip_frac"] += clipped
                stats["kl"] += kl
                n += 1
        out = {k: v / max(n, 1) for k, v in stats.items()}
        out["lr"] = self.lr
        out["batch"] = B
        return out

    def state_dict(self):
        return {"opt": self.opt.state_dict(), "lr": self.lr}

    def load_state_dict(self, d):
        self.opt.load_state_dict(d["opt"])
        self._set_lr(d["lr"])


class RolloutBuffer:
    """하위 정책: 모든 env 가 같은 박자로 T(=64) step 을 모은 뒤 env 별 GAE.

    add(obs, action, logp, value, reward, done, timeout_value)
      done          에피소드 끝 (리셋됨) — 다음 step 과 끊는다
      timeout_value 시간 초과로 끝난 step 의 V(마지막 관측) (아니면 0) — 보상에 γ·V 로 더해 bootstrap
    """

    def __init__(self, T: int, cfg: PPOCfg):
        self.T, self.cfg = T, cfg
        self.clear()

    def clear(self):
        self.obs, self.act, self.logp, self.val, self.rew, self.done = {}, [], [], [], [], []

    def add(self, obs, action, logp, value, reward, done, timeout_value=None):
        r = reward if timeout_value is None else reward + self.cfg.gamma * timeout_value
        # 1024 env × 64 step에서 전방·전체 맵만 약 2 GiB. 마지막에 stack으로 같은 크기를 한 번 더 만들지 않는다.
        if not self.obs:
            self.obs = {k: v.new_empty((self.T, *v.shape)) for k, v in obs.items()}
        for k, v in obs.items():
            self.obs[k][len(self.act)].copy_(v.detach())
        self.act.append(action.detach())
        self.logp.append(logp.detach())
        self.val.append(value.detach())
        self.rew.append(r.detach())
        self.done.append(done.float().detach())

    def full(self) -> bool:
        return len(self.act) >= self.T

    def batch(self, last_value: torch.Tensor) -> dict:
        c = self.cfg
        T = len(self.act)
        val = torch.stack(self.val)
        rew, done = torch.stack(self.rew), torch.stack(self.done)
        adv = torch.zeros_like(rew)
        gae = torch.zeros_like(last_value)
        nxt = last_value
        for t in reversed(range(T)):
            nonterm = 1.0 - done[t]
            delta = rew[t] + c.gamma * nxt * nonterm - val[t]
            gae = delta + c.gamma * c.gae_lambda * nonterm * gae
            adv[t] = gae
            nxt = val[t]
        ret = adv + val
        flat = lambda x: x.reshape(T * x.shape[1], *x.shape[2:])  # noqa: E731
        obs = {k: flat(v[:T]) for k, v in self.obs.items()}
        out = dict(obs=obs, actions=flat(torch.stack(self.act)), logp=flat(torch.stack(self.logp)), values=flat(val),
                   advantages=flat(adv), returns=flat(ret))
        self.clear()
        return out


class HighBuffer:
    """상위 정책: env 마다 스쿱 사이클이 다른 때 끝난다 (비동기). 전이 하나 = (s_k, θ_goal, r_k, s_{k+1}).

    begin(env_ids, obs, action, logp, value)   상위가 결정한 순간
    finish(env_ids, reward, terminal, broken, next_value)
        terminal  진짜 종료 (완수·실패·정체) → bootstrap 안 함
        broken    리셋(종료 + 최대 스쿱 time-out) → 다음 전이와 사슬을 끊는다
        next_value V(s_{k+1}) — time-out·계속 모두 bootstrap 용
    ready() 전이가 transitions_per_update 개 모이면 True → pop_batch() 가 env 별 사슬로 GAE.
    사슬 끝이 아직 이어지는 전이는 next_value 로 잘라 쓴다 (truncated λ-return).
    """

    def __init__(self, n_envs: int, cfg: PPOCfg):
        self.n, self.cfg = n_envs, cfg
        self.pending = [None] * n_envs           # 결정했지만 아직 사이클이 안 끝난 전이
        self.chains = [[] for _ in range(n_envs)]
        self.count = 0

    def begin(self, ids, obs, action, logp, value):
        for j, i in enumerate(ids.tolist()):
            self.pending[i] = dict(obs={k: v[j:j + 1].detach() for k, v in obs.items()}, act=action[j:j + 1].detach(),
                                   logp=logp[j:j + 1].detach(), val=value[j:j + 1].detach())

    def finish(self, ids, reward, terminal, broken, next_value):
        for j, i in enumerate(ids.tolist()):
            p = self.pending[i]
            if p is None:
                continue
            p.update(rew=reward[j:j + 1].detach(), term=terminal[j:j + 1].float().detach(),
                     brk=broken[j:j + 1].float().detach(), nv=next_value[j:j + 1].detach())
            self.chains[i].append(p)
            self.pending[i] = None
            self.count += 1

    def drop_pending(self, ids=None):
        """정책이 바뀌어 아직 안 끝난 전이의 logp 가 낡았을 때 (Step 전환)."""
        for i in (range(self.n) if ids is None else ids.tolist()):
            self.pending[i] = None

    def ready(self) -> bool:
        return self.count >= self.cfg.transitions_per_update

    def pop_batch(self) -> dict:
        c = self.cfg
        out = {k: [] for k in ("obs", "act", "logp", "val", "adv")}
        for ch in self.chains:
            if not ch:
                continue
            gae = None
            advs = []
            for k in reversed(range(len(ch))):
                tr = ch[k]
                boot = (1 - tr["term"]) * tr["nv"]
                delta = tr["rew"] + c.gamma * boot - tr["val"]
                linked = k + 1 < len(ch) and float(tr["brk"]) == 0.0
                gae = delta + (c.gamma * c.gae_lambda * gae if linked and gae is not None else 0.0)
                advs.append(gae)
            advs.reverse()
            for tr, a in zip(ch, advs):
                out["obs"].append(tr["obs"])
                out["act"].append(tr["act"])
                out["logp"].append(tr["logp"])
                out["val"].append(tr["val"])
                out["adv"].append(a)
        self.chains = [[] for _ in range(self.n)]
        self.count = 0
        val, adv = torch.cat(out["val"]), torch.cat(out["adv"])
        return dict(obs=_cat_obs(out["obs"]), actions=torch.cat(out["act"]), logp=torch.cat(out["logp"]), values=val,
                    advantages=adv, returns=adv + val)
