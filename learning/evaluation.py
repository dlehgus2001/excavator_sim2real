"""Inference invariants shared by bounded evaluation and physical smoke tools."""
import hashlib
import json
import pickle
import time
import numpy as np


def checkpoint_material(metadata):
    task_material={'brick_box_v1':'brick'}.get(metadata.get('task'))
    material = metadata.get('material',task_material)
    if material not in ('brick',):
        raise ValueError(f'unknown checkpoint material: {material}')
    if task_material is not None and material!=task_material:
        raise ValueError('checkpoint task/material disagreement')
    return material


def policy_hash(model):
    digest = hashlib.sha256()
    for key, tensor in sorted(model.policy.state_dict().items()):
        digest.update(key.encode())
        digest.update(tensor.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def normalization_hash(norm):
    return hashlib.sha256(pickle.dumps((norm.obs_rms, norm.ret_rms))).hexdigest()


def forbid_learning():
    """Fail closed if validation accidentally reaches learning or autograd."""
    import torch
    from stable_baselines3 import PPO
    def forbidden(*args, **kwargs):
        raise AssertionError('learning/backprop/optimizer updates forbidden during evaluation')
    PPO.learn = forbidden
    PPO.train = forbidden
    torch.Tensor.backward = forbidden
    torch.autograd.backward = forbidden
    torch.optim.Adam.step = forbidden
    torch.optim.AdamW.step = forbidden
    torch.optim.SGD.step = forbidden


def evaluate_episodes(env, model, norm, episodes, max_steps, seed=42):
    """Use the raw env so VecEnv cannot auto-reset and hide terminal metrics."""
    import torch
    norm.training = False
    norm.norm_reward = False
    model.policy.set_training_mode(False)
    before = policy_hash(model), normalization_hash(norm), int(model.num_timesteps)
    rows = []
    for episode in range(episodes):
        obs, info = env.reset(seed=seed+episode)
        started = time.monotonic()
        reward_sum = 0.
        terminated = truncated = False
        for step in range(1, max_steps+1):
            with torch.inference_mode():
                action, _ = model.predict(norm.normalize_obs(obs[None]), deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action[0])
            if not np.isfinite(obs).all() or not np.isfinite(reward):
                raise ValueError('nonfinite evaluation state/reward')
            reward_sum += float(reward)
            print(f'[EVAL] episode={episode+1}/{episodes} step={step}/{max_steps} '
                  f'reward={reward:+.4f} deposited={info.get("D_t", 0)} '
                  f'deposited_mass_kg={info.get("deposited_mass_kg", 0.):.3f} '
                  f'escaped={info.get("escaped", 0)}', flush=True)
            if terminated or truncated:
                break
        reason = info.get('termination_reason') or ('timeout' if truncated else 'evaluation_step_limit')
        row = dict(episode=episode+1, seed=seed+episode, steps=step,
                   success=bool(terminated and reason == 'success'),
                   terminated=bool(terminated), truncated=bool(truncated),
                   bounded=not bool(terminated or truncated), termination_reason=reason,
                   held_mass_kg=info.get('held_mass_kg'),
                   bucket_mass_kg=float(info.get('M_bucket_kg',0.)),
                   deposited_count=int(info.get('D_t', 0)),
                   deposited_mass_kg=float(info.get('deposited_mass_kg', 0.)),
                   escaped_count=int(info.get('escaped', 0)),
                   escaped_mass_kg=float(info.get('escaped_mass_kg', 0.)),
                   policy_control_time_s=step/float(env.metadata['render_fps']),
                   wall_time_s=time.monotonic()-started, reward_sum=reward_sum)
        if not all(np.isfinite(row[key]) for key in ('deposited_mass_kg', 'escaped_mass_kg', 'reward_sum', 'wall_time_s')):
            raise ValueError('nonfinite evaluation metric')
        rows.append(row)
        print(json.dumps(row), flush=True)
    after = policy_hash(model), normalization_hash(norm), int(model.num_timesteps)
    if before != after:
        raise AssertionError('policy, normalization, or model timestep count changed during inference')
    completed = [row for row in rows if not row['bounded']]
    aggregate = dict(completed_episodes=len(completed), bounded_incomplete_episodes=len(rows)-len(completed),
                     success_rate=float(np.mean([row['success'] for row in completed])) if completed else None,
                     mean_deposited_count=float(np.mean([row['deposited_count'] for row in completed])) if completed else None,
                     mean_deposited_mass_kg=float(np.mean([row['deposited_mass_kg'] for row in completed])) if completed else None)
    return dict(episodes=rows, aggregate=aggregate, policy_hash_before=before[0], policy_hash_after=after[0],
                normalization_unchanged=True, num_timesteps_before=before[2],
                num_timesteps_after=after[2], optimizer_steps=0, training=False)
