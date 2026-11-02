"""Evaluation accounting and legacy material behavior without Isaac imports."""
from contextlib import nullcontext
from types import SimpleNamespace
import sys
import numpy as np
import pytest
from learning.evaluation import checkpoint_material, evaluate_episodes


def test_legacy_material_and_unknown_material():
    assert checkpoint_material({'task': 'brick_box_v1'}) == 'brick'
    assert checkpoint_material({'material': 'brick'}) == 'brick'
    with pytest.raises(ValueError, match='unknown checkpoint material'):
        checkpoint_material({'material': 'mud'})


def fixture(monkeypatch, success=False, mutate=False):
    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(inference_mode=nullcontext))
    class Tensor:
        def detach(self): return self
        def cpu(self): return self
        def numpy(self): return np.array([1.])
    class Policy:
        def state_dict(self): return {'weight': Tensor()}
        def set_training_mode(self, mode): assert mode is False
    model = SimpleNamespace(policy=Policy(), num_timesteps=123,
                            predict=lambda obs, deterministic: (np.zeros((1, 4)), None))
    norm = SimpleNamespace(training=True, norm_reward=True, obs_rms={'count': 3}, ret_rms={'count': 4},
                           normalize_obs=lambda obs: obs)
    class Env:
        metadata = {'render_fps': 10}
        def reset(self, seed):
            self.steps = 0
            return np.zeros(57), {}
        def step(self, action):
            self.steps += 1
            if mutate: norm.obs_rms['count'] += 1
            done = success and self.steps == 2
            return np.zeros(57), .5, done, False, dict(D_t=int(done),
                deposited_mass_kg=2.*done, escaped=1, escaped_mass_kg=.3,
                termination_reason='success' if done else None)
    return Env(), model, norm


def test_bounded_episodes_are_not_success(monkeypatch):
    env, model, norm = fixture(monkeypatch)
    result = evaluate_episodes(env, model, norm, 2, 3)
    assert result['normalization_unchanged'] and not norm.training and not norm.norm_reward
    assert result['num_timesteps_before'] == result['num_timesteps_after'] == 123
    for row in result['episodes']:
        assert row['bounded'] and not row['success']
        assert row['steps'] == 3 and row['policy_control_time_s'] == .3
        assert row['termination_reason'] == 'evaluation_step_limit'
    assert result['aggregate']['success_rate'] is None
    assert result['aggregate']['bounded_incomplete_episodes'] == 2


def test_terminal_metrics_and_normalization_mutation_rejection(monkeypatch):
    env, model, norm = fixture(monkeypatch, success=True)
    result = evaluate_episodes(env, model, norm, 1, 3)
    row = result['episodes'][0]
    assert row['success'] and not row['bounded'] and row['steps'] == 2
    assert row['deposited_count'] == 1 and row['deposited_mass_kg'] == 2.
    assert result['aggregate']['success_rate'] == 1.
    env, model, norm = fixture(monkeypatch, mutate=True)
    with pytest.raises(AssertionError, match='changed during inference'):
        evaluate_episodes(env, model, norm, 1, 1)
